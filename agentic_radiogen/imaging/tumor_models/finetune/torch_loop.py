"""Shared PyTorch fine-tune loop with tune-only / evl modes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from agentic_radiogen.imaging.tumor_models.finetune.base import (
    CasePair,
    FineTuneConfig,
    FineTuneResult,
)
from agentic_radiogen.imaging.tumor_models.finetune.metrics import (
    average_metrics,
    binary_seg_metrics,
    format_metrics,
)
from agentic_radiogen.util.progress import log

_PATCH = (96, 96, 96)


def normalize_mode(mode: str | None) -> str:
    raw = (mode or "tune-only").strip().lower().replace("_", "-")
    if raw in {"tune-only", "tuneonly", "train", "train-only"}:
        return "tune-only"
    if raw in {"evl", "eval", "evaluate", "evaluation"}:
        return "evl"
    raise ValueError(
        f"Unknown --mode '{mode}'. Use 'tune-only' (all data) or 'evl' (20% holdout)."
    )


def split_for_mode(
    cases: list[CasePair],
    *,
    mode: str,
    val_frac: float,
    seed: int,
    split_log: Path | None = None,
    dataset: str = "",
) -> tuple[list[CasePair], list[CasePair]]:
    """Split cases into train / eval; optionally persist and reuse the split.

    When ``split_log`` exists it is loaded and case IDs are remapped onto the
    current ``cases`` list so later runs keep the same holdout. New case IDs
    (not in the log) are appended to train and the log is rewritten.
    """
    mode = normalize_mode(mode)
    if mode == "tune-only":
        return list(cases), []

    by_id = {c.case_id: c for c in cases}
    if split_log is not None and Path(split_log).is_file():
        train, val = _load_split_log(
            Path(split_log), by_id=by_id, dataset=dataset, seed=seed, val_frac=val_frac
        )
        return train, val

    rng = random.Random(seed)
    order = list(cases)
    rng.shuffle(order)
    frac = float(val_frac) if val_frac > 0 else 0.2
    n_val = max(1, int(round(len(order) * frac)))
    if n_val >= len(order):
        n_val = 1
    val = order[:n_val]
    train = order[n_val:]
    if not train:
        train, val = order[:-1], order[-1:]
    if split_log is not None:
        _write_split_log(
            Path(split_log),
            train=train,
            eval_cases=val,
            dataset=dataset,
            seed=seed,
            val_frac=frac,
            mode=mode,
        )
    return train, val


def _write_split_log(
    path: Path,
    *,
    train: list[CasePair],
    eval_cases: list[CasePair],
    dataset: str,
    seed: int,
    val_frac: float,
    mode: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "mode": mode,
        "dataset": dataset,
        "seed": int(seed),
        "val_frac": float(val_frac),
        "n_train": len(train),
        "n_eval": len(eval_cases),
        "train_ids": [c.case_id for c in train],
        "eval_ids": [c.case_id for c in eval_cases],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(
        f"[finetune] wrote train/eval split → {path} "
        f"(n_train={len(train)} n_eval={len(eval_cases)})",
        enabled=True,
    )


def _load_split_log(
    path: Path,
    *,
    by_id: dict[str, CasePair],
    dataset: str,
    seed: int,
    val_frac: float,
) -> tuple[list[CasePair], list[CasePair]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    train_ids = [str(x) for x in (raw.get("train_ids") or [])]
    eval_ids = [str(x) for x in (raw.get("eval_ids") or [])]
    eval_set = set(eval_ids)
    train_set = set(train_ids)
    if train_set & eval_set:
        raise ValueError(
            f"Corrupt split log {path}: overlapping train/eval ids "
            f"{sorted(train_set & eval_set)[:5]}"
        )

    missing_eval = [i for i in eval_ids if i not in by_id]
    missing_train = [i for i in train_ids if i not in by_id]
    if missing_eval or missing_train:
        log(
            f"[finetune] split log {path}: "
            f"{len(missing_train)} train / {len(missing_eval)} eval ids "
            "not in current dataset (skipped)",
            enabled=True,
        )

    train = [by_id[i] for i in train_ids if i in by_id]
    val = [by_id[i] for i in eval_ids if i in by_id]
    known = train_set | eval_set
    new_cases = [c for c in by_id.values() if c.case_id not in known]
    if new_cases:
        log(
            f"[finetune] split log {path}: {len(new_cases)} new case(s) "
            "appended to train",
            enabled=True,
        )
        train.extend(new_cases)

    if not val:
        raise ValueError(
            f"Split log {path} produced an empty eval set after remapping; "
            "delete it to reshuffle or check case_id stability."
        )
    if not train:
        raise ValueError(
            f"Split log {path} produced an empty train set after remapping."
        )

    # Refresh the log so new cases / dropped missing ids stay fixed next time.
    _write_split_log(
        path,
        train=train,
        eval_cases=val,
        dataset=str(raw.get("dataset") or dataset),
        seed=int(raw.get("seed", seed)),
        val_frac=float(raw.get("val_frac", val_frac)),
        mode=str(raw.get("mode") or "evl"),
    )
    log(
        f"[finetune] reused train/eval split from {path} "
        f"(n_train={len(train)} n_eval={len(val)})",
        enabled=True,
    )
    return train, val


def run_torch_finetune(
    cfg: FineTuneConfig,
    cases: list[CasePair],
    *,
    pretrained: Path,
    backend_name: str,
    train_init: Path | None = None,
) -> FineTuneResult:
    """Fine-tune from catalog ``pretrained`` (baseline) then optional ``train_init``.

    ``pretrained`` must be the immutable catalog download (``.pristine``). Baseline
    metrics always use those weights. Fine-tuning starts from ``train_init`` when
    set (e.g. ``--in-ckpt``), otherwise from the same catalog weights.
    """
    no_tune = bool(getattr(cfg, "no_tune", False))
    mode = normalize_mode(cfg.mode)
    if no_tune:
        # Eval-only: always use the holdout split (ignore tune-only).
        mode = "evl"
    work = _work_dir(cfg)
    work.mkdir(parents=True, exist_ok=True)
    split_log = (
        Path(cfg.split_log).expanduser().resolve()
        if getattr(cfg, "split_log", None) is not None
        else (work / "split.json")
    )
    train_cases, eval_cases = split_for_mode(
        cases,
        mode=mode,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
        split_log=split_log if mode == "evl" else None,
        dataset=cfg.dataset,
    )
    catalog = Path(pretrained).expanduser().resolve()
    init_path = Path(train_init or catalog).expanduser().resolve()

    if cfg.dry_run:
        out = Path(cfg.out_ckpt)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dry_run": True,
            "mode": mode,
            "no_tune": no_tune,
            "model": cfg.model,
            "dataset": cfg.dataset,
            "backend": backend_name,
            "n_train": len(train_cases),
            "n_eval": len(eval_cases),
            "epochs": int(cfg.epochs),
            "freeze_epochs": int(getattr(cfg, "freeze_epochs", 10) or 0),
            "augm": bool(getattr(cfg, "augm", False)),
            "lora_rank": getattr(cfg, "lora_rank", None),
            "no_prompt": bool(getattr(cfg, "no_prompt", False)),
            "split_log": str(split_log) if mode == "evl" else None,
            "pretrained_catalog": str(catalog),
            "train_init": str(init_path),
            "pretrained": str(catalog),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return FineTuneResult(
            out_ckpt=out,
            work_dir=work,
            n_train=len(train_cases),
            n_val=len(eval_cases),
            model=cfg.model,
            dataset=cfg.dataset,
            mode=mode,
            notes="dry_run" + ("; no_tune" if no_tune else ""),
            history=[payload],
        )

    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("PyTorch is required (pip install torch)") from exc

    device = torch.device(
        cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    _cuda_preflight(device)
    monai_ver = "n/a"
    try:
        import monai

        monai_ver = monai.__version__
    except ImportError:
        monai = None  # type: ignore[assignment]

    freeze_epochs = max(0, int(getattr(cfg, "freeze_epochs", 10) or 0))
    use_augm = bool(getattr(cfg, "augm", False))
    organ_cut = bool(getattr(cfg, "organ_cut", True))
    cut_ratio = float(getattr(cfg, "cut_ratio", 0.35) or 0.35)
    from agentic_radiogen.imaging.organ_fov import prepare_organ_fov_cache

    prepare_organ_fov_cache(
        cases,
        dataset=str(cfg.dataset or ""),
        cut_ratio=cut_ratio,
        enabled=organ_cut,
        verbose=True,
    )
    log(
        f"[finetune] backend={backend_name} mode={mode} "
        f"{'no_tune=1 ' if no_tune else ''}"
        f"device={device} monai={monai_ver} epochs={cfg.epochs} "
        f"freeze={freeze_epochs} augm={use_augm} "
        f"no_prompt={bool(getattr(cfg, 'no_prompt', False))} "
        f"n_train={len(train_cases)} n_eval={len(eval_cases)}",
        enabled=True,
    )

    patch_size = _PATCH
    intensity = None
    net_meta: dict[str, Any] = {}
    backend_l = str(backend_name).lower()
    log(
        f"[finetune] baseline_weights={catalog} | train_init={init_path}",
        enabled=True,
    )
    model_id = str(cfg.model or "").strip().lower().replace("-", "_")
    if backend_l in {"nnunet", "nnunetv1", "nnunet-v1"}:
        from agentic_radiogen.imaging.tumor_models.finetune.nnunet_weights import (
            load_nnunet_v1_network,
        )

        # Always build + load catalog first so baseline is the downloaded model.
        model, net_meta = load_nnunet_v1_network(
            catalog, device=device, verbose=True
        )
        patch_size = tuple(net_meta.get("patch_size") or _PATCH)
        intensity = net_meta.get("intensity")
        log(
            f"[finetune] nnU-Net patch_size={patch_size} "
            f"target_spacing={net_meta.get('target_spacing_zyx')} "
            f"(native Generic_UNet; catalog baseline)",
            enabled=True,
        )
    elif model_id in {"monai_vista3d", "vista3d", "vista_3d"}:
        from agentic_radiogen.imaging.tumor_models.finetune.vista3d_weights import (
            load_vista3d_for_finetune,
        )

        if monai is None:
            raise RuntimeError(
                "MONAI is required for VISTA-3D fine-tune. Install with:\n"
                "  pip install 'monai[nibabel]'"
            )
        model, net_meta = load_vista3d_for_finetune(
            catalog, device=device, verbose=True
        )
        patch_size = tuple(net_meta.get("patch_size") or (128, 128, 128))
        intensity = None
        log(
            f"[finetune] VISTA-3D patch_size={patch_size} "
            f"target_spacing={net_meta.get('target_spacing_zyx')} "
            f"(native vista3d132; class_id={net_meta.get('class_id')})",
            enabled=True,
        )
    elif model_id in {"voxtell", "vox_tell", "voxtell_v1"}:
        from agentic_radiogen.imaging.tumor_models.finetune.voxtell_weights import (
            load_voxtell_for_finetune,
        )

        model, net_meta = load_voxtell_for_finetune(
            catalog, device=device, verbose=True
        )
        patch_size = tuple(net_meta.get("patch_size") or (192, 192, 192))
        intensity = None
        log(
            f"[finetune] VoxTell patch_size={patch_size} "
            f"prompt={net_meta.get('prompt')!r} "
            "(native VoxTellModel; catalog baseline)",
            enabled=True,
        )
    elif model_id in {
        "biomedparse_v2",
        "biomedparse",
        "biomedparse2",
        "biomed_parse",
    }:
        from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
            load_biomedparse_for_finetune,
        )

        model, net_meta = load_biomedparse_for_finetune(
            catalog, device=device, verbose=True
        )
        patch_size = tuple(net_meta.get("patch_size") or (16, 512, 512))
        intensity = None
        log(
            f"[finetune] BiomedParse v2 patch_size={patch_size} "
            f"prompt={net_meta.get('prompt')!r} "
            "(native BiomedParseModel; catalog baseline)",
            enabled=True,
        )
    else:
        if monai is None:
            raise RuntimeError(
                "MONAI is required for the MONAI fine-tune backend. Install with:\n"
                "  pip install -r requirements.txt\n"
                "or: pip install 'monai[nibabel]'"
            )
        from monai.networks.nets import UNet

        model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        ).to(device)
        soft_load(model, catalog, map_location=device)

    from agentic_radiogen.imaging.ct_preprocess import spec_from_finetune_meta

    preprocess_spec = spec_from_finetune_meta(
        model_id=model_id if model_id else backend_l,
        intensity=intensity if intensity is not None else net_meta.get("intensity"),
        target_spacing_zyx=net_meta.get("target_spacing_zyx"),
    )
    log(
        f"[finetune] CT preprocess scheme={preprocess_spec.scheme} "
        f"target_spacing={preprocess_spec.target_spacing_zyx} "
        f"crop_fg={preprocess_spec.crop_foreground} "
        "(aligned with agentic catalog / bundle)",
        enabled=True,
    )

    loss_fn = _build_dice_ce_loss(monai)
    case_prompts = _case_prompts_for_model(
        model,
        cases,
        allow_download=bool(cfg.allow_download),
        work_dir=work,
        enabled=not bool(getattr(cfg, "no_prompt", False)),
    )
    _prepare_prompt_model(model, case_prompts)

    # Dual holdout protocols: FG-centered patch + full-volume sliding window.
    eval_loader_fg = None
    if eval_cases:
        eval_loader_fg = DataLoader(
            NiftiSegDataset(
                eval_cases,
                patch_size=patch_size,
                training=False,
                intensity=intensity,
                preprocess_spec=preprocess_spec,
                organ_cut=organ_cut,
                fg_oversample=1.0,
                augm=False,
                prompts=case_prompts,
            ),
            batch_size=1,
            shuffle=False,
            num_workers=max(0, int(cfg.num_workers)),
        )
    # Epoch model-selection uses FG-centered (tumor always in patch).
    eval_loader = eval_loader_fg

    history: list[dict[str, Any]] = []
    baseline: dict[str, float] | None = None
    baseline_both: dict[str, dict[str, float]] | None = None
    out = Path(cfg.out_ckpt)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred_mask_dir = work / "pred_masks"

    is_vista = model_id in {"monai_vista3d", "vista3d", "vista_3d"}
    native_kind = _native_foundation_kind(model_id)

    if no_tune:
        if not eval_cases or eval_loader_fg is None:
            raise RuntimeError(
                "--no-tune requires a non-empty eval holdout (use --mode evl)"
            )
        if init_path != catalog:
            log(
                f"[finetune] --no-tune: evaluating weights from {init_path}",
                enabled=True,
            )
            model = _reload_finetune_weights(
                model,
                init_path,
                device=device,
                is_vista=is_vista,
                native_kind=native_kind,
                lora_rank=int(getattr(cfg, "lora_rank", 0) or 0),
            )
            _prepare_prompt_model(model, case_prompts)
        else:
            log(
                f"[finetune] --no-tune: evaluating catalog weights {catalog}",
                enabled=True,
            )
        log(
            "[finetune] --no-tune: dual eval on holdout "
            "(fg_centered + full_volume); writing pred masks…",
            enabled=True,
        )
        final_both = {
            "fg_centered": evaluate_loader(model, eval_loader_fg, loss_fn, device),
            "full_volume": evaluate_full_volume(
                model,
                eval_cases,
                loss_fn=loss_fn,
                device=device,
                patch_size=patch_size,
                intensity=intensity,
                preprocess_spec=preprocess_spec,
                organ_cut=organ_cut,
                pred_mask_dir=pred_mask_dir,
                prompts=case_prompts,
            ),
        }
        log(
            format_metrics(
                "[finetune] no_tune fg_centered", final_both["fg_centered"]
            ),
            enabled=True,
        )
        log(
            format_metrics(
                "[finetune] no_tune full_volume", final_both["full_volume"]
            ),
            enabled=True,
        )
        history.append(
            {
                "epoch": 0,
                "phase": "no_tune_eval",
                "eval": final_both,
                "weights": str(init_path),
                "pred_mask_dir": str(pred_mask_dir),
            }
        )
        _save_ckpt(
            out,
            model=model,
            cfg=cfg,
            epoch=0,
            pretrained=catalog,
            train_metrics=None,
            eval_metrics=final_both["fg_centered"],
            baseline=final_both,
            mode=mode,
            backend_name=backend_name,
        )
        (work / "history.json").write_text(
            json.dumps(history, indent=2, default=str), encoding="utf-8"
        )
        notes = (
            f"mode={mode}; no_tune=1; catalog={catalog}; eval_weights={init_path}; "
            f"pred_mask_dir={pred_mask_dir}; "
            f"final_fg={final_both['fg_centered'].get('dice', 0.0):.6f}; "
            f"final_full={final_both['full_volume'].get('dice', 0.0):.6f}; "
            f"final_fg_f1={final_both['fg_centered'].get('f1', 0.0):.6f}; "
            f"final_full_f1={final_both['full_volume'].get('f1', 0.0):.6f}"
        )
        return FineTuneResult(
            out_ckpt=out,
            work_dir=work,
            n_train=len(train_cases),
            n_val=len(eval_cases),
            model=cfg.model,
            dataset=cfg.dataset,
            mode=mode,
            notes=notes,
            history=history,
            baseline_metrics=None,
            best_metrics=final_both,
        )

    train_loader = DataLoader(
        NiftiSegDataset(
            train_cases,
            patch_size=patch_size,
            training=True,
            intensity=intensity,
            preprocess_spec=preprocess_spec,
            organ_cut=organ_cut,
            fg_oversample=0.67,
            augm=use_augm,
            prompts=case_prompts,
        ),
        batch_size=max(1, int(cfg.batch_size)),
        shuffle=True,
        num_workers=max(0, int(cfg.num_workers)),
    )
    if mode == "evl" and eval_loader_fg is not None and eval_cases:
        log(
            "[finetune] Running dual baseline: fg_centered + full_volume "
            "(sliding-window whole scan)…",
            enabled=True,
        )
        baseline_both = {
            "fg_centered": evaluate_loader(model, eval_loader_fg, loss_fn, device),
            "full_volume": evaluate_full_volume(
                model,
                eval_cases,
                loss_fn=loss_fn,
                device=device,
                patch_size=patch_size,
                intensity=intensity,
                preprocess_spec=preprocess_spec,
                organ_cut=organ_cut,
                prompts=case_prompts,
            ),
        }
        baseline = baseline_both["fg_centered"]
        log(
            format_metrics(
                "[finetune] baseline fg_centered (catalog, before fine-tune)",
                baseline_both["fg_centered"],
            ),
            enabled=True,
        )
        log(
            format_metrics(
                "[finetune] baseline full_volume (catalog, before fine-tune)",
                baseline_both["full_volume"],
            ),
            enabled=True,
        )
        history.append(
            {
                "epoch": 0,
                "phase": "baseline",
                "eval": baseline_both,
                "weights": str(catalog),
            }
        )
        # Snapshot catalog weights into out_ckpt (not the download tree).
        _save_ckpt(
            out,
            model=model,
            cfg=cfg,
            epoch=0,
            pretrained=catalog,
            train_metrics=None,
            eval_metrics=baseline,
            baseline=baseline_both,
            mode=mode,
            backend_name=backend_name,
        )
        log(
            f"[finetune] saved catalog-baseline snapshot "
            f"(fg_dice={float(baseline_both['fg_centered'].get('dice', float('nan'))):.4f}, "
            f"full_dice={float(baseline_both['full_volume'].get('dice', float('nan'))):.4f}) "
            f"→ {out} (download unchanged: {catalog})",
            enabled=True,
        )

    # Optional: continue FT from a previous out_ckpt AFTER catalog baseline.
    if init_path != catalog:
        log(
            f"[finetune] Loading train_init for fine-tune (after catalog baseline) → {init_path}",
            enabled=True,
        )
        model = _reload_finetune_weights(
            model,
            init_path,
            device=device,
            is_vista=is_vista,
            native_kind=native_kind,
            lora_rank=int(getattr(cfg, "lora_rank", 0) or 0),
        )
        _prepare_prompt_model(model, case_prompts)

    lora_rank = int(getattr(cfg, "lora_rank", 0) or 0)
    if lora_rank > 0:
        from agentic_radiogen.imaging.tumor_models.finetune.lora import (
            apply_lora,
            count_lora_modules,
            mark_only_lora_trainable,
        )

        if count_lora_modules(model) == 0:
            apply_lora(model, lora_rank)
        else:
            mark_only_lora_trainable(model)
        model.to(device)
        n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
        n_all = sum(p.numel() for p in model.parameters())
        log(
            f"[finetune] LoRA enabled rank={lora_rank}: "
            f"trainable={n_lora} / {n_all} params "
            f"({100.0 * n_lora / max(n_all, 1):.2f}%); backbone frozen",
            enabled=True,
        )

    # Fine-tune defaults: low LR + weight decay so pretrained weights are not wiped.
    lr = float(cfg.lr)
    if backend_l in {"nnunet", "nnunetv1", "nnunet-v1"} and abs(lr - 1e-4) < 1e-15:
        lr = 1e-5
        log(
            f"[finetune] nnU-Net fine-tune LR lowered {cfg.lr} → {lr} "
            "(pass --lr to override)",
            enabled=True,
        )

    def _make_optim():
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters after freeze setup")
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)

    def _make_scheduler(opt):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(cfg.epochs)), eta_min=lr * 0.1
        )

    encoder_frozen = False
    if lora_rank > 0:
        freeze_epochs = 0
        log(
            "[finetune] --lora: skip encoder freeze schedule "
            "(adapters train; pretrained Conv/Linear stay frozen)",
            enabled=True,
        )
    elif freeze_epochs > 0:
        n_frozen = set_encoder_trainable(model, trainable=False)
        encoder_frozen = True
        log(
            f"[finetune] Freezing encoder for first {freeze_epochs} epoch(s) "
            f"({n_frozen} param tensors); decoder/head trainable",
            enabled=True,
        )
    optim = _make_optim()
    scheduler = _make_scheduler(optim)

    best_score = (
        float(baseline["dice"])
        if baseline is not None and np.isfinite(baseline.get("dice", float("nan")))
        else -1.0
    )
    best_epoch = 0
    last_train: dict[str, float] = {}
    last_eval: dict[str, float] | None = baseline

    for epoch in range(1, int(cfg.epochs) + 1):
        if encoder_frozen and epoch == freeze_epochs + 1:
            n_unfroze = set_encoder_trainable(model, trainable=True)
            encoder_frozen = False
            del optim
            if device.type == "cuda":
                torch.cuda.empty_cache()
            optim = _make_optim()
            # Keep cosine schedule aligned with remaining epochs.
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optim,
                T_max=max(1, int(cfg.epochs) - freeze_epochs),
                eta_min=lr * 0.1,
            )
            log(
                f"[finetune] Unfroze encoder at epoch {epoch} "
                f"({n_unfroze} param tensors now trainable)",
                enabled=True,
            )
        train_m = train_one_epoch(model, train_loader, loss_fn, optim, device)
        scheduler.step()
        last_train = train_m
        row: dict[str, Any] = {
            "epoch": epoch,
            "train": train_m,
            "lr": lr,
            "encoder_frozen": encoder_frozen or epoch <= freeze_epochs,
        }

        if mode == "evl" and eval_loader is not None:
            eval_m = evaluate_loader(model, eval_loader, loss_fn, device)
            last_eval = eval_m
            row["eval"] = eval_m
            log(
                format_metrics(f"[finetune] epoch {epoch}/{cfg.epochs} train", train_m)
                + " | "
                + format_metrics("eval", eval_m),
                enabled=True,
            )
            score = float(eval_m.get("dice", float("nan")))
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_epoch = epoch
                _save_ckpt(
                    out,
                    model=model,
                    cfg=cfg,
                    epoch=epoch,
                    pretrained=catalog,
                    train_metrics=train_m,
                    eval_metrics=eval_m,
                    baseline=baseline,
                    mode=mode,
                    backend_name=backend_name,
                )
                log(
                    f"[finetune] new best checkpoint (eval_dice={best_score:.4f}) → {out}",
                    enabled=True,
                )
            elif np.isfinite(score) and baseline is not None and score < float(
                baseline.get("dice", best_score)
            ):
                log(
                    f"[finetune] epoch {epoch}: eval_dice={score:.4f} < baseline "
                    f"{float(baseline.get('dice', float('nan'))):.4f} "
                    "(keeping best ckpt)",
                    enabled=True,
                )
        else:
            log(
                format_metrics(f"[finetune] epoch {epoch}/{cfg.epochs} train", train_m),
                enabled=True,
            )
            # tune-only: keep the latest weights as the output checkpoint
            _save_ckpt(
                out,
                model=model,
                cfg=cfg,
                epoch=epoch,
                pretrained=catalog,
                train_metrics=train_m,
                eval_metrics=None,
                baseline=None,
                mode=mode,
                backend_name=backend_name,
            )
            best_epoch = epoch
            best_score = float(train_m.get("dice", 0.0))

        history.append(row)

    final_both: dict[str, dict[str, float]] | None = None
    if mode == "evl" and eval_loader_fg is not None and eval_cases and out.is_file():
        # Reload best checkpoint (may be catalog baseline if FT never improved).
        model = _reload_finetune_weights(
            model,
            out,
            device=device,
            is_vista=is_vista,
            native_kind=native_kind,
            lora_rank=int(getattr(cfg, "lora_rank", 0) or 0),
        )
        _prepare_prompt_model(model, case_prompts)
        log(
            "[finetune] Running dual final_test on best ckpt: "
            "fg_centered + full_volume (saving pred masks)…",
            enabled=True,
        )
        final_both = {
            "fg_centered": evaluate_loader(model, eval_loader_fg, loss_fn, device),
            "full_volume": evaluate_full_volume(
                model,
                eval_cases,
                loss_fn=loss_fn,
                device=device,
                patch_size=patch_size,
                intensity=intensity,
                preprocess_spec=preprocess_spec,
                organ_cut=organ_cut,
                pred_mask_dir=pred_mask_dir,
                prompts=case_prompts,
            ),
        }
        log(
            format_metrics(
                "[finetune] final_test fg_centered (best ckpt)",
                final_both["fg_centered"],
            ),
            enabled=True,
        )
        log(
            format_metrics(
                "[finetune] final_test full_volume (best ckpt)",
                final_both["full_volume"],
            ),
            enabled=True,
        )
        history.append(
            {
                "epoch": best_epoch,
                "phase": "final_test",
                "eval": final_both,
                "weights": str(out),
                "pred_mask_dir": str(pred_mask_dir),
            }
        )
        if baseline_both is not None:
            _log_dual_eval_comparison(baseline_both, final_both)

    (work / "history.json").write_text(
        json.dumps(history, indent=2, default=str), encoding="utf-8"
    )
    if not out.is_file():
        _save_ckpt(
            out,
            model=model,
            cfg=cfg,
            epoch=int(cfg.epochs),
            pretrained=catalog,
            train_metrics=last_train,
            eval_metrics=last_eval,
            baseline=baseline_both if baseline_both is not None else baseline,
            mode=mode,
            backend_name=backend_name,
        )

    notes = (
        f"mode={mode}; best_epoch={best_epoch}; "
        f"catalog={catalog}; train_init={init_path}"
    )
    if mode == "evl":
        notes += f"; best_eval_dice_fg={best_score:.6f}"
        if baseline_both is not None:
            notes += (
                f"; baseline_fg={baseline_both['fg_centered'].get('dice', 0.0):.6f}"
                f"; baseline_full={baseline_both['full_volume'].get('dice', 0.0):.6f}"
            )
        if final_both is not None:
            notes += (
                f"; final_fg={final_both['fg_centered'].get('dice', 0.0):.6f}"
                f"; final_full={final_both['full_volume'].get('dice', 0.0):.6f}"
                f"; final_fg_f1={final_both['fg_centered'].get('f1', 0.0):.6f}"
                f"; final_full_f1={final_both['full_volume'].get('f1', 0.0):.6f}"
                f"; pred_mask_dir={pred_mask_dir}"
            )
    else:
        notes += f"; final_train_dice={best_score:.6f}"

    return FineTuneResult(
        out_ckpt=out,
        work_dir=work,
        n_train=len(train_cases),
        n_val=len(eval_cases),
        model=cfg.model,
        dataset=cfg.dataset,
        mode=mode,
        notes=notes,
        history=history,
        baseline_metrics=baseline_both if baseline_both is not None else baseline,
        best_metrics=(
            final_both
            if final_both is not None
            else (last_eval if mode == "evl" else last_train)
        ),
    )


def _cuda_preflight(device) -> None:
    """Fail early with a clear message when the GPU/NVML stack is broken."""
    import torch

    if getattr(device, "type", str(device)) != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device={device} but torch.cuda.is_available() is False. "
            "Check CUDA install / CUDA_VISIBLE_DEVICES."
        )
    try:
        idx = device.index if getattr(device, "index", None) is not None else 0
        name = torch.cuda.get_device_name(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        probe = torch.zeros((1,), device=device)
        del probe
        torch.cuda.synchronize(device)
        log(
            f"[finetune] CUDA ok: {name} free={free_b/1024**3:.1f}GiB/"
            f"{total_b/1024**3:.1f}GiB (device={device})",
            enabled=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"CUDA device {device} is not usable (NVML/driver/allocator failure). "
            "This is an environment issue, not a fine-tune config bug. Try: "
            "`nvidia-smi` on the host, pick a free GPU, "
            "`CUDA_VISIBLE_DEVICES=<id>`, ensure no stale process holds the GPU, "
            "and that the NVIDIA driver matches the PyTorch CUDA build. "
            f"Original error: {exc}"
        ) from exc


def apply_model_prompts(model, prompts) -> None:
    """Set per-sample text prompts when the backbone supports them."""
    setter = getattr(model, "set_prompts", None)
    if not callable(setter) or prompts is None:
        return
    if isinstance(prompts, str):
        texts = [prompts]
    else:
        texts = [str(p) for p in prompts]
    setter(texts)


def forward_seg_model(model, x, prompts=None):
    """Image forward that keeps autograd; prompts are conditioning only."""
    apply_model_prompts(model, prompts)
    return model(x)


def _prepare_prompt_model(model, case_prompts: dict[str, str] | None) -> None:
    if not case_prompts:
        return
    precompute = getattr(model, "precompute_prompts", None)
    if callable(precompute):
        unique = sorted({str(v) for v in case_prompts.values() if str(v).strip()})
        log(
            f"[finetune] encoding {len(unique)} unique segmentation prompts",
            enabled=True,
        )
        precompute(unique)


def _case_prompts_for_model(
    model,
    cases: list[CasePair],
    *,
    allow_download: bool,
    work_dir: Path,
    enabled: bool = True,
) -> dict[str, str] | None:
    if not enabled:
        log(
            "[finetune] --no-prompt: per-case prompts off; "
            "using the original default model prompt",
            enabled=True,
        )
        return None
    if not callable(getattr(model, "set_prompts", None)):
        return None
    from agentic_radiogen.agents.seg_prompt import SegPromptAgent

    agent = SegPromptAgent(allow_download=allow_download, verbose=False)
    prompts = agent.prompts_for([c.case_id for c in cases])
    path = Path(work_dir) / "seg_prompts.json"
    path.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
    n_custom = sum(1 for p in prompts.values() if p != "CT: lung tumor")
    log(
        f"[finetune] per-case prompts for {len(prompts)} cases "
        f"({n_custom} with shared clinical fields) → {path}",
        enabled=True,
    )
    return prompts


def train_one_epoch(model, loader, loss_fn, optim, device) -> dict[str, float]:
    import torch

    model.train()
    losses: list[float] = []
    metric_rows: list[dict[str, float]] = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        optim.zero_grad(set_to_none=True)
        logits = forward_seg_model(model, x, batch.get("prompt"))
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        loss = loss_fn(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
        optim.step()
        losses.append(float(loss.item()))
        # Train: overlap metrics only (surface distances are expensive / noisy on crops).
        metric_rows.append(_batch_metrics(logits, y, compute_surface=False))
    out = average_metrics(metric_rows)
    out["loss"] = float(np.mean(losses)) if losses else 0.0
    return out


def evaluate_loader(model, loader, loss_fn, device) -> dict[str, float]:
    import torch

    model.eval()
    losses: list[float] = []
    metric_rows: list[dict[str, float]] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            logits = forward_seg_model(model, x, batch.get("prompt"))
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            loss = loss_fn(logits, y)
            losses.append(float(loss.item()))
            spacing = batch.get("spacing_zyx")
            sp = None
            if spacing is not None:
                sp = tuple(float(v) for v in spacing[0].tolist())
            metric_rows.append(
                _batch_metrics(logits, y, spacing_zyx=sp, compute_surface=True)
            )
    out = average_metrics(metric_rows)
    out["loss"] = float(np.mean(losses)) if losses else 0.0
    return out


def evaluate_full_volume(
    model,
    cases: list[CasePair],
    *,
    loss_fn,
    device,
    patch_size: tuple[int, int, int],
    intensity: dict[str, float] | None = None,
    preprocess_spec=None,
    organ_cut: bool = True,
    overlap: float = 0.5,
    pred_mask_dir: Path | None = None,
    prompts: dict[str, str] | None = None,
) -> dict[str, float]:
    """Whole-scan metrics via sliding-window inference (nnU-Net-style).

    When ``pred_mask_dir`` is set, write each case's binary prediction as
    ``<pred_mask_dir>/<case_id>.nii.gz`` for later inspection (original grid).
    """
    import torch

    from agentic_radiogen.imaging.ct_preprocess import (
        CTPreprocessSpec,
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti

    if preprocess_spec is None:
        preprocess_spec = (
            CTPreprocessSpec(scheme="nnunet", intensity=intensity)
            if intensity is not None
            else spec_from_finetune_meta(model_id="zscore", intensity=None)
        )

    model.eval()
    losses: list[float] = []
    metric_rows: list[dict[str, float]] = []
    pred_index: list[dict[str, Any]] = []
    if pred_mask_dir is not None:
        Path(pred_mask_dir).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for case in cases:
            image_raw, spacing_raw = _load_nifti_with_spacing(case.image)
            label_raw, _ = _load_nifti_with_spacing(case.label)
            if label_raw.shape != image_raw.shape:
                raise ValueError(
                    f"Shape mismatch for {case.case_id}: "
                    f"image {image_raw.shape} vs label {label_raw.shape}"
                )
            from agentic_radiogen.imaging.organ_fov import (
                apply_organ_fov_cut,
                restore_pred_to_full_fov,
            )

            image_cut, label_cut, cut_rec = apply_organ_fov_cut(
                case, image_raw, label_raw, enabled=organ_cut
            )
            if label_cut is None:
                label_cut = label_raw
            pp = preprocess_ct_volume(
                image_cut,
                spacing_raw,
                preprocess_spec,
                label=label_cut,
            )
            image = pp.image
            label = pp.label if pp.label is not None else (label_raw > 0).astype(
                np.float32
            )
            spacing = pp.spacing_zyx

            x = torch.from_numpy(image[None, None]).float().to(device)
            y = torch.from_numpy(label[None, None]).float().to(device)
            case_prompt = None
            if prompts:
                case_prompt = prompts.get(case.case_id)
            logits = sliding_window_inference(
                model,
                x,
                patch_size=patch_size,
                overlap=overlap,
                prompt=case_prompt,
            )
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            try:
                loss = loss_fn(logits, y)
                losses.append(float(loss.item()))
            except Exception:
                # Very large volumes may OOM on full DiceCE; metrics still computed.
                pass
            row = _batch_metrics(
                logits, y, spacing_zyx=spacing, compute_surface=True
            )
            metric_rows.append(row)
            if pred_mask_dir is not None:
                pred_model = (
                    torch.argmax(logits, dim=1).detach().cpu().numpy()[0] > 0
                ).astype(np.uint8)
                pred_model = pred_model[
                    : label.shape[0], : label.shape[1], : label.shape[2]
                ]
                pred = pred_to_original_grid(pred_model, pp)
                pred = restore_pred_to_full_fov(
                    pred, cut_rec, tuple(int(v) for v in image_raw.shape)
                )
                out_path = Path(pred_mask_dir) / f"{case.case_id}.nii.gz"
                _save_nifti(out_path, pred, spacing_zyx=spacing_raw)
                pred_index.append(
                    {
                        "case_id": case.case_id,
                        "mask_path": str(out_path),
                        "dice": row.get("dice"),
                        "f1": row.get("f1"),
                        "iou": row.get("iou"),
                        "pred_voxels": row.get("pred_voxels"),
                        "gt_voxels": row.get("gt_voxels"),
                        "preprocess": pp.scheme,
                        "model_spacing_zyx": list(spacing),
                    }
                )
            del x, y, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if pred_mask_dir is not None:
        index_path = Path(pred_mask_dir) / "index.json"
        index_path.write_text(
            json.dumps(pred_index, indent=2, default=str), encoding="utf-8"
        )
        log(
            f"[finetune] wrote {len(pred_index)} prediction masks → {pred_mask_dir}",
            enabled=True,
        )

    out = average_metrics(metric_rows)
    out["loss"] = float(np.mean(losses)) if losses else float("nan")
    return out


def sliding_window_inference(
    model,
    x,
    *,
    patch_size: tuple[int, int, int],
    overlap: float = 0.5,
    prompt: str | None = None,
):
    """Slide ``patch_size`` over ``x`` (1,1,Z,Y,X), stitch logits with overlap weights.

    Mirrors nnU-Net / MONAI sliding-window: overlapping patches, weighted average
    of logits, then caller applies argmax / loss on the full volume.
    """
    import torch
    import torch.nn.functional as F

    if x.ndim != 5:
        raise ValueError(f"Expected x shape (B,C,Z,Y,X); got {tuple(x.shape)}")
    if int(x.shape[0]) != 1:
        raise ValueError("sliding_window_inference currently supports batch size 1")

    pz, py, px = (int(v) for v in patch_size)
    _, _, zz, yy, xx = x.shape
    # Pad so each axis is at least the patch size.
    pad_z = max(0, pz - zz)
    pad_y = max(0, py - yy)
    pad_x = max(0, px - xx)
    if pad_z or pad_y or pad_x:
        x = F.pad(x, (0, pad_x, 0, pad_y, 0, pad_z))
    _, _, zz_p, yy_p, xx_p = x.shape

    step_z = max(1, int(round(pz * (1.0 - overlap))))
    step_y = max(1, int(round(py * (1.0 - overlap))))
    step_x = max(1, int(round(px * (1.0 - overlap))))

    if prompt:
        apply_model_prompts(model, [prompt])
    # Probe channel count.
    with torch.no_grad():
        probe = forward_seg_model(model, x[:, :, :pz, :py, :px], [prompt] if prompt else None)
        if isinstance(probe, (list, tuple)):
            probe = probe[0]
        n_class = int(probe.shape[1])
        del probe

    acc = torch.zeros((1, n_class, zz_p, yy_p, xx_p), device=x.device, dtype=torch.float32)
    weight = torch.zeros((1, 1, zz_p, yy_p, xx_p), device=x.device, dtype=torch.float32)
    win = _gaussian_patch_weight((pz, py, px), device=x.device, dtype=torch.float32)

    z_starts = list(range(0, max(zz_p - pz, 0) + 1, step_z))
    y_starts = list(range(0, max(yy_p - py, 0) + 1, step_y))
    x_starts = list(range(0, max(xx_p - px, 0) + 1, step_x))
    if not z_starts or z_starts[-1] != zz_p - pz:
        z_starts.append(max(0, zz_p - pz))
    if not y_starts or y_starts[-1] != yy_p - py:
        y_starts.append(max(0, yy_p - py))
    if not x_starts or x_starts[-1] != xx_p - px:
        x_starts.append(max(0, xx_p - px))
    # De-dupe while preserving order.
    z_starts = list(dict.fromkeys(z_starts))
    y_starts = list(dict.fromkeys(y_starts))
    x_starts = list(dict.fromkeys(x_starts))

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = x[:, :, z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]
                logits = forward_seg_model(
                    model, patch, [prompt] if prompt else None
                )
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                acc[:, :, z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px] += logits * win
                weight[:, :, z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px] += win

    weight = torch.clamp(weight, min=1e-8)
    logits_full = acc / weight
    # Crop back to original size (before pad).
    return logits_full[:, :, :zz, :yy, :xx]


def _gaussian_patch_weight(
    patch_size: tuple[int, int, int],
    *,
    device,
    dtype,
):
    """Importance mask peaking at patch center (reduces stitching seams)."""
    import torch

    pz, py, px = patch_size
    def _1d(n: int):
        if n <= 1:
            return torch.ones(n, device=device, dtype=dtype)
        t = torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)
        # sigma ~ 0.125 of half-width in normalized coords (MONAI-like).
        return torch.exp(-0.5 * (t / 0.125) ** 2)

    wz = _1d(pz)[:, None, None]
    wy = _1d(py)[None, :, None]
    wx = _1d(px)[None, None, :]
    w = wz * wy * wx
    w = w / w.max().clamp_min(1e-8)
    return w[None, None]


def _batch_metrics(
    logits,
    y,
    *,
    spacing_zyx: tuple[float, float, float] | None = None,
    compute_surface: bool = False,
) -> dict[str, float]:
    import torch

    # Generic_UNet with deep supervision can return a list; we disable DS, but
    # still accept list/tuple and take the full-resolution head.
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    pred = torch.argmax(logits, dim=1).detach().cpu().numpy() > 0
    # y is (B,1,Z,Y,X) float mask from DiceCELoss setup
    target = y.detach().cpu().numpy() > 0.5
    if target.ndim == 5 and target.shape[1] == 1:
        target = target[:, 0]
    # Aggregate per-volume in the batch, then average.
    rows: list[dict[str, float]] = []
    for i in range(pred.shape[0]):
        rows.append(
            binary_seg_metrics(
                pred[i],
                target[i],
                spacing_zyx=spacing_zyx,
                compute_surface=compute_surface,
            )
        )
    return average_metrics(rows)


def _log_dual_eval_comparison(
    baseline_both: dict[str, dict[str, float]],
    final_both: dict[str, dict[str, float]],
) -> None:
    """Print baseline vs best-ckpt for fg_centered and volume_center protocols."""
    from agentic_radiogen.imaging.tumor_models.finetune.metrics import _LOG_KEYS

    # Full overlap / volume / surface suite (not dice-only).
    keys = tuple(k for k in _LOG_KEYS if k != "loss") + ("loss",)
    log("[finetune] === Final comparison: catalog baseline vs best fine-tuned ckpt ===", enabled=True)
    log(
        "[finetune] protocols: fg_centered = patch on GT nodule; "
        "full_volume = sliding-window inference on the whole scan",
        enabled=True,
    )
    header = (
        f"{'method':<16} {'metric':<12} {'baseline':>10} {'finetuned':>10} {'delta':>10}"
    )
    log(f"[finetune] {header}", enabled=True)
    log(f"[finetune] {'-' * len(header)}", enabled=True)
    for method in ("fg_centered", "full_volume"):
        b = baseline_both.get(method) or {}
        f = final_both.get(method) or {}
        for k in keys:
            bv = float(b.get(k, float("nan")))
            fv = float(f.get(k, float("nan")))
            if np.isfinite(bv) and np.isfinite(fv):
                delta = fv - bv
                log(
                    f"[finetune] {method:<16} {k:<12} {bv:10.4f} {fv:10.4f} {delta:+10.4f}",
                    enabled=True,
                )
            else:
                b_s = f"{bv:.4f}" if np.isfinite(bv) else "nan"
                f_s = f"{fv:.4f}" if np.isfinite(fv) else "nan"
                log(
                    f"[finetune] {method:<16} {k:<12} {b_s:>10} {f_s:>10} {'n/a':>10}",
                    enabled=True,
                )


def _build_dice_ce_loss(monai_mod) -> Any:
    """Prefer MONAI DiceCELoss; fall back to a torch-only Dice+CE for nnU-Net runs."""
    if monai_mod is not None:
        from monai.losses import DiceCELoss

        return DiceCELoss(to_onehot_y=True, softmax=True)
    return _TorchDiceCELoss()


class _TorchDiceCELoss:
    """Minimal Dice + CE when MONAI is not installed (nnU-Net backend)."""

    def __call__(self, logits, target):
        import torch
        import torch.nn.functional as F

        # logits: (B,C,…)  target: (B,1,…) float {0,1}
        if target.ndim == logits.ndim and target.shape[1] == 1:
            tgt = target[:, 0].long()
        else:
            tgt = target.long()
        ce = F.cross_entropy(logits, tgt)
        probs = torch.softmax(logits, dim=1)
        # one-hot for dice on foreground class 1
        n_class = logits.shape[1]
        tgt_oh = F.one_hot(tgt.clamp(0, n_class - 1), num_classes=n_class)
        # (B,Z,Y,X,C) → (B,C,Z,Y,X)
        tgt_oh = tgt_oh.permute(0, -1, *range(1, tgt_oh.ndim - 1)).float()
        dims = tuple(range(2, probs.ndim))
        inter = (probs * tgt_oh).sum(dim=dims)
        denom = probs.sum(dim=dims) + tgt_oh.sum(dim=dims)
        dice = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
        return ce + dice


def _peek_lora_rank(ckpt_path: Path) -> int:
    import torch

    try:
        blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return 0
    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        is_lora_checkpoint,
        lora_rank_from_checkpoint,
    )

    rank = lora_rank_from_checkpoint(blob)
    if rank > 0:
        return rank
    return 1 if is_lora_checkpoint(blob) else 0


def _ckpt_has_lora(ckpt_path: Path) -> bool:
    import torch

    try:
        blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return False
    from agentic_radiogen.imaging.tumor_models.finetune.lora import is_lora_checkpoint

    return bool(is_lora_checkpoint(blob))


def _ensure_lora_wrap(model, rank: int):
    if int(rank) < 1:
        return model
    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        apply_lora,
        count_lora_modules,
        mark_only_lora_trainable,
    )

    if count_lora_modules(model) == 0:
        apply_lora(model, int(rank))
    else:
        mark_only_lora_trainable(model)
    return model


def _native_foundation_kind(model_id: str) -> str:
    mid = str(model_id or "").strip().lower().replace("-", "_")
    if mid in {"monai_vista3d", "vista3d", "vista_3d"}:
        return "vista"
    if mid in {"voxtell", "vox_tell", "voxtell_v1"}:
        return "voxtell"
    if mid in {"biomedparse_v2", "biomedparse", "biomedparse2", "biomed_parse"}:
        return "biomedparse"
    return ""


def _reload_finetune_weights(
    model,
    ckpt_path: Path,
    *,
    device,
    is_vista: bool,
    lora_rank: int = 0,
    native_kind: str = "",
):
    """Reload FT / agentic weights; foundation models use native loaders."""
    ckpt_rank = _peek_lora_rank(ckpt_path)
    if int(lora_rank) > 0 and ckpt_rank > 0 and int(lora_rank) != ckpt_rank:
        log(
            f"[finetune] WARNING: --lora {lora_rank} but checkpoint rank={ckpt_rank}; "
            f"keeping checkpoint adapters (r={ckpt_rank})",
            enabled=True,
        )
    kind = native_kind or ("vista" if is_vista else "")
    if kind == "vista":
        from agentic_radiogen.imaging.tumor_models.finetune.vista3d_weights import (
            load_vista3d_for_finetune,
        )

        # LoRA dumps change key names (*.conv.weight); build net then wrap, then load.
        model, _ = load_vista3d_for_finetune(
            ckpt_path,
            device=device,
            verbose=True,
            load_weights=not bool(ckpt_rank),
        )
        if ckpt_rank:
            model = _ensure_lora_wrap(model, ckpt_rank)
            soft_load(model, ckpt_path, map_location=device)
        return model
    if kind == "voxtell":
        from agentic_radiogen.imaging.tumor_models.finetune.voxtell_weights import (
            load_voxtell_for_finetune,
        )

        model, _ = load_voxtell_for_finetune(
            ckpt_path,
            device=device,
            verbose=True,
            load_weights=not bool(ckpt_rank),
        )
        if ckpt_rank:
            model = _ensure_lora_wrap(model, ckpt_rank)
            soft_load(model, ckpt_path, map_location=device)
        return model
    if kind == "biomedparse":
        from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
            load_biomedparse_for_finetune,
        )

        model, _ = load_biomedparse_for_finetune(
            ckpt_path,
            device=device,
            verbose=True,
            load_weights=not bool(ckpt_rank),
        )
        if ckpt_rank:
            model = _ensure_lora_wrap(model, ckpt_rank)
            soft_load(model, ckpt_path, map_location=device)
        return model
    if ckpt_rank:
        model = _ensure_lora_wrap(model, ckpt_rank)
    elif not _ckpt_has_lora(ckpt_path):
        from agentic_radiogen.imaging.tumor_models.finetune.lora import (
            count_lora_modules,
            zero_lora_delta,
        )

        if count_lora_modules(model) > 0:
            # Best ckpt may still be the unwrapped catalog baseline.
            zero_lora_delta(model)
    soft_load(model, ckpt_path, map_location=device)
    return model


def soft_load(model, ckpt_path: Path, *, map_location) -> None:
    import torch

    try:
        blob = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt_path), map_location=map_location)
    except Exception as exc:
        log(
            f"[finetune] Could not load checkpoint {ckpt_path} ({exc}); "
            "training from scratch",
            enabled=True,
        )
        return
    if isinstance(blob, dict):
        for key in ("state_dict", "model", "network", "model_state_dict"):
            if key in blob and isinstance(blob[key], dict):
                blob = blob[key]
                break
    if not isinstance(blob, dict):
        log(
            f"[finetune] Could not interpret checkpoint {ckpt_path}; training from scratch",
            enabled=True,
        )
        return
    cleaned = {}
    for k, v in blob.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        cleaned[nk] = v
    model_sd = model.state_dict()
    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        count_lora_modules,
        remap_unwrapped_keys,
        zero_lora_delta,
    )

    ckpt_is_lora = any("lora_" in str(k) for k in cleaned)
    if count_lora_modules(model) > 0 and not ckpt_is_lora:
        cleaned = remap_unwrapped_keys(cleaned, model_sd)
        zero_lora_delta(model)
    shape_ok = {
        k: v
        for k, v in cleaned.items()
        if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape)
    }
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    # LoRA adapters are absent from catalog / full-FT dumps; do not count them
    # as a backbone mismatch when restoring unwrapped weights.
    count_keys = [k for k in model_sd if not (not ckpt_is_lora and "lora_" in str(k))]
    n_model = len(count_keys) if count_keys else len(model_sd)
    n_matched = sum(1 for k in shape_ok if k in set(count_keys))
    frac = float(n_matched) / float(max(n_model, 1))
    log(
        f"[finetune] Soft-loaded {ckpt_path} into {type(model).__name__}: "
        f"shape_matched={n_matched}/{n_model} ({frac:.1%}) "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=True,
    )
    if frac < 0.5:
        log(
            "[finetune] WARNING: pretrained overlap <50% — architecture mismatch "
            "(e.g. nnU-Net weights into MONAI UNet). Baseline metrics are NOT the "
            "pretrained model; use backend=nnunet so Generic_UNet is rebuilt from plans.pkl.",
            enabled=True,
        )


def _save_ckpt(
    out: Path,
    *,
    model,
    cfg: FineTuneConfig,
    epoch: int,
    pretrained: Path,
    train_metrics: dict[str, float] | None,
    eval_metrics: dict[str, float] | None,
    baseline: dict[str, float] | None,
    mode: str,
    backend_name: str,
) -> None:
    import torch

    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        count_lora_modules,
        lora_rank_from_model,
    )

    wrapped = count_lora_modules(model) > 0
    lora_rank = (
        (int(getattr(cfg, "lora_rank", 0) or 0) or lora_rank_from_model(model))
        if wrapped
        else None
    )
    torch.save(
        {
            "model": cfg.model,
            "dataset": cfg.dataset,
            "mode": mode,
            "backend": backend_name,
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "lora_rank": lora_rank,
            "pretrained": str(pretrained),
            "train_metrics": train_metrics,
            "eval_metrics": eval_metrics,
            "baseline_metrics": baseline,
        },
        out,
    )


def _work_dir(cfg: FineTuneConfig) -> Path:
    if cfg.work_dir is not None:
        return Path(cfg.work_dir).expanduser().resolve()
    return (
        Path("outputs") / "finetune" / f"{cfg.model}_{cfg.dataset}_{normalize_mode(cfg.mode)}"
    ).resolve()


def set_encoder_trainable(model, *, trainable: bool) -> int:
    """Freeze/unfreeze encoder (backbone); keep decoder/seg head as-is when freezing.

    Returns the number of parameter tensors whose ``requires_grad`` was set.
    """
    encoder_mods = _encoder_modules(model)
    n = 0
    if encoder_mods:
        for mod in encoder_mods:
            for p in mod.parameters():
                p.requires_grad = bool(trainable)
                n += 1
        return n
    # Fallback: freeze/unfreeze the first half of named parameters.
    named = list(model.named_parameters())
    cut = max(1, len(named) // 2)
    for _name, p in named[:cut]:
        p.requires_grad = bool(trainable)
        n += 1
    return n


def _encoder_modules(model) -> list[Any]:
    """Return encoder submodules for nnU-Net Generic_UNet, VISTA-3D, or MONAI UNet."""
    mods: list[Any] = []
    # nnU-Net v1 Generic_UNet
    ctx = getattr(model, "conv_blocks_context", None)
    if ctx is not None:
        mods.extend(list(ctx))
        td = getattr(model, "td", None)
        if td is not None:
            mods.extend(list(td))
        return mods
    # VISTA-3D wrapper: freeze image encoder, keep class/point heads trainable.
    vista = getattr(model, "vista", None)
    if vista is not None:
        enc = getattr(vista, "image_encoder", None)
        if enc is not None:
            return [enc]
    voxtell = getattr(model, "voxtell", None)
    if voxtell is not None:
        enc = getattr(voxtell, "encoder", None)
        if enc is not None:
            return [enc]
    biomedparse = getattr(model, "biomedparse", None)
    if biomedparse is not None:
        enc = getattr(biomedparse, "backbone", None)
        if enc is not None:
            return [enc]
    enc = getattr(model, "image_encoder", None)
    if enc is not None:
        return [enc]
    # MONAI UNet: Sequential of Down…Bottom…Up… — freeze the down path.
    seq = getattr(model, "model", None)
    if seq is not None and hasattr(seq, "__len__") and len(seq) >= 2:
        # First half of blocks ≈ encoder + bottleneck.
        cut = max(1, len(seq) // 2)
        mods.extend([seq[i] for i in range(cut)])
        return mods
    return []


def apply_train_augmentations(
    image: np.ndarray, label: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Safe CT tumor-seg augs: axis flips, 90° in-plane rot, mild intensity.

    Applied on the cropped patch. Label receives geometric transforms only.
    nnU-Net patches are often non-cubic (e.g. 80×192×160); ``rot90`` can swap
    Y/X, so the result is center-cropped/padded back to the input shape.
    """
    img = np.asarray(image, dtype=np.float32)
    lab = np.asarray(label, dtype=np.float32)
    target_shape = tuple(int(s) for s in img.shape)
    # Axis flips (z, y, x).
    for axis in (0, 1, 2):
        if float(np.random.rand()) < 0.5:
            img = np.flip(img, axis=axis)
            lab = np.flip(lab, axis=axis)
    # 90° rotations in-plane (axes y,x → 1,2).
    k = int(np.random.randint(0, 4))
    if k:
        img = np.rot90(img, k=k, axes=(1, 2))
        lab = np.rot90(lab, k=k, axes=(1, 2))
    if tuple(img.shape) != target_shape:
        img, lab = _center_crop_or_pad_pair(img, lab, target_shape)
    # Mild intensity jitter (image only).
    if float(np.random.rand()) < 0.8:
        scale = float(np.random.uniform(0.9, 1.1))
        shift = float(np.random.uniform(-0.1, 0.1))
        img = img * scale + shift
    # Contiguous arrays for torch.
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def _center_crop_or_pad_pair(
    image: np.ndarray,
    label: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Center-crop or zero-pad ``image``/``label`` to ``shape`` (z,y,x)."""
    out_i = np.zeros(shape, dtype=np.float32)
    out_l = np.zeros(shape, dtype=np.float32)
    src_shape = image.shape
    src_slices = []
    dst_slices = []
    for s_src, s_dst in zip(src_shape, shape):
        if s_src >= s_dst:
            start = (s_src - s_dst) // 2
            src_slices.append(slice(start, start + s_dst))
            dst_slices.append(slice(0, s_dst))
        else:
            start = (s_dst - s_src) // 2
            src_slices.append(slice(0, s_src))
            dst_slices.append(slice(start, start + s_src))
    out_i[dst_slices[0], dst_slices[1], dst_slices[2]] = image[
        src_slices[0], src_slices[1], src_slices[2]
    ]
    out_l[dst_slices[0], dst_slices[1], dst_slices[2]] = label[
        src_slices[0], src_slices[1], src_slices[2]
    ]
    return out_i, out_l


class NiftiSegDataset:
    """NIfTI dataset with nnU-Net-style foreground-aware patch sampling."""

    def __init__(
        self,
        cases: list[CasePair],
        *,
        patch_size: tuple[int, int, int],
        training: bool = True,
        intensity: dict[str, float] | None = None,
        preprocess_spec=None,
        organ_cut: bool = True,
        fg_oversample: float = 0.67,
        augm: bool = False,
        prompts: dict[str, str] | None = None,
    ) -> None:
        from agentic_radiogen.imaging.ct_preprocess import (
            CTPreprocessSpec,
            spec_from_finetune_meta,
        )

        self.cases = cases
        self.patch_size = patch_size
        self.training = training
        self.intensity = intensity
        self.fg_oversample = float(fg_oversample)
        self.augm = bool(augm)
        self.organ_cut = bool(organ_cut)
        self.prompts = dict(prompts or {})
        if preprocess_spec is not None:
            self.preprocess_spec = preprocess_spec
        elif intensity is not None:
            self.preprocess_spec = CTPreprocessSpec(
                scheme="nnunet", intensity=intensity
            )
        else:
            self.preprocess_spec = spec_from_finetune_meta(
                model_id="zscore", intensity=None
            )

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        from agentic_radiogen.imaging.ct_preprocess import preprocess_ct_volume

        case = self.cases[idx]
        image, spacing = _load_nifti_with_spacing(case.image)
        label, _ = _load_nifti_with_spacing(case.label)
        if label.shape != image.shape:
            raise ValueError(
                f"Shape mismatch for {case.case_id}: "
                f"image {image.shape} vs label {label.shape}"
            )
        from agentic_radiogen.imaging.organ_fov import apply_organ_fov_cut

        image, label_cut, _ = apply_organ_fov_cut(
            case, image, label, enabled=self.organ_cut
        )
        if label_cut is not None:
            label = label_cut
        pp = preprocess_ct_volume(
            image, spacing, self.preprocess_spec, label=label
        )
        image = pp.image
        label = (
            pp.label
            if pp.label is not None
            else (label > 0).astype(np.float32)
        )
        spacing = pp.spacing_zyx
        image_t, label_t = _crop_or_pad(
            image,
            label,
            self.patch_size,
            training=self.training,
            fg_oversample=self.fg_oversample,
        )
        if self.training and self.augm:
            image_t, label_t = apply_train_augmentations(image_t, label_t)
        out = {
            "image": torch.from_numpy(image_t[None]).float(),
            "label": torch.from_numpy(label_t[None]).float(),
            "spacing_zyx": torch.tensor(spacing, dtype=torch.float32),
            "case_id": case.case_id,
        }
        if self.prompts:
            out["prompt"] = self.prompts.get(case.case_id, "lung tumor")
        return out


def _load_nifti(path: Path) -> np.ndarray:
    arr, _ = _load_nifti_with_spacing(path)
    return arr


def _load_nifti_with_spacing(
    path: Path,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    try:
        import nibabel as nib

        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)
        # Saved as (x,y,z); convert to (z,y,x).
        arr = np.squeeze(np.asarray(data, dtype=np.float32))
        if arr.ndim == 3:
            arr = np.transpose(arr, (2, 1, 0))
        zooms = img.header.get_zooms()[:3]
        # zooms follow (x,y,z) → spacing_zyx
        spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
        return arr, spacing
    except Exception:
        pass
    try:
        import SimpleITK as sitk

        img = sitk.ReadImage(str(path))
        arr = np.asarray(sitk.GetArrayFromImage(img), dtype=np.float32)
        sp = img.GetSpacing()  # (dx, dy, dz)
        spacing = (float(sp[2]), float(sp[1]), float(sp[0]))
        return np.squeeze(arr), spacing
    except Exception as exc:
        raise RuntimeError(f"Failed to load {path}: {exc}") from exc

def _zscore(vol: np.ndarray) -> np.ndarray:
    mu = float(vol.mean())
    sd = float(vol.std())
    if sd < 1e-6:
        return vol - mu
    return (vol - mu) / sd


def _crop_or_pad(
    image: np.ndarray,
    label: np.ndarray,
    patch: tuple[int, int, int],
    *,
    training: bool,
    fg_oversample: float = 0.67,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop/pad a patch; prefer crops that contain tumor (LIDC nodules are tiny)."""
    z, y, x = image.shape
    pz, py, px = patch
    out_i = np.zeros(patch, dtype=np.float32)
    out_l = np.zeros(patch, dtype=np.float32)

    fg = np.argwhere(label > 0.5)
    use_fg = fg.shape[0] > 0 and (
        (not training and fg_oversample >= 1.0 - 1e-6)
        or (training and float(np.random.rand()) < fg_oversample)
        or (not training and float(np.random.rand()) < fg_oversample)
    )

    if use_fg:
        if training:
            # Place a random FG voxel uniformly inside the patch window.
            pick = fg[int(np.random.randint(0, fg.shape[0]))]
            z0 = _fg_window_start(int(pick[0]), pz, z, jitter=True)
            y0 = _fg_window_start(int(pick[1]), py, y, jitter=True)
            x0 = _fg_window_start(int(pick[2]), px, x, jitter=True)
        else:
            # Eval: center on FG centroid so metrics reflect real nodules.
            center = fg.mean(axis=0)
            z0 = _fg_window_start(int(round(center[0])), pz, z, jitter=False)
            y0 = _fg_window_start(int(round(center[1])), py, y, jitter=False)
            x0 = _fg_window_start(int(round(center[2])), px, x, jitter=False)
    else:

        def _start(size: int, win: int) -> int:
            if size <= win:
                return 0
            if training:
                return int(np.random.randint(0, size - win + 1))
            return max(0, (size - win) // 2)

        z0, y0, x0 = _start(z, pz), _start(y, py), _start(x, px)

    z1, y1, x1 = min(z0 + pz, z), min(y0 + py, y), min(x0 + px, x)
    sl_z, sl_y, sl_x = z1 - z0, y1 - y0, x1 - x0
    out_i[:sl_z, :sl_y, :sl_x] = image[z0:z1, y0:y1, x0:x1]
    out_l[:sl_z, :sl_y, :sl_x] = label[z0:z1, y0:y1, x0:x1]
    return out_i, out_l


def _fg_window_start(coord: int, win: int, size: int, *, jitter: bool) -> int:
    """Start index so ``coord`` lies inside ``[start, start+win)`` (clipped)."""
    if size <= win:
        return 0
    # Valid starts that keep coord in the window: [coord-win+1, coord]
    lo = max(0, coord - win + 1)
    hi = min(coord, size - win)
    if hi < lo:
        return int(np.clip(coord - win // 2, 0, size - win))
    if jitter:
        return int(np.random.randint(lo, hi + 1))
    return int(np.clip(coord - win // 2, 0, size - win))
