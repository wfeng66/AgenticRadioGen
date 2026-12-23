"""Run segmentation from an AgenticRadioGen fine-tune checkpoint (``--seg-ckpt``).

Fine-tune ``--out-ckpt`` files store ``state_dict`` plus metadata
(``model``, ``backend``, ``pretrained``). Inference rebuilds the catalog
architecture (plans next to ``pretrained``) and loads the fine-tuned weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentic_radiogen.util.progress import log


def resolve_local_path(path: Path | str) -> Path:
    """Map WSL ``/mnt/<drive>/...`` paths to Windows when needed."""
    raw = str(path).replace("\\", "/")
    p = Path(path).expanduser()
    if p.exists():
        return p.resolve()
    if raw.startswith("/mnt/") and len(raw) > 7 and raw[5].isalpha() and raw[6] == "/":
        drive = raw[5].upper()
        mapped = Path(f"{drive}:/") / raw[7:]
        if mapped.exists():
            return mapped.resolve()
    return p


def load_checkpoint_blob(ckpt_path: Path) -> dict[str, Any]:
    import torch

    path = resolve_local_path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"--seg-ckpt not found: {path}")
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(path), map_location="cpu")
    if not isinstance(blob, dict):
        raise ValueError(f"--seg-ckpt is not a dict checkpoint: {path}")
    return blob


def is_agentic_finetune_blob(blob: dict[str, Any]) -> bool:
    return (
        isinstance(blob.get("state_dict"), dict)
        and blob.get("backend") is not None
        and blob.get("pretrained") is not None
    )


def resolve_arch_checkpoint(
    blob: dict[str, Any],
    *,
    force_model_id: str | None = None,
) -> tuple[Path, str, str]:
    """Return ``(arch_ckpt, model_id, backend)`` used to rebuild the network."""
    model_id = str(
        force_model_id or blob.get("model") or ""
    ).strip() or "nnunet_msd_lung"
    backend = str(blob.get("backend") or "").strip().lower()
    if not backend:
        backend = "nnunet" if "nnunet" in model_id.lower() else "monai"

    pretrained_raw = blob.get("pretrained")
    candidates: list[Path] = []
    if pretrained_raw:
        candidates.append(resolve_local_path(str(pretrained_raw)))

    # Fall back to catalog pristine / fold checkpoint for this model.
    try:
        from agentic_radiogen.imaging.tumor_models.finetune.base import FineTuneConfig
        from agentic_radiogen.imaging.tumor_models.finetune.resolve import (
            resolve_catalog_pretrained,
        )

        cfg = FineTuneConfig(
            model=model_id,
            dataset="unused",
            data_path=Path("."),
            out_ckpt=Path("outputs") / "finetune" / "_seg_ckpt_probe.pt",
            allow_download=True,
            dry_run=True,
        )
        candidates.append(resolve_catalog_pretrained(cfg, verbose=False))
    except Exception:
        pass

    for cand in candidates:
        if cand is not None and Path(cand).is_file():
            return Path(cand), model_id, backend
    raise FileNotFoundError(
        f"Cannot resolve architecture checkpoint for --seg-ckpt "
        f"(model={model_id!r}). Set --seg-model and ensure catalog weights "
        f"exist under data_cache/seg_models/."
    )


def extract_state_dict(blob: dict[str, Any]) -> dict[str, Any]:
    if isinstance(blob.get("state_dict"), dict):
        src = blob["state_dict"]
    else:
        src = blob
        for key in ("model_state_dict", "network", "model"):
            if key in blob and isinstance(blob[key], dict):
                # Prefer nested weight dicts; skip string metadata "model".
                sample = next(iter(blob[key].values()), None)
                if hasattr(sample, "shape"):
                    src = blob[key]
                    break
    cleaned: dict[str, Any] = {}
    for k, v in src.items():
        nk = k[len("module.") :] if isinstance(k, str) and k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def run_seg_checkpoint_mask(
    volume: np.ndarray,
    ckpt_path: Path | str,
    *,
    spacing_zyx: tuple[float, float, float] | None = None,
    force_model_id: str | None = None,
    device: str | None = None,
    verbose: bool = True,
    patient_id: str | None = None,
    disease: str | None = None,
) -> tuple[np.ndarray, str, str]:
    """Return ``(mask, backend_label, model_id)`` from a fine-tuned checkpoint."""
    path = resolve_local_path(ckpt_path)
    blob = load_checkpoint_blob(path)
    spacing = tuple(float(v) for v in (spacing_zyx or (1.0, 1.0, 1.0)))

    if is_agentic_finetune_blob(blob):
        arch_ckpt, model_id, backend = resolve_arch_checkpoint(
            blob, force_model_id=force_model_id
        )
        state = extract_state_dict(blob)
    else:
        # Native nnU-Net / raw state_dict: architecture + weights from this file.
        model_id = (force_model_id or "nnunet_msd_lung").strip() or "nnunet_msd_lung"
        backend = "nnunet" if "nnunet" in model_id.lower() else "monai"
        arch_ckpt = path
        state = extract_state_dict(blob)

    log(
        f"[seg-ckpt] Loading fine-tuned weights from {path.name} "
        f"(model={model_id}, backend={backend}, arch={arch_ckpt.name})",
        enabled=verbose,
    )

    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    if backend in {"nnunet", "nnunetv1", "nnunet-v1"}:
        mask = _predict_nnunet(
            volume,
            spacing_zyx=spacing,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
        )
    elif "vista" in str(model_id).lower() or backend in {"monai_vista3d"}:
        mask = _predict_vista(
            volume,
            spacing_zyx=spacing,
            arch_ckpt=arch_ckpt,
            state=state,
            model_id=model_id,
            device=torch_device,
            verbose=verbose,
        )
    elif "voxtell" in str(model_id).lower() or backend in {"voxtell"}:
        mask = _predict_voxtell(
            volume,
            spacing_zyx=spacing,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
            patient_id=patient_id,
            disease=disease,
        )
    elif "biomedparse" in str(model_id).lower() or backend in {"biomedparse_v2"}:
        mask = _predict_biomedparse(
            volume,
            spacing_zyx=spacing,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
            patient_id=patient_id,
            disease=disease,
        )
    elif backend in {"monai", "monai_bundle"}:
        mask = _predict_monai_unet(
            volume,
            spacing_zyx=spacing,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
        )
    else:
        raise ValueError(
            f"Unsupported fine-tune backend '{backend}' in --seg-ckpt. "
            "Supported: nnunet, monai, vista3d, voxtell, biomedparse_v2."
        )

    label = f"finetune:{path.name}"
    return np.asarray(mask, dtype=bool), label, model_id


def _predict_nnunet(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
) -> np.ndarray:
    from agentic_radiogen.imaging.ct_preprocess import (
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.nnunet_weights import (
        load_nnunet_v1_network,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    import torch

    model, meta = load_nnunet_v1_network(arch_ckpt, device=device, verbose=verbose)
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora_if_needed

    apply_lora_if_needed(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    n_loaded = n_model - len(missing)
    log(
        f"[seg-ckpt] Applied fine-tuned state_dict "
        f"loaded={n_loaded}/{n_model} missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if n_loaded / max(n_model, 1) < 0.5:
        raise RuntimeError(
            f"Fine-tuned weight overlap too low ({n_loaded}/{n_model}); "
            "check --seg-ckpt matches --seg-model / architecture."
        )

    model.eval()
    patch_size = tuple(meta.get("patch_size") or (80, 192, 160))
    spec = spec_from_finetune_meta(
        model_id="nnunet_msd_lung",
        intensity=meta.get("intensity"),
        target_spacing_zyx=meta.get("target_spacing_zyx"),
    )
    from agentic_radiogen.imaging.organ_fov import (
        decide_and_cut_volume,
        restore_pred_to_full_fov,
    )

    full_shape = tuple(int(v) for v in np.asarray(volume).shape)
    volume_cut, cut_rec = decide_and_cut_volume(
        volume, spacing_zyx, dataset="nsclc", enabled=True
    )
    pp = preprocess_ct_volume(volume_cut, spacing_zyx, spec)
    x = torch.from_numpy(pp.image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=patch_size, overlap=0.5
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred_model = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    pred = pred_to_original_grid(pred_model, pp)
    return restore_pred_to_full_fov(pred, cut_rec, full_shape).astype(bool)


def _predict_vista(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    arch_ckpt: Path,
    state: dict[str, Any],
    model_id: str,
    device,
    verbose: bool,
) -> np.ndarray:
    from agentic_radiogen.imaging.ct_preprocess import (
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.vista3d_weights import (
        load_vista3d_for_finetune,
    )

    import torch

    # Prefer loading via native helper when arch_ckpt is usable; else rebuild + state.
    try:
        model, meta = load_vista3d_for_finetune(
            arch_ckpt, device=device, verbose=verbose
        )
        from agentic_radiogen.imaging.tumor_models.finetune.lora import (
            apply_lora_if_needed,
        )

        apply_lora_if_needed(model, state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        log(
            f"[seg-ckpt] VISTA fine-tuned load "
            f"missing={len(missing)} unexpected={len(unexpected)}",
            enabled=verbose,
        )
    except Exception:
        model, meta = load_vista3d_for_finetune(
            arch_ckpt, device=device, verbose=verbose
        )
    model.eval()
    patch_size = tuple(meta.get("patch_size") or (128, 128, 128))
    spec = spec_from_finetune_meta(
        model_id=model_id or "monai_vista3d",
        target_spacing_zyx=meta.get("target_spacing_zyx"),
    )
    from agentic_radiogen.imaging.organ_fov import (
        decide_and_cut_volume,
        restore_pred_to_full_fov,
    )

    full_shape = tuple(int(v) for v in np.asarray(volume).shape)
    volume_cut, cut_rec = decide_and_cut_volume(
        volume, spacing_zyx, dataset="nsclc", enabled=True
    )
    pp = preprocess_ct_volume(volume_cut, spacing_zyx, spec)
    x = torch.from_numpy(pp.image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=patch_size, overlap=0.5
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred_model = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    pred = pred_to_original_grid(pred_model, pp)
    return restore_pred_to_full_fov(pred, cut_rec, full_shape).astype(bool)


def _prompt_for_patient(
    patient_id: str | None,
    *,
    disease: str | None,
    verbose: bool,
) -> str | None:
    pid = (patient_id or "").strip()
    if not pid:
        return None
    from agentic_radiogen.agents.seg_prompt import SegPromptAgent

    return SegPromptAgent(allow_download=True, verbose=verbose).prompt_for(
        pid, disease=disease
    )


def _predict_voxtell(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
    patient_id: str | None = None,
    disease: str | None = None,
) -> np.ndarray:
    from agentic_radiogen.imaging.ct_preprocess import (
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.voxtell_weights import (
        load_voxtell_for_finetune,
    )

    import torch

    prompt = _prompt_for_patient(patient_id, disease=disease, verbose=verbose)
    model, meta = load_voxtell_for_finetune(
        arch_ckpt, device=device, verbose=verbose, prompt=prompt
    )
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora_if_needed

    apply_lora_if_needed(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    log(
        f"[seg-ckpt] VoxTell fine-tuned load "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if prompt and hasattr(model, "set_prompts"):
        model.set_prompts([prompt])
    model.eval()
    patch_size = tuple(meta.get("patch_size") or (192, 192, 192))
    spec = spec_from_finetune_meta(model_id="voxtell")
    from agentic_radiogen.imaging.organ_fov import (
        decide_and_cut_volume,
        restore_pred_to_full_fov,
    )

    full_shape = tuple(int(v) for v in np.asarray(volume).shape)
    volume_cut, cut_rec = decide_and_cut_volume(
        volume, spacing_zyx, dataset="nsclc", enabled=True
    )
    pp = preprocess_ct_volume(volume_cut, spacing_zyx, spec)
    x = torch.from_numpy(pp.image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=patch_size, overlap=0.5, prompt=prompt
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred_model = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    pred = pred_to_original_grid(pred_model, pp)
    return restore_pred_to_full_fov(pred, cut_rec, full_shape).astype(bool)


def _predict_biomedparse(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
    patient_id: str | None = None,
    disease: str | None = None,
) -> np.ndarray:
    from agentic_radiogen.imaging.ct_preprocess import (
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
        load_biomedparse_for_finetune,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    import torch

    prompt = _prompt_for_patient(patient_id, disease=disease, verbose=verbose)
    model, meta = load_biomedparse_for_finetune(
        arch_ckpt, device=device, verbose=verbose, prompt=prompt
    )
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora_if_needed

    apply_lora_if_needed(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    log(
        f"[seg-ckpt] BiomedParse v2 fine-tuned load "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if prompt and hasattr(model, "set_prompts"):
        model.set_prompts([prompt])
    model.eval()
    patch_size = tuple(meta.get("patch_size") or (16, 512, 512))
    spec = spec_from_finetune_meta(model_id="biomedparse_v2")
    from agentic_radiogen.imaging.organ_fov import (
        decide_and_cut_volume,
        restore_pred_to_full_fov,
    )

    full_shape = tuple(int(v) for v in np.asarray(volume).shape)
    volume_cut, cut_rec = decide_and_cut_volume(
        volume, spacing_zyx, dataset="nsclc", enabled=True
    )
    pp = preprocess_ct_volume(volume_cut, spacing_zyx, spec)
    x = torch.from_numpy(pp.image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=patch_size, overlap=0.5, prompt=prompt
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred_model = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    pred = pred_to_original_grid(pred_model, pp)
    return restore_pred_to_full_fov(pred, cut_rec, full_shape).astype(bool)


def _predict_monai_unet(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
) -> np.ndarray:
    del arch_ckpt
    import torch
    from monai.networks.nets import UNet

    from agentic_radiogen.imaging.ct_preprocess import (
        pred_to_original_grid,
        preprocess_ct_volume,
        spec_from_finetune_meta,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora_if_needed

    apply_lora_if_needed(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    n_loaded = n_model - len(missing)
    log(
        f"[seg-ckpt] MONAI UNet fine-tuned load "
        f"loaded={n_loaded}/{n_model} missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    model.eval()
    spec = spec_from_finetune_meta(model_id="zscore")
    from agentic_radiogen.imaging.organ_fov import (
        decide_and_cut_volume,
        restore_pred_to_full_fov,
    )

    full_shape = tuple(int(v) for v in np.asarray(volume).shape)
    volume_cut, cut_rec = decide_and_cut_volume(
        volume, spacing_zyx, dataset="nsclc", enabled=True
    )
    pp = preprocess_ct_volume(volume_cut, spacing_zyx, spec)
    x = torch.from_numpy(pp.image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=(96, 96, 96), overlap=0.5
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred_model = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    pred = pred_to_original_grid(pred_model, pp)
    return restore_pred_to_full_fov(pred, cut_rec, full_shape).astype(bool)
