"""Unit tests for ``--lora`` rank wrapping on segmentation fine-tune."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _cli_mod():
    path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_segmentation.py"
    spec = importlib.util.spec_from_file_location("finetune_segmentation_lora_cli", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_seg_net():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class TinySeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Conv3d(1, 4, kernel_size=3, padding=1)
            self.head = nn.Conv3d(4, 2, kernel_size=1)
            self.fc = nn.Linear(2, 2)

        def forward(self, x):
            h = torch.relu(self.enc(x))
            return self.head(h)

    return TinySeg()


def test_cli_lora_default_and_rank() -> None:
    p = _cli_mod().build_parser()
    args = p.parse_args(
        ["--model", "nnunet", "--data-path", ".", "--out-ckpt", "out.pt"]
    )
    assert args.lora is None
    args2 = p.parse_args(
        [
            "--model",
            "nnunet",
            "--data-path",
            ".",
            "--out-ckpt",
            "out.pt",
            "--lora",
            "4",
        ]
    )
    assert args2.lora == 4


def test_cli_lora_requires_rank() -> None:
    p = _cli_mod().build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(
            ["--model", "nnunet", "--data-path", ".", "--out-ckpt", "out.pt", "--lora"]
        )


def test_cli_lora_rank_must_be_positive() -> None:
    mod = _cli_mod()
    with pytest.raises(SystemExit):
        mod.main(
            [
                "--model",
                "nnunet",
                "--data-path",
                ".",
                "--out-ckpt",
                "out.pt",
                "--lora",
                "0",
            ]
        )


def test_apply_lora_identity_and_only_adapters_trainable() -> None:
    torch = pytest.importorskip("torch")
    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        apply_lora,
        count_lora_modules,
        mark_only_lora_trainable,
    )

    torch.manual_seed(0)
    model = _tiny_seg_net()
    model.eval()
    x = torch.randn(1, 1, 8, 8, 8)
    with torch.no_grad():
        y0 = model(x).clone()

    apply_lora(model, 4)
    assert count_lora_modules(model) >= 2
    assert all(
        (not p.requires_grad) if "lora_" not in n else p.requires_grad
        for n, p in model.named_parameters()
    )
    model.eval()
    with torch.no_grad():
        y1 = model(x)
    assert torch.allclose(y0, y1, atol=1e-5, rtol=1e-5)
    assert len({p.device for p in model.parameters()}) == 1
    assert len({p.dtype for p in model.parameters()}) == 1

    # Accidental backbone unfreeze is undone before the optimizer is built.
    for p in model.parameters():
        p.requires_grad = True
    n_train, n_total = mark_only_lora_trainable(model)
    assert n_train > 0
    assert n_train < n_total
    assert all(
        p.requires_grad == ("lora_" in n) for n, p in model.named_parameters()
    )


def test_lora_wrap_follows_cuda_backbone() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora

    model = _tiny_seg_net().cuda()
    apply_lora(model, 4)
    assert all(p.is_cuda for p in model.parameters())
    x = torch.randn(1, 1, 8, 8, 8, device="cuda")
    with torch.no_grad():
        y = model(x)
    assert y.is_cuda


def test_lora_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from agentic_radiogen.imaging.tumor_models.finetune.base import FineTuneConfig
    from agentic_radiogen.imaging.tumor_models.finetune.lora import (
        apply_lora,
        apply_lora_if_needed,
        infer_lora_rank,
        is_lora_checkpoint,
        lora_rank_from_checkpoint,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        _reload_finetune_weights,
        _save_ckpt,
    )

    torch.manual_seed(1)
    model = _tiny_seg_net()
    apply_lora(model, 4)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("lora_b.weight"):
                p.add_(0.01)

    cfg = FineTuneConfig(
        model="nnunet",
        dataset="ntcia",
        data_path=tmp_path,
        out_ckpt=tmp_path / "lora.pt",
        lora_rank=4,
        device="cpu",
    )
    _save_ckpt(
        cfg.out_ckpt,
        model=model,
        cfg=cfg,
        epoch=1,
        pretrained=tmp_path / "catalog.pt",
        train_metrics=None,
        eval_metrics=None,
        baseline=None,
        mode="tune-only",
        backend_name="nnunet",
    )
    blob = torch.load(str(cfg.out_ckpt), map_location="cpu", weights_only=False)
    assert blob["lora_rank"] == 4
    assert is_lora_checkpoint(blob)
    assert lora_rank_from_checkpoint(blob) == 4
    assert infer_lora_rank(blob["state_dict"]) == 4

    fresh = _tiny_seg_net()
    apply_lora_if_needed(fresh, blob["state_dict"])
    missing, unexpected = fresh.load_state_dict(blob["state_dict"], strict=False)
    assert not missing
    assert not unexpected

    # Reload through the fine-tune helper (wrap + soft_load).
    rebuilt = _tiny_seg_net()
    rebuilt = _reload_finetune_weights(
        rebuilt, cfg.out_ckpt, device=torch.device("cpu"), is_vista=False, lora_rank=4
    )
    x = torch.randn(1, 1, 8, 8, 8)
    model.eval()
    rebuilt.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-5, rtol=1e-5)


def test_save_ckpt_baseline_stays_unwrapped(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from agentic_radiogen.imaging.tumor_models.finetune.base import FineTuneConfig
    from agentic_radiogen.imaging.tumor_models.finetune.lora import is_lora_checkpoint
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import _save_ckpt

    model = _tiny_seg_net()
    cfg = FineTuneConfig(
        model="nnunet",
        dataset="ntcia",
        data_path=tmp_path,
        out_ckpt=tmp_path / "base.pt",
        lora_rank=4,
        device="cpu",
    )
    _save_ckpt(
        cfg.out_ckpt,
        model=model,
        cfg=cfg,
        epoch=0,
        pretrained=tmp_path / "catalog.pt",
        train_metrics=None,
        eval_metrics=None,
        baseline=None,
        mode="evl",
        backend_name="nnunet",
    )
    blob = torch.load(str(cfg.out_ckpt), map_location="cpu", weights_only=False)
    assert blob.get("lora_rank") in (None, 0)
    assert not is_lora_checkpoint(blob)
    assert all("lora_" not in k for k in blob["state_dict"])


def test_reload_unwrapped_ckpt_into_lora_model(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from agentic_radiogen.imaging.tumor_models.finetune.lora import apply_lora
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        _reload_finetune_weights,
    )

    torch.manual_seed(2)
    catalog = _tiny_seg_net()
    catalog.eval()
    x = torch.randn(1, 1, 8, 8, 8)
    with torch.no_grad():
        y_cat = catalog(x).clone()
    ckpt = tmp_path / "catalog.pt"
    torch.save({"state_dict": catalog.state_dict()}, ckpt)

    wrapped = _tiny_seg_net()
    apply_lora(wrapped, 4)
    with torch.no_grad():
        for name, p in wrapped.named_parameters():
            if name.endswith("lora_b.weight"):
                p.fill_(0.05)
    wrapped = _reload_finetune_weights(
        wrapped, ckpt, device=torch.device("cpu"), is_vista=False, lora_rank=4
    )
    wrapped.eval()
    with torch.no_grad():
        y = wrapped(x)
    assert torch.allclose(y_cat, y, atol=1e-5, rtol=1e-5)


def test_dry_run_records_lora_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune import (
        FineTuneConfig,
        run_finetune,
    )
    from agentic_radiogen.imaging.tumor_models.finetune import nnunet_trainer

    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel required")

    img = np.zeros((8, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8, 8), dtype=np.float32)
    lab[1:4, 1:4, 1:4] = 1
    root = tmp_path / "ntcia"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    for stem in ("a", "b"):
        nib.save(nib.Nifti1Image(img, np.eye(4)), str(root / "images" / f"{stem}.nii.gz"))
        nib.save(nib.Nifti1Image(lab, np.eye(4)), str(root / "labels" / f"{stem}.nii.gz"))

    fake_ckpt = tmp_path / "catalog" / "fold_0" / "pretrained.model"
    fake_ckpt.parent.mkdir(parents=True)
    fake_ckpt.write_bytes(b"fake")
    monkeypatch.setattr(
        nnunet_trainer,
        "resolve_catalog_pretrained",
        lambda cfg, verbose=True: fake_ckpt,
    )
    monkeypatch.setattr(
        nnunet_trainer,
        "resolve_train_init_checkpoint",
        lambda cfg, catalog=None: fake_ckpt,
    )
    out = tmp_path / "outputs" / "finetune" / "dry.json"
    run_finetune(
        FineTuneConfig(
            model="nnunet",
            dataset="ntcia",
            data_path=root,
            out_ckpt=out,
            work_dir=tmp_path / "work",
            mode="evl",
            dry_run=True,
            allow_download=False,
            lora_rank=4,
        )
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["lora_rank"] == 4
