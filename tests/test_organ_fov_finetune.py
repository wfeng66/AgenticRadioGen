"""Organ FOV cut used before fine-tune model preprocess."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agentic_radiogen.imaging.organ_fov import (
    OrganFovCut,
    apply_organ_fov_cut,
    ensure_organ_fov_cut,
    restore_pred_to_full_fov,
)
from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair, FineTuneConfig
from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti


def _toy_case(tmp_path: Path) -> tuple[CasePair, np.ndarray, np.ndarray]:
    cache = tmp_path / "_finetune_cache" / "R01-001"
    cache.mkdir(parents=True)
    image = np.full((40, 64, 64), -1000.0, dtype=np.float32)
    image[8:32, 16:48, 16:48] = -200.0
    label = np.zeros_like(image, dtype=np.uint8)
    label[16:22, 28:34, 28:34] = 1
    img_p = cache / "image.nii.gz"
    lab_p = cache / "label.nii.gz"
    _save_nifti(img_p, image, spacing_zyx=(2.5, 1.0, 1.0))
    _save_nifti(lab_p, label, spacing_zyx=(2.5, 1.0, 1.0))
    return CasePair(case_id="R01-001", image=img_p, label=lab_p), image, label


def test_organ_fov_cut_crops_image_and_label(tmp_path: Path) -> None:
    case, image, label = _toy_case(tmp_path)
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[12:28, 22:42, 22:42] = 1
    rec = ensure_organ_fov_cut(
        case, dataset="nsclc", cut_ratio=0.35, organ_mask=mask > 0
    )
    assert rec.should_cut
    assert rec.bbox is not None
    image_c, label_c, rec2 = apply_organ_fov_cut(case, image, label, enabled=True)
    assert rec2 is not None and rec2.should_cut
    assert image_c.shape != image.shape
    assert label_c is not None
    assert label_c.shape == image_c.shape
    assert int(label_c.sum()) == int(label.sum())  # tumor inside organ bbox + margin
    assert (case.image.parent / "organ_cut.json").is_file()


def test_restore_pred_pastes_back_to_full_fov() -> None:
    rec = OrganFovCut(
        should_cut=True,
        bbox=(slice(2, 6), slice(3, 8), slice(4, 10)),
        reason="test",
    )
    pred = np.ones((4, 5, 6), dtype=np.uint8)
    full = restore_pred_to_full_fov(pred, rec, (10, 12, 14))
    assert full.shape == (10, 12, 14)
    assert int(full.sum()) == 4 * 5 * 6
    assert int(full[2:6, 3:8, 4:10].sum()) == 4 * 5 * 6


def test_finetune_config_organ_cut_defaults() -> None:
    cfg = FineTuneConfig(
        model="nnunet",
        dataset="nsclc",
        data_path=Path("."),
        out_ckpt=Path("out.pt"),
    )
    assert cfg.organ_cut is True
    assert cfg.cut_ratio == 0.35


def test_prepare_organ_fov_requires_totalsegmentator(monkeypatch) -> None:
    from agentic_radiogen.imaging import organ_fov

    monkeypatch.setattr(organ_fov, "totalsegmentator_available", lambda: False)
    try:
        organ_fov.prepare_organ_fov_cache([], dataset="nsclc", enabled=True)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "totalsegmentator" in str(exc).lower()
        assert "--no-organ-cut" in str(exc)


def test_cli_cut_ratio_and_no_organ_cut() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_segmentation.py"
    spec = importlib.util.spec_from_file_location("finetune_cli_organ_cut", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.build_parser()
    args = p.parse_args(
        ["--model", "nnunet", "--data-path", ".", "--out-ckpt", "out.pt"]
    )
    assert args.cut_ratio == 0.35
    assert args.no_organ_cut is False
    args2 = p.parse_args(
        [
            "--model",
            "nnunet",
            "--data-path",
            ".",
            "--out-ckpt",
            "out.pt",
            "--cut-ratio",
            "0.2",
            "--no-organ-cut",
        ]
    )
    assert args2.cut_ratio == 0.2
    assert args2.no_organ_cut is True
