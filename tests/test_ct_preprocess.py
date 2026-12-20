"""Shared CT preprocess (live pipeline ↔ fine-tune)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_radiogen.imaging.ct_preprocess import (
    VISTA_HU_MAX,
    VISTA_HU_MIN,
    VISTA_RESAMPLE_SPACING_ZYX,
    normalize_nnunet_ct,
    preprocess_ct_volume,
    resample_zyx,
    scale_intensity_vista,
    spec_from_finetune_meta,
)


def test_vista_spec_matches_bundle() -> None:
    spec = spec_from_finetune_meta(model_id="vista-3d")
    assert spec.scheme == "vista3d"
    assert spec.target_spacing_zyx == VISTA_RESAMPLE_SPACING_ZYX
    assert spec.crop_foreground is True


def test_voxtell_spec_zscore_and_crop() -> None:
    spec = spec_from_finetune_meta(model_id="voxtell")
    assert spec.scheme == "voxtell"
    assert spec.target_spacing_zyx is None
    assert spec.crop_foreground is True


def test_biomedparse_spec_lung_window() -> None:
    spec = spec_from_finetune_meta(model_id="biomedparse-v2")
    assert spec.scheme == "biomedparse_v2"
    image = np.array([-1000.0, -160.0, 590.0], dtype=np.float32)
    pp = preprocess_ct_volume(image.reshape(1, 1, 3), (1.0, 1.0, 1.0), spec)
    assert float(pp.image.min()) >= -1e-4
    assert float(pp.image.max()) <= 255.0 + 1e-3


def test_nnunet_spec_uses_intensity_and_spacing() -> None:
    intensity = {"mean": -100.0, "std": 50.0, "p_low": -1024.0, "p_high": 300.0}
    spacing = (1.25, 0.8, 0.8)
    spec = spec_from_finetune_meta(
        model_id="nnunet",
        intensity=intensity,
        target_spacing_zyx=spacing,
    )
    assert spec.scheme == "nnunet"
    assert spec.target_spacing_zyx == spacing
    assert spec.intensity == intensity


def test_vista_scale_maps_hu_to_unit_interval() -> None:
    vol = np.array([VISTA_HU_MIN, 0.0, VISTA_HU_MAX], dtype=np.float32)
    out = scale_intensity_vista(vol)
    assert out[0] == pytest.approx(0.0, abs=1e-5)
    assert out[2] == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < float(out[1]) < 1.0


def test_nnunet_normalize_clips_then_zscore() -> None:
    intensity = {"mean": 0.0, "std": 1.0, "p_low": -1.0, "p_high": 1.0}
    vol = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
    out = normalize_nnunet_ct(vol, intensity)
    assert out[0] == pytest.approx(-1.0)
    assert out[2] == pytest.approx(1.0)


def test_resample_changes_shape() -> None:
    rng = np.random.default_rng(0)
    image = rng.normal(size=(20, 40, 40)).astype(np.float32)
    label = np.zeros_like(image)
    label[8:12, 18:22, 18:22] = 1.0
    img_r, lab_r, sp = resample_zyx(
        image, (2.5, 1.0, 1.0), (1.25, 1.0, 1.0), label=label
    )
    assert sp == (1.25, 1.0, 1.0)
    assert img_r.shape[0] == pytest.approx(40, abs=1)
    assert lab_r is not None and lab_r.sum() > 0


def test_preprocess_vista_end_to_end() -> None:
    rng = np.random.default_rng(1)
    # HU-like volume with a bright body blob.
    image = np.full((16, 32, 32), -1000.0, dtype=np.float32)
    image[4:12, 8:24, 8:24] = rng.normal(-200.0, 100.0, size=(8, 16, 16))
    label = np.zeros_like(image)
    label[6:10, 12:20, 12:20] = 1.0
    spec = spec_from_finetune_meta(model_id="monai_vista3d")
    pp = preprocess_ct_volume(image, (2.5, 0.8, 0.8), spec, label=label)
    assert pp.scheme == "vista3d"
    assert pp.spacing_zyx == VISTA_RESAMPLE_SPACING_ZYX
    assert float(pp.image.min()) >= -1e-5
    assert float(pp.image.max()) <= 1.0 + 1e-5
    assert pp.label is not None and pp.label.sum() > 0
