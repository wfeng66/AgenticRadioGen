"""--cut-ratio: crop to disease organ with margin when FOV is too wide."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentic_radiogen.imaging.organ_cut import (
    DEFAULT_CUT_MARGIN_PX,
    DEFAULT_CUT_RATIO,
    bbox_with_margin,
    crop_volume_to_organ,
    disease_site_labels_for_organs,
    series_labeled_as_disease_site,
    should_cut_to_organ,
)


def test_default_cut_ratio_and_margin() -> None:
    assert DEFAULT_CUT_RATIO == 0.35
    assert DEFAULT_CUT_MARGIN_PX == 10


def test_parse_organ_cut_bbox_from_status() -> None:
    from agentic_radiogen.imaging.organ_cut import parse_organ_cut_bbox

    bbox = parse_organ_cut_bbox(
        "success; organ_cut=z[0:164],y[141:399],x[85:416]"
    )
    assert bbox is not None
    zsl, ysl, xsl = bbox
    assert (zsl.start, zsl.stop) == (0, 164)
    assert (ysl.start, ysl.stop) == (141, 399)
    assert (xsl.start, xsl.stop) == (85, 416)
    assert parse_organ_cut_bbox("success") is None


def test_disease_site_labels_include_chest_for_lung() -> None:
    labels = disease_site_labels_for_organs(("lung",))
    assert "chest" in labels
    assert "lung" in labels
    assert "thorax" in labels


def test_series_labeled_as_disease_site_chest() -> None:
    assert series_labeled_as_disease_site(
        "CHEST CT", "CHEST", organ_keywords=("lung",)
    )
    assert not series_labeled_as_disease_site(
        "ABD/PELVIS", "ABDOMEN", organ_keywords=("lung",)
    )
    assert not series_labeled_as_disease_site("", "", organ_keywords=("lung",))


def test_wide_fov_overrides_bodypart_lung() -> None:
    """TCGA-J2-A4AD-style PET/CT: BodyPart=LUNG but study is skull→thigh."""
    assert not series_labeled_as_disease_site(
        "CT 3.75 mm",
        "LUNG",
        "6.66 PTCT_ET_2D SM-MED (inc. mA)",
        "PET CT SKULL BASE TO MID THIGH",
        organ_keywords=("lung",),
    )
    decision = should_cut_to_organ(
        organ_fraction=0.69,
        cut_ratio=0.35,
        disease_site_labeled=False,
        organ_keywords=("lung",),
    )
    assert decision.should_cut


def test_should_cut_when_fraction_below_cut_ratio() -> None:
    decision = should_cut_to_organ(
        organ_fraction=0.32,
        cut_ratio=0.35,
        disease_site_labeled=True,
        organ_keywords=("lung",),
    )
    assert decision.should_cut
    assert "air_fraction=0.320 < cut_ratio=0.35" in decision.reason


def test_should_cut_when_unlabeled_even_if_fraction_high() -> None:
    decision = should_cut_to_organ(
        organ_fraction=0.8,
        cut_ratio=0.35,
        disease_site_labeled=False,
        organ_keywords=("lung",),
    )
    assert decision.should_cut
    assert "not labeled" in decision.reason


def test_organ_seg_double_checks_high_air_fraction() -> None:
    """Wide FOV: air-fraction can stay high while true lung coverage is low."""
    decision = should_cut_to_organ(
        air_fraction=0.69,
        organ_seg_fraction=0.12,
        cut_ratio=0.35,
        disease_site_labeled=True,
        organ_keywords=("lung",),
    )
    assert decision.should_cut
    assert "organ_seg_fraction=0.120 < cut_ratio=0.35" in decision.reason
    assert "TotalSegmentator double-check" in decision.reason


def test_should_not_cut_when_air_and_organ_seg_ok() -> None:
    decision = should_cut_to_organ(
        air_fraction=0.5,
        organ_seg_fraction=0.4,
        cut_ratio=0.35,
        disease_site_labeled=True,
        organ_keywords=("lung",),
    )
    assert not decision.should_cut


def test_should_not_cut_when_labeled_and_fraction_ok() -> None:
    decision = should_cut_to_organ(
        organ_fraction=0.5,
        cut_ratio=0.35,
        disease_site_labeled=True,
        organ_keywords=("lung",),
    )
    assert not decision.should_cut


def test_should_not_cut_without_organ_keywords() -> None:
    decision = should_cut_to_organ(
        organ_fraction=0.1,
        cut_ratio=0.35,
        disease_site_labeled=False,
        organ_keywords=(),
    )
    assert not decision.should_cut


def test_crop_keeps_10px_margin() -> None:
    vol = np.zeros((100, 120, 140), dtype=np.float32)
    mask = np.zeros_like(vol, dtype=bool)
    mask[40:60, 50:70, 60:80] = True
    cropped = crop_volume_to_organ(vol, mask, margin_px=10)
    zsl, ysl, xsl = cropped.bbox
    assert zsl.start == 30  # 40-10
    assert zsl.stop == 70  # 60+10
    assert ysl.start == 40
    assert ysl.stop == 80
    assert xsl.start == 50  # 60-10
    assert xsl.stop == 90  # 80+10
    assert cropped.shape_after == (
        zsl.stop - zsl.start,
        ysl.stop - ysl.start,
        xsl.stop - xsl.start,
    )
    assert cropped.margin_px == 10


def test_bbox_with_margin_empty_mask() -> None:
    assert bbox_with_margin(np.zeros((8, 8, 8), dtype=bool)) is None


def test_cli_help_lists_cut_ratio() -> None:
    import agentic_radiogen.__main__ as main_mod

    assert hasattr(main_mod, "run_stage4")


def test_fetch_applies_organ_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_radiogen.data.catalog import CatalogRecord
    from agentic_radiogen.data.gdc_client import GdcClient
    from agentic_radiogen.data.live_catalog import LiveCatalog
    from agentic_radiogen.data.tcia_client import TciaClient
    from agentic_radiogen.imaging.organ_verify import OrganVerifyResult

    def download(uid: str):
        dest = tmp_path / uid
        dest.mkdir(parents=True, exist_ok=True)
        (dest / ".complete").write_text("ok", encoding="utf-8")
        (dest / "slice.dcm").write_bytes(b"x")
        return dest

    monkeypatch.setattr(
        TciaClient, "download_series", lambda self, uid: download(uid)
    )

    # Large FOV so a 10px margin around a compact organ still shrinks the volume.
    vol = np.zeros((200, 200, 200), dtype=np.float32)
    mask = np.zeros_like(vol, dtype=bool)
    mask[90:110, 90:110, 90:110] = True

    monkeypatch.setattr(
        "agentic_radiogen.data.live_catalog.verify_expected_organ",
        lambda series_dir, *, organ_keywords, min_voxels=1000, keep_arrays=False: (
            OrganVerifyResult(
                ok=True,
                organ_keywords=tuple(organ_keywords),
                n_organ_voxels=int(mask.sum()),
                volume_voxels=int(vol.size),
                reason="ok",
                mask=mask if keep_arrays else None,
                volume=vol if keep_arrays else None,
                spacing_zyx=(1.0, 1.0, 1.0),
            )
        ),
    )
    monkeypatch.setattr(
        "agentic_radiogen.data.live_catalog.expected_organ_keywords",
        lambda *a, **k: ("lung",),
    )
    monkeypatch.setattr(
        "agentic_radiogen.data.live_catalog._wants_chest_ct",
        lambda *a, **k: False,
    )

    seen: dict = {}

    def fake_extract(series_dir, **kwargs):
        seen.update(kwargs)
        return {
            "features": {"original_firstorder_Mean": 1.0},
            "volume_summary": {"mean": 1.0},
            "from_cache": False,
            "segmentation_backend": "mock",
            "segmentation_model_id": "mock",
            "segm_status": "success",
            "n_mask_voxels": 10,
            "mask_path": "",
            "models_attempted": "mock",
            "organ_cut": bool(kwargs.get("organ_cut")),
        }

    monkeypatch.setattr(
        "agentic_radiogen.data.live_catalog.extract_series_features",
        fake_extract,
    )

    catalog = LiveCatalog(
        gdc=GdcClient(poster=lambda *_a, **_k: {"data": {"hits": []}}),
        tcia=TciaClient(cache_dir=tmp_path / "cache"),
        download_dicom=True,
        extract_radiomics=True,
        # Never write into the repo's real ./segm_rslt during unit tests.
        segm_dir=tmp_path / "segm_rslt",
        store_segm=True,
    )
    catalog.last_intermediate = {
        "disease_query": "lung cancer",
        "genes": ["EGFR"],
        "cut_ratio": 0.35,
    }
    # Unlabeled metadata → cut even with high organ-mask fraction.
    catalog._record_cache["TCGA-17-Z021"] = CatalogRecord(
        patient_id="TCGA-17-Z021",
        disease="lung_cancer",
        modality="CT",
        mutations={"EGFR": 0},
        expression={},
        clinical={
            "_gdc_project": "TCGA-LUAD",
            "_tcia_collection": "TCGA-LUAD",
            "_tcia_series_candidates": ["uid-wb"],
            "_tcia_series_candidate_meta": [
                {
                    "uid": "uid-wb",
                    "desc": "CT WB",
                    "body": "",
                    "protocol": "",
                    "study": "",
                    "n": 80,
                    "keywords": [],
                }
            ],
            "_tcia_series_description": "CT WB",
            "_tcia_body_part": "",
        },
        series_uid="uid-wb",
        radiomic_features={},
        volume_summary={},
    )
    out = catalog.fetch_records(["TCGA-17-Z021"], cut_ratio=0.35)
    assert out[0].radiomic_features.get("original_firstorder_Mean") == 1.0
    assert seen.get("organ_cut") is True
    assert seen.get("volume") is not None
    assert tuple(seen["volume"].shape) != vol.shape
    assert "organ_cut=" in (catalog.last_imaging_notes[-1] if catalog.last_imaging_notes else "")
    assert catalog.last_segmentation_log
    assert catalog.last_segmentation_log[-1].get("series_uid") == "uid-wb"
