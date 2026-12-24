"""Unit tests for segmentation fine-tune discovery + CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agentic_radiogen.imaging.tumor_models.finetune import (
    FineTuneConfig,
    discover_cases,
    get_trainer,
    normalize_model_name,
    resolve_spec,
    run_finetune,
    trainer_backend,
)
from agentic_radiogen.imaging.tumor_models.finetune.datasets import list_datasets
from agentic_radiogen.imaging.tumor_models.finetune.metrics import binary_seg_metrics
from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
    normalize_mode,
    split_for_mode,
)
from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair


def _write_nifti(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel required")
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), str(path))


def test_normalize_model_aliases() -> None:
    assert normalize_model_name("nnunet") == "nnunet_msd_lung"
    assert normalize_model_name("task998") == "nnunet_task998_lungct"
    assert normalize_model_name("vista3d") == "monai_vista3d"
    assert normalize_model_name("vista-3d") == "monai_vista3d"
    assert normalize_model_name("vista_3d") == "monai_vista3d"
    assert normalize_model_name("monai_vista3d") == "monai_vista3d"
    assert normalize_model_name("voxtell") == "voxtell"
    assert normalize_model_name("vox-tell") == "voxtell"
    assert normalize_model_name("biomedparse") == "biomedparse_v2"
    assert normalize_model_name("biomedparse-v2") == "biomedparse_v2"
    assert normalize_model_name("biomedparse_v2") == "biomedparse_v2"


def test_ensure_pretrained_nnunet_downloads_task006_when_missing(
    tmp_path, monkeypatch
) -> None:
    """Catalog resolve must fetch Zenodo Task006 when local weights are absent."""
    from agentic_radiogen.imaging.tumor_models.finetune import resolve as resolve_mod

    trainer = tmp_path / "trainer"
    fold = trainer / "fold_0"
    fold.mkdir(parents=True)
    ckpt = fold / "model_final_checkpoint.model"
    ckpt.write_bytes(b"fake-nnunet-ckpt")
    (trainer / "plans.pkl").write_bytes(b"fake")

    calls: dict[str, object] = {}

    def fake_ensure(*, verbose=True, allow_download=True, force=False):
        calls["allow_download"] = allow_download
        calls["force"] = force
        assert allow_download is True
        return trainer

    monkeypatch.setattr(
        "agentic_radiogen.imaging.tumor_models.nnunet_lung.ensure_nnunet_msd_lung",
        fake_ensure,
    )
    # Avoid pristine torch.load checks on our tiny fake file.
    monkeypatch.setattr(
        resolve_mod,
        "ensure_pristine_catalog_checkpoint",
        lambda path, verbose=True: Path(path),
    )

    out = resolve_mod.resolve_catalog_pretrained(
        FineTuneConfig(
            model="nnunet",
            dataset="ntcia",
            data_path=tmp_path,
            out_ckpt=tmp_path / "out.pt",
            allow_download=True,
        ),
        verbose=False,
    )
    assert out == ckpt
    assert calls.get("allow_download") is True


def test_resolve_train_init_falls_back_when_in_ckpt_missing(tmp_path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.resolve import (
        resolve_train_init_checkpoint,
    )

    catalog = tmp_path / "catalog.model"
    catalog.write_bytes(b"x")
    cfg = FineTuneConfig(
        model="nnunet",
        dataset="ntcia",
        data_path=tmp_path,
        out_ckpt=tmp_path / "out.pt",
        in_ckpt=tmp_path / "missing_ft.pt",
    )
    assert resolve_train_init_checkpoint(cfg, catalog=catalog) == catalog


def test_trainer_backend_for_nnunet() -> None:
    spec = resolve_spec("nnunet")
    assert trainer_backend(spec) == "nnunet"
    assert get_trainer("nnunet").name == "nnunet"


def test_trainer_backend_for_vista3d() -> None:
    spec = resolve_spec("vista-3d")
    assert spec.model_id == "monai_vista3d"
    assert trainer_backend(spec) == "monai"
    assert get_trainer("vista3d").name == "monai"


def test_trainer_backend_for_swin() -> None:
    spec = resolve_spec("monai_swin_unetr_ssl")
    assert trainer_backend(spec) == "monai"


def test_vista3d_listed_for_finetune() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.resolve import list_finetune_models

    names = list_finetune_models()
    assert "vista3d" in names
    assert "vista-3d" in names
    assert "monai_vista3d" in names


def test_trainer_backend_for_voxtell_and_biomedparse() -> None:
    for name, model_id in (
        ("voxtell", "voxtell"),
        ("vox-tell", "voxtell"),
        ("biomedparse", "biomedparse_v2"),
        ("biomedparse-v2", "biomedparse_v2"),
    ):
        spec = resolve_spec(name)
        assert spec.model_id == model_id
        assert trainer_backend(spec) == "monai"
        assert get_trainer(name).name == "monai"


def test_voxtell_and_biomedparse_listed_for_finetune() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.resolve import list_finetune_models

    names = list_finetune_models()
    assert "voxtell" in names
    assert "biomedparse" in names
    assert "biomedparse_v2" in names
    assert "biomedparse-v2" in names


def test_discover_flat_pairs(tmp_path: Path) -> None:
    img = np.zeros((8, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8, 8), dtype=np.float32)
    lab[2:5, 2:5, 2:5] = 1
    _write_nifti(tmp_path / "images" / "caseA.nii.gz", img)
    _write_nifti(tmp_path / "labels" / "caseA.nii.gz", lab)
    _write_nifti(tmp_path / "images" / "caseB.nii.gz", img)
    _write_nifti(tmp_path / "labels" / "caseB.nii.gz", lab)

    cases = discover_cases("ntcia", tmp_path)
    assert [c.case_id for c in cases] == ["caseA", "caseB"]


def test_discover_nnunet_raw(tmp_path: Path) -> None:
    img = np.zeros((8, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8, 8), dtype=np.float32)
    _write_nifti(tmp_path / "imagesTr" / "p1_0000.nii.gz", img)
    _write_nifti(tmp_path / "labelsTr" / "p1.nii.gz", lab)
    cases = discover_cases("nnunet", tmp_path)
    assert len(cases) == 1
    assert cases[0].case_id == "p1"


def test_discover_case_folders(tmp_path: Path) -> None:
    img = np.zeros((8, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8, 8), dtype=np.float32)
    _write_nifti(tmp_path / "R01-001" / "image.nii.gz", img)
    _write_nifti(tmp_path / "R01-001" / "label.nii.gz", lab)
    cases = discover_cases("generic", tmp_path)
    assert len(cases) == 1
    assert cases[0].case_id == "R01-001"


def test_normalize_mode_aliases() -> None:
    assert normalize_mode("tune-only") == "tune-only"
    assert normalize_mode("evl") == "evl"
    assert normalize_mode("eval") == "evl"


def test_lidc_series_key_overlap() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import (
        _normalize_series_token,
        _series_keys,
    )

    dicom = Path("LIDC-IDRI-0001/2000-01-01-30178/3000566-03192")
    manifest = Path(
        "LIDC-IDRI-0001/01-01-2000-NA-NA-30178/3000566.000000-NA-03192"
    )
    assert set(_series_keys(dicom)) & set(_series_keys(manifest))
    # Descriptive TCIA names that previously failed to match:
    a = Path("x/4-1.25 STANDARD-54861")
    b = Path("x/4.000000-1.25 STANDARD-54861")
    assert set(_series_keys(a)) & set(_series_keys(b))
    assert _normalize_series_token(a.name) == _normalize_series_token(b.name)


def test_dual_eval_comparison_log(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune import torch_loop

    lines: list[str] = []
    monkeypatch.setattr(
        torch_loop,
        "log",
        lambda msg, enabled=True: lines.append(str(msg)),
    )
    baseline = {
        "fg_centered": {
            "dice": 0.2, "iou": 0.1, "precision": 0.5, "recall": 0.3,
            "specificity": 0.99, "rvd": 1.0, "hd95": 5.0, "hd": 6.0, "assd": 2.0, "loss": 0.5,
        },
        "full_volume": {
            "dice": 0.7, "iou": 0.6, "precision": 0.9, "recall": 0.6,
            "specificity": 0.99, "rvd": 0.2, "hd95": 2.0, "hd": 3.0, "assd": 1.0, "loss": 0.4,
        },
    }
    final = {
        "fg_centered": {
            "dice": 0.3, "iou": 0.2, "precision": 0.4, "recall": 0.4,
            "specificity": 0.98, "rvd": 0.8, "hd95": 4.0, "hd": 5.0, "assd": 1.5, "loss": 0.45,
        },
        "full_volume": {
            "dice": 0.65, "iou": 0.55, "precision": 0.85, "recall": 0.55,
            "specificity": 0.99, "rvd": 0.3, "hd95": 3.0, "hd": 4.0, "assd": 1.2, "loss": 0.42,
        },
    }
    torch_loop._log_dual_eval_comparison(baseline, final)
    joined = "\n".join(lines)
    assert "Final comparison" in joined
    assert "fg_centered" in joined and "full_volume" in joined
    assert "sliding-window" in joined
    assert "+0.1000" in joined  # fg dice 0.2 → 0.3
    for metric in ("iou", "precision", "recall", "specificity", "rvd", "hd95", "hd", "assd", "loss"):
        assert metric in joined


def test_sliding_window_covers_full_volume() -> None:
    import torch
    from torch import nn

    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    class ConstNet(nn.Module):
        def forward(self, x):  # type: ignore[no-untyped-def]
            # 2-class logits: channel 1 high in the whole patch.
            b, _, z, y, xx = x.shape
            out = torch.zeros(b, 2, z, y, xx, device=x.device, dtype=x.dtype)
            out[:, 1] = 2.0
            out[:, 0] = -2.0
            return out

    model = ConstNet()
    vol = torch.zeros(1, 1, 20, 30, 28)
    logits = sliding_window_inference(
        model, vol, patch_size=(8, 12, 10), overlap=0.5
    )
    assert logits.shape == (1, 2, 20, 30, 28)
    pred = torch.argmax(logits, dim=1)
    assert int(pred.sum()) == 20 * 30 * 28


def test_pristine_catalog_copy_and_out_ckpt_guard(tmp_path: Path) -> None:
    import torch

    from agentic_radiogen.imaging.tumor_models.finetune.resolve import (
        assert_out_ckpt_safe,
        ensure_pristine_catalog_checkpoint,
        _is_agentic_finetune_checkpoint,
    )

    fold = tmp_path / "fold_0"
    fold.mkdir()
    (tmp_path / "plans.pkl").write_bytes(b"plans")
    raw = fold / "model_final_checkpoint.model"
    # Minimal nnU-Net-like blob (not our FT format).
    torch.save({"state_dict": {"w": torch.zeros(1)}, "epoch": 0}, raw)
    pristine = ensure_pristine_catalog_checkpoint(raw, verbose=False)
    assert pristine.is_file()
    assert pristine.name.endswith(".pristine")
    assert raw.is_file()
    # Second call reuses the same pristine file.
    assert ensure_pristine_catalog_checkpoint(raw, verbose=False) == pristine

    with pytest.raises(ValueError, match="catalog"):
        assert_out_ckpt_safe(pristine, pristine)
    with pytest.raises(ValueError, match="catalog model directory"):
        assert_out_ckpt_safe(fold / "oops.model", pristine)
    # Fine-tune outs elsewhere are fine.
    assert_out_ckpt_safe(tmp_path / "outputs" / "ft.model", pristine)

    ft = tmp_path / "outputs" / "ft.model"
    ft.parent.mkdir(parents=True)
    torch.save(
        {
            "state_dict": {"w": torch.zeros(1)},
            "backend": "nnunet",
            "dataset": "ntcia",
            "pretrained": str(pristine),
        },
        ft,
    )
    assert _is_agentic_finetune_checkpoint(ft) is True
    assert _is_agentic_finetune_checkpoint(raw) is False


def test_looks_like_nsclc_root(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiogenomics import (
        looks_like_nsclc_root,
    )

    root = tmp_path / "NSCLC Radiogenomics"
    (root / "R01-001").mkdir(parents=True)
    (root / "R01-002").mkdir()
    assert looks_like_nsclc_root(root) is True
    assert looks_like_nsclc_root(tmp_path) is True  # nested detection
    assert looks_like_nsclc_root(tmp_path / "missing") is False


def test_nsclc_select_ct_and_seg_by_referenced_uid(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune import nsclc_radiogenomics as ns

    patient = tmp_path / "R01-042"
    ct_uid = "1.2.840.10008.1.2.1.99.CTSERIES"
    study = patient / "study1"
    ct_dir = study / ct_uid
    seg_dir = study / "3.000000-SEG-12345"
    ct_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)
    (ct_dir / "1-001.dcm").write_bytes(b"x")
    (seg_dir / "1-1.dcm").write_bytes(b"y")

    def _fake_peek(series_dir, max_files=3):  # type: ignore[no-untyped-def]
        if series_dir == ct_dir:
            return "CT", ct_uid, ct_dir / "1-001.dcm"
        if series_dir == seg_dir:
            return "SEG", "1.2.3.SEG", seg_dir / "1-1.dcm"
        return "", "", None

    monkey = pytest.MonkeyPatch()
    monkey.setattr(ns, "_peek_series", _fake_peek)
    monkey.setattr(ns, "_referenced_ct_series_uid", lambda _p: ct_uid)
    try:
        entries = [{"series_uid": "1.2.3.SEG", "series_dir": seg_dir, "source": "test"}]
        ct, seg = ns._select_ct_and_seg(patient, seg_entries=entries)
        assert ct == ct_dir
        assert seg == seg_dir / "1-1.dcm"
    finally:
        monkey.undo()


def test_nsclc_seg_index_from_metadata_csv(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiogenomics import (
        build_seg_index,
    )

    root = tmp_path / "NSCLC Radiogenomics"
    patient = root / "R01-001"
    seg_uid = "1.2.840.10008.1.2.1.99.SEGUID"
    ct_uid = "1.2.840.10008.1.2.1.99.CTUID"
    study = patient / "study"
    (study / seg_uid).mkdir(parents=True)
    (study / ct_uid).mkdir(parents=True)
    ((study / seg_uid) / "1-1.dcm").write_bytes(b"s")
    ((study / ct_uid) / "1-001.dcm").write_bytes(b"c")
    # Patient without SEG
    (root / "AMC-001" / "study" / "ct").mkdir(parents=True)

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "Subject ID,Series UID,Modality\n"
        f"R01-001,{seg_uid},SEG\n"
        f"R01-001,{ct_uid},CT\n"
        "AMC-001,1.2.3.4,CT\n",
        encoding="utf-8",
    )
    index = build_seg_index(root, verbose=False)
    assert "R01-001" in index
    assert index["R01-001"][0]["series_dir"] == study / seg_uid
    assert "AMC-001" not in index


def test_nsclc_in_list_datasets() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.datasets import list_datasets

    ds = list_datasets()
    assert "nsclc" in ds
    assert "nsclc-radiogenomics" in ds
    assert "nsclc-r" in ds
    assert "nsclc-radiomics" in ds
    assert "lung-pet-ct-dx" in ds
    assert "all" in ds


def test_dataset_all_combines_and_skips_lidc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune import datasets as ds
    from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair

    root = tmp_path / "LungCancer"
    (root / "LIDC-IDRI" / "LIDC-IDRI-0001").mkdir(parents=True)
    (root / "nsclc" / "R01-001").mkdir(parents=True)
    (root / "NSCLC-Radiomics" / "LUNG1-001").mkdir(parents=True)
    (root / "Lung-PET-CT-Dx" / "Lung_Dx-A0012").mkdir(parents=True)

    def _pair(cid: str) -> CasePair:
        img = tmp_path / f"{cid}_image.nii.gz"
        lab = tmp_path / f"{cid}_label.nii.gz"
        img.write_bytes(b"x")
        lab.write_bytes(b"y")
        return CasePair(case_id=cid, image=img, label=lab)

    monkeypatch.setattr(ds, "looks_like_lidc_root", lambda p: "LIDC" in p.name)
    monkeypatch.setattr(ds, "looks_like_nsclc_root", lambda p: "nsclc" in p.name.lower() and "radiomics" not in p.name.lower())
    monkeypatch.setattr(ds, "looks_like_nsclc_radiomics_root", lambda p: "Radiomics" in p.name or "radiomics" in p.name.lower())
    monkeypatch.setattr(ds, "looks_like_lung_pet_ct_dx_root", lambda p: "PET" in p.name or "pet" in p.name.lower())
    monkeypatch.setattr(
        ds,
        "discover_lidc_cases",
        lambda *_a, **_k: [_pair("LIDC-IDRI-0001")],
    )
    monkeypatch.setattr(
        ds,
        "discover_nsclc_cases",
        lambda *_a, **_k: [_pair("R01-001")],
    )
    monkeypatch.setattr(
        ds,
        "discover_nsclc_radiomics_cases",
        lambda *_a, **_k: [_pair("LUNG1-001")],
    )
    monkeypatch.setattr(
        ds,
        "discover_lung_pet_ct_dx_cases",
        lambda *_a, **_k: [_pair("Lung_Dx-A0012")],
    )

    cases = ds.discover_cases("all", root, verbose=False)
    ids = {c.case_id for c in cases}
    assert ids == {"R01-001", "LUNG1-001", "Lung_Dx-A0012"}
    assert "LIDC-IDRI-0001" not in ids


def test_looks_like_nsclc_radiomics_root(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiomics import (
        looks_like_nsclc_radiomics_root,
    )

    root = tmp_path / "NSCLC-Radiomics"
    (root / "LUNG1-001").mkdir(parents=True)
    (root / "LUNG1-002").mkdir()
    assert looks_like_nsclc_radiomics_root(root) is True
    assert looks_like_nsclc_radiomics_root(tmp_path) is True
    assert looks_like_nsclc_radiomics_root(tmp_path / "missing") is False


def test_tumor_segment_numbers_filters_organs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from agentic_radiogen.imaging.tumor_models.finetune import nsclc_radiogenomics as ns

    class _Seg:
        SegmentNumber = 2
        SegmentLabel = "Neoplasm, Primary"
        SegmentDescription = "GTV-1"

    class _Lung:
        SegmentNumber = 4
        SegmentLabel = "Lung"
        SegmentDescription = "Lung-Left"

    class _DS:
        SegmentSequence = [_Lung(), _Seg()]

    fake = types.ModuleType("pydicom")
    fake.dcmread = lambda *_a, **_k: _DS()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pydicom", fake)
    keep = ns._tumor_segment_numbers(tmp_path / "fake.dcm")
    assert keep == {2}


def test_looks_like_lung_pet_ct_dx_root(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lung_pet_ct_dx import (
        looks_like_lung_pet_ct_dx_root,
    )

    root = tmp_path / "Lung-PET-CT-Dx"
    (root / "Lung_Dx-A0012").mkdir(parents=True)
    (root / "Lung_Dx-B0001").mkdir()
    assert looks_like_lung_pet_ct_dx_root(root) is True
    assert looks_like_lung_pet_ct_dx_root(tmp_path) is True


def test_parse_voc_boxes(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lung_pet_ct_dx import (
        _parse_voc_boxes,
    )

    xml = tmp_path / "1.2.3.4.xml"
    xml.write_text(
        """<?xml version="1.0"?>
        <annotation>
          <object>
            <name>A</name>
            <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>40</xmax><ymax>60</ymax></bndbox>
          </object>
        </annotation>
        """,
        encoding="utf-8",
    )
    assert _parse_voc_boxes(xml) == [(10, 20, 40, 60)]


def test_lidc_requires_pydicom_upfront(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune import lidc_idri

    (tmp_path / "LIDC-IDRI-0001").mkdir()
    (tmp_path / "LIDC-IDRI-0002").mkdir()
    real_import = __import__

    def _fake_import(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "pydicom" or name.startswith("pydicom."):
            raise ImportError("No module named 'pydicom'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _fake_import)
    with pytest.raises(ModuleNotFoundError, match="pydicom"):
        lidc_idri.discover_lidc_cases(tmp_path, cache_dir=tmp_path / "_finetune_cache", verbose=False)


def test_find_plans_pkl_next_to_fold_ckpt(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.nnunet_weights import (
        find_plans_pkl,
    )

    trainer = tmp_path / "nnUNetTrainerV2__nnUNetPlansv2.1"
    fold = trainer / "fold_0"
    fold.mkdir(parents=True)
    plans = trainer / "plans.pkl"
    plans.write_bytes(b"x")
    ckpt = fold / "model_final_checkpoint.model"
    ckpt.write_bytes(b"y")
    assert find_plans_pkl(ckpt) == plans


def test_torch_dice_ce_loss_runs() -> None:
    import torch

    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        _TorchDiceCELoss,
    )

    loss_fn = _TorchDiceCELoss()
    logits = torch.randn(2, 2, 4, 4, 4)
    target = torch.zeros(2, 1, 4, 4, 4)
    target[:, :, 1:3, 1:3, 1:3] = 1
    val = loss_fn(logits, target)
    assert torch.isfinite(val)
    assert val.ndim == 0


def test_soft_load_reports_low_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from torch import nn

    from agentic_radiogen.imaging.tumor_models.finetune import torch_loop

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(2, 2)

    model = Tiny()
    ckpt = tmp_path / "x.pt"
    # Completely different parameter names → 0% overlap.
    torch.save({"state_dict": {"conv.weight": torch.zeros(1, 1)}}, ckpt)
    logs: list[str] = []
    monkeypatch.setattr(
        torch_loop,
        "log",
        lambda msg, enabled=True: logs.append(str(msg)),
    )
    torch_loop.soft_load(model, ckpt, map_location="cpu")
    assert any("shape_matched=0" in m or "0.0%" in m for m in logs)
    assert any("WARNING" in m and "overlap" in m.lower() for m in logs)


def test_lidc_xml_sop_extract(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _xml_sop_uids

    xml = tmp_path / "ann.xml"
    xml.write_text(
        """<?xml version="1.0"?>
        <LidcReadMessage xmlns="http://www.nih.gov">
          <readingSession><unblindedReadNodule>
            <roi><inclusion>TRUE</inclusion>
              <imageSOP_UID>1.2.3.4</imageSOP_UID>
              <edgeMap><xCoord>1</xCoord><yCoord>2</yCoord></edgeMap>
            </roi>
          </unblindedReadNodule></readingSession>
        </LidcReadMessage>
        """,
        encoding="utf-8",
    )
    assert _xml_sop_uids(xml) == {"1.2.3.4"}


def test_looks_like_lidc_root(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import (
        looks_like_lidc_root,
    )

    (tmp_path / "LIDC-IDRI-0001").mkdir()
    (tmp_path / "LIDC-IDRI-0002").mkdir()
    assert looks_like_lidc_root(tmp_path) is True
    assert looks_like_lidc_root(tmp_path / "missing") is False


def test_finetune_cache_is_not_lidc_root(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import (
        looks_like_lidc_root,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.datasets import _search_roots

    cache = tmp_path / "_finetune_cache"
    for pid in ("LIDC-IDRI-0001", "LIDC-IDRI-0002"):
        d = cache / pid
        d.mkdir(parents=True)
        (d / "image.nii.gz").write_bytes(b"x")
        (d / "label.nii.gz").write_bytes(b"y")
    assert looks_like_lidc_root(cache) is False
    roots = _search_roots("ntcia", tmp_path)
    assert all(p.name != "_finetune_cache" for p in roots)


def test_skip_log_roundtrip_and_force_clears_cache(tmp_path: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import (
        _clear_patient_cache,
        _load_skip_log,
        _save_skip_log,
    )

    cache = tmp_path / "_finetune_cache"
    cache.mkdir()
    _save_skip_log(cache, {"LIDC-IDRI-0069": "no XML annotation in manifest"})
    loaded = _load_skip_log(cache)
    assert "LIDC-IDRI-0069" in loaded

    out = cache / "LIDC-IDRI-0069"
    out.mkdir()
    (out / "image.nii.gz").write_bytes(b"x")
    (out / "label.nii.gz").write_bytes(b"y")
    _clear_patient_cache(out)
    assert not (out / "image.nii.gz").is_file()
    assert not (out / "label.nii.gz").is_file()


def test_split_tune_only_uses_all() -> None:
    cases = [
        CasePair("a", Path("a.nii.gz"), Path("a_l.nii.gz")),
        CasePair("b", Path("b.nii.gz"), Path("b_l.nii.gz")),
        CasePair("c", Path("c.nii.gz"), Path("c_l.nii.gz")),
        CasePair("d", Path("d.nii.gz"), Path("d_l.nii.gz")),
        CasePair("e", Path("e.nii.gz"), Path("e_l.nii.gz")),
    ]
    train, evl = split_for_mode(cases, mode="tune-only", val_frac=0.2, seed=0)
    assert len(train) == 5 and evl == []


def test_split_evl_holds_out_20pct() -> None:
    cases = [
        CasePair(str(i), Path(f"{i}.nii.gz"), Path(f"{i}_l.nii.gz")) for i in range(10)
    ]
    train, evl = split_for_mode(cases, mode="evl", val_frac=0.2, seed=0)
    assert len(evl) == 2
    assert len(train) == 8
    assert {c.case_id for c in train}.isdisjoint({c.case_id for c in evl})


def test_split_log_persists_and_reuses(tmp_path) -> None:
    cases = [
        CasePair(str(i), Path(f"{i}.nii.gz"), Path(f"{i}_l.nii.gz")) for i in range(10)
    ]
    split_log = tmp_path / "split.json"
    train1, evl1 = split_for_mode(
        cases, mode="evl", val_frac=0.2, seed=0, split_log=split_log, dataset="toy"
    )
    assert split_log.is_file()
    # Different seed must NOT reshuffle when the log exists.
    train2, evl2 = split_for_mode(
        cases, mode="evl", val_frac=0.2, seed=999, split_log=split_log, dataset="toy"
    )
    assert [c.case_id for c in train1] == [c.case_id for c in train2]
    assert [c.case_id for c in evl1] == [c.case_id for c in evl2]


def test_binary_seg_metrics_includes_f1() -> None:
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:6, 2:6, 2:6] = True
    m = binary_seg_metrics(mask, mask, spacing_zyx=(1.0, 1.0, 1.0), compute_surface=False)
    assert m["f1"] == pytest.approx(1.0, abs=1e-5)
    assert m["f1"] == pytest.approx(m["dice"], abs=1e-5)


def test_binary_seg_metrics_zero_overlap_f1_matches_dice() -> None:
    """Regression: eps-harmonic F1 used to score ~1 when TP=0 but FP,FN>0."""
    gt = np.zeros((8, 8, 8), dtype=bool)
    pred = np.zeros((8, 8, 8), dtype=bool)
    gt[1:3, 1:3, 1:3] = True
    pred[5:7, 5:7, 5:7] = True  # disjoint blob
    m = binary_seg_metrics(pred, gt, spacing_zyx=(1.0, 1.0, 1.0), compute_surface=False)
    assert m["dice"] < 0.01
    assert m["f1"] == pytest.approx(m["dice"], abs=1e-12)
    assert m["precision"] == pytest.approx(0.0, abs=1e-12)
    assert m["recall"] == pytest.approx(0.0, abs=1e-12)


def test_binary_seg_metrics_empty_pred_f1_matches_dice() -> None:
    gt = np.zeros((8, 8, 8), dtype=bool)
    gt[2:5, 2:5, 2:5] = True
    pred = np.zeros_like(gt)
    m = binary_seg_metrics(pred, gt, spacing_zyx=(1.0, 1.0, 1.0), compute_surface=False)
    assert m["dice"] < 0.01
    assert m["f1"] == pytest.approx(m["dice"], abs=1e-12)
    assert m["precision"] == pytest.approx(0.0, abs=1e-12)


def test_binary_seg_metrics_perfect() -> None:
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:6, 2:6, 2:6] = True
    m = binary_seg_metrics(mask, mask, spacing_zyx=(1.0, 1.0, 1.0))
    assert m["dice"] == pytest.approx(1.0, abs=1e-5)
    assert m["iou"] == pytest.approx(1.0, abs=1e-5)
    assert m["rvd"] == pytest.approx(0.0, abs=1e-5)
    assert m["hd"] == pytest.approx(0.0, abs=1e-5)
    assert m["hd95"] == pytest.approx(0.0, abs=1e-5)
    assert m["assd"] == pytest.approx(0.0, abs=1e-5)


def test_binary_seg_metrics_empty_pred_is_nan_not_sentinel() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.metrics import average_metrics

    gt = np.zeros((8, 8, 8), dtype=bool)
    gt[2:5, 2:5, 2:5] = True
    pred = np.zeros_like(gt)
    m = binary_seg_metrics(pred, gt, spacing_zyx=(1.0, 1.0, 1.0))
    assert m["dice"] < 0.1
    assert np.isnan(m["hd"]) and np.isnan(m["hd95"]) and np.isnan(m["assd"])
    assert np.isfinite(m["rvd"])  # GT nonempty → RVD defined (pred empty → ~1)
    avg = average_metrics([m, {"dice": 0.5, "hd": 2.0, "hd95": 1.5, "assd": 1.0, "rvd": 0.1}])
    assert avg["hd"] == pytest.approx(2.0)
    assert avg["dice"] == pytest.approx((m["dice"] + 0.5) / 2.0)


def test_binary_seg_metrics_empty_empty_is_nan() -> None:
    empty = np.zeros((8, 8, 8), dtype=bool)
    m = binary_seg_metrics(empty, empty, spacing_zyx=(1.0, 1.0, 1.0))
    assert np.isnan(m["dice"]) and np.isnan(m["iou"])


def test_fg_crop_keeps_nodule_in_patch() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import _crop_or_pad

    image = np.zeros((40, 80, 80), dtype=np.float32)
    label = np.zeros_like(image)
    label[5, 10, 10] = 1.0  # nodule far from volume center
    img_c, lab_c = _crop_or_pad(
        image, label, (16, 32, 32), training=False, fg_oversample=1.0
    )
    assert lab_c.sum() >= 1.0
    # Training FG oversample should usually keep the voxel too.
    hits = 0
    for _ in range(20):
        _, lab_t = _crop_or_pad(
            image, label, (16, 32, 32), training=True, fg_oversample=1.0
        )
        hits += int(lab_t.sum() >= 1.0)
    assert hits == 20


def test_apply_train_augmentations_preserves_shapes_and_label_binary() -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        apply_train_augmentations,
    )

    rng = np.random.default_rng(0)
    image = rng.normal(size=(16, 24, 24)).astype(np.float32)
    label = np.zeros((16, 24, 24), dtype=np.float32)
    label[4:8, 8:12, 8:12] = 1.0
    img2, lab2 = apply_train_augmentations(image, label)
    assert img2.shape == image.shape
    assert lab2.shape == label.shape
    assert set(np.unique(lab2).tolist()).issubset({0.0, 1.0})
    assert lab2.sum() == pytest.approx(label.sum(), abs=1e-3)


def test_apply_train_augmentations_keeps_noncubic_shape() -> None:
    """nnU-Net patches like 80×192×160 must stay stackable after rot90."""
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        apply_train_augmentations,
    )

    shape = (80, 192, 160)
    rng = np.random.default_rng(1)
    image = rng.normal(size=shape).astype(np.float32)
    label = (rng.random(size=shape) > 0.98).astype(np.float32)
    for _ in range(20):
        img2, lab2 = apply_train_augmentations(image, label)
        assert img2.shape == shape
        assert lab2.shape == shape


def test_set_encoder_trainable_freezes_named_encoder() -> None:
    import torch
    from torch import nn

    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        set_encoder_trainable,
    )

    class _FakeNnUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_blocks_context = nn.ModuleList(
                [nn.Conv3d(1, 2, 1), nn.Conv3d(2, 4, 1)]
            )
            self.td = nn.ModuleList([nn.MaxPool3d(2)])
            self.conv_blocks_localization = nn.ModuleList([nn.Conv3d(4, 2, 1)])
            self.seg_outputs = nn.ModuleList([nn.Conv3d(2, 2, 1)])

    model = _FakeNnUNet()
    n = set_encoder_trainable(model, trainable=False)
    assert n > 0
    assert all(not p.requires_grad for p in model.conv_blocks_context.parameters())
    assert all(not p.requires_grad for p in model.td.parameters())
    assert all(p.requires_grad for p in model.conv_blocks_localization.parameters())
    assert all(p.requires_grad for p in model.seg_outputs.parameters())
    set_encoder_trainable(model, trainable=True)
    assert all(p.requires_grad for p in model.parameters())


def test_cli_freeze_and_augm_defaults() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_segmentation.py"
    spec = importlib.util.spec_from_file_location("finetune_segmentation_cli_freeze", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.build_parser()
    args = p.parse_args(
        ["--model", "nnunet", "--data-path", ".", "--out-ckpt", "out.pt"]
    )
    assert args.freeze == 10
    assert args.augm is False
    assert args.no_tune is False
    assert args.no_prompt is False
    assert args.split_log is None
    args2 = p.parse_args(
        [
            "--model",
            "nnunet",
            "--data-path",
            ".",
            "--out-ckpt",
            "out.pt",
            "--freeze",
            "0",
            "--augm",
            "--no-tune",
            "--no-prompt",
            "--split-log",
            "outputs/split.json",
        ]
    )
    assert args2.freeze == 0
    assert args2.augm is True
    assert args2.no_tune is True
    assert args2.no_prompt is True
    assert args2.split_log == Path("outputs/split.json")


def test_binary_seg_metrics_shift_has_surface_error() -> None:
    gt = np.zeros((16, 16, 16), dtype=bool)
    gt[4:10, 4:10, 4:10] = True
    pred = np.zeros_like(gt)
    pred[5:11, 4:10, 4:10] = True  # shifted by 1 voxel in z
    m = binary_seg_metrics(pred, gt, spacing_zyx=(1.0, 1.0, 1.0))
    assert 0.0 < m["dice"] < 1.0
    assert m["hd"] >= 1.0
    assert m["assd"] > 0.0
    assert m["rvd"] >= 0.0


def test_dry_run_writes_out_ckpt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img = np.zeros((8, 8, 8), dtype=np.float32)
    lab = np.zeros((8, 8, 8), dtype=np.float32)
    lab[1:4, 1:4, 1:4] = 1
    root = tmp_path / "ntcia"
    _write_nifti(root / "images" / "a.nii.gz", img)
    _write_nifti(root / "labels" / "a.nii.gz", lab)
    _write_nifti(root / "images" / "b.nii.gz", img)
    _write_nifti(root / "labels" / "b.nii.gz", lab)

    fake_ckpt = tmp_path / "pretrained.model"
    fake_ckpt.write_bytes(b"fake")

    from agentic_radiogen.imaging.tumor_models.finetune import nnunet_trainer

    monkeypatch.setattr(
        nnunet_trainer,
        "resolve_in_checkpoint",
        lambda cfg, verbose=True: fake_ckpt,
    )

    out = tmp_path / "out" / "dry.json"
    result = run_finetune(
        FineTuneConfig(
            model="nnunet",
            dataset="ntcia",
            data_path=root,
            out_ckpt=out,
            work_dir=tmp_path / "work",
            mode="evl",
            epochs=3,
            dry_run=True,
            allow_download=False,
        )
    )
    assert result.out_ckpt == out
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["mode"] == "evl"
    assert payload["epochs"] == 3
    assert payload["n_train"] + payload["n_eval"] == 2


def test_cli_epoch_and_mode() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_segmentation.py"
    spec = importlib.util.spec_from_file_location("finetune_segmentation_cli2", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(
        [
            "--model",
            "nnunet",
            "--data-path",
            "x",
            "--out-ckpt",
            "y",
            "--mode",
            "evl",
            "--epoch",
            "7",
        ]
    )
    assert args.mode == "evl"
    assert args.epoch == 7


def test_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_segmentation.py"
    spec = importlib.util.spec_from_file_location("finetune_segmentation_cli", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main(["--list"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "nnunet" in payload["models"]
    assert "ntcia" in payload["datasets"]
    assert set(list_datasets()) == set(payload["datasets"])
