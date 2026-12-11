import sys

import numpy as np
import pytest

from scripts import visualize_segmentation
from scripts.visualize_segmentation import (
    _discover_pet_series,
    _mask_slice_indices,
    _mpr_aspects,
    _mpr_indices,
    _row_from_log,
)
from agentic_radiogen.data.tcia_client import TciaSeries


def test_series_uid_from_row_prefers_log_column_over_cut_path(tmp_path) -> None:
    from scripts.visualize_segmentation import (
        _format_series_uid_for_title,
        _series_uid_from_row,
    )

    uid = "1.3.6.1.4.1.14519.5.2.1.3023.4012.274012471442236444157059060063"
    cut = tmp_path / "segm_rslt" / "TCGA-60-2715_cut.nii.gz"
    cut.parent.mkdir(parents=True)
    cut.write_bytes(b"x")
    row = {
        "image_path": str(cut),
        "series_uid": uid,
        "status": "success; organ_cut=z[43:136],y[173:365],x[124:387]",
    }
    assert _series_uid_from_row(row, cut) == uid
    assert _format_series_uid_for_title(uid, row["status"]) == f"series_uid={uid}*"
    assert _format_series_uid_for_title(uid, "success") == f"series_uid={uid}"


def test_series_uid_from_row_rejects_segm_rslt_folder_name(tmp_path) -> None:
    from scripts.visualize_segmentation import _series_uid_from_row

    cut = tmp_path / "segm_rslt" / "TCGA-60-2715_cut.nii.gz"
    cut.parent.mkdir(parents=True)
    cut.write_bytes(b"x")
    row = {"image_path": str(cut), "status": "success; organ_cut=z[0:1],y[0:1],x[0:1]"}
    assert _series_uid_from_row(row, cut) == ""


def test_series_uid_from_row_reads_tcia_cache_folder(tmp_path) -> None:
    from scripts.visualize_segmentation import _series_uid_from_row

    uid = "1.3.6.1.4.1.14519.5.2.1.9999.1.2.3"
    series = tmp_path / "data_cache" / "tcia" / uid
    series.mkdir(parents=True)
    row = {"image_path": str(series)}
    assert _series_uid_from_row(row, series) == uid


def test_backup_mask_used_when_live_mask_shape_mismatches(tmp_path) -> None:
    from scripts.visualize_segmentation import _backup_mask_candidate

    live = tmp_path / "segm_rslt" / "TCGA-17-Z018.nii.gz"
    bak = tmp_path / "segm_rslt_bak" / "TCGA-17-Z018.nii.gz"
    live.parent.mkdir()
    bak.parent.mkdir()
    live.write_bytes(b"x")
    bak.write_bytes(b"y")
    assert _backup_mask_candidate(live) == bak


def test_fit_z_crop_to_mask_infers_window() -> None:
    from scripts.visualize_segmentation import _fit_z_crop_to_mask

    volume = np.zeros((60, 32, 32), dtype=np.float32)
    volume[:] = 100  # soft tissue-ish filler
    volume[10:30] = -800  # lung-ish slab
    z0, z1 = _fit_z_crop_to_mask(volume, (20, 32, 32))
    assert z1 - z0 == 20
    assert 8 <= z0 <= 12


def test_apply_organ_cut_crops_volume_to_mask_shape() -> None:
    volume = np.zeros((267, 512, 512), dtype=np.float32)
    volume[0:164, 141:399, 85:416] = 1.0
    pet = np.zeros_like(volume)
    pet[0:164, 141:399, 85:416] = 2.0
    aligned = visualize_segmentation._apply_organ_cut_to_match_mask(
        volume,
        (164, 258, 331),
        status="success; organ_cut=z[0:164],y[141:399],x[85:416]",
        pet_volume=pet,
    )
    assert aligned is not None
    cropped, pet_c, note, spacing = aligned
    assert cropped.shape == (164, 258, 331)
    assert pet_c is not None and pet_c.shape == (164, 258, 331)
    assert "applied organ-cut crop" in note
    assert spacing is None  # bbox crop keeps caller spacing


def test_apply_organ_cut_returns_cut_nifti_spacing(tmp_path) -> None:
    """DICOM→cut swap must return the cut file spacing for MPR aspects."""
    sitk = pytest.importorskip("SimpleITK")

    mask_path = tmp_path / "TCGA-34-5234.nii.gz"
    cut_path = tmp_path / "TCGA-34-5234_cut.nii.gz"
    cut_arr = np.zeros((8, 6, 7), dtype=np.float32)
    cut_img = sitk.GetImageFromArray(cut_arr)
    # SimpleITK spacing is (x, y, z); loader returns (z, y, x).
    cut_img.SetSpacing((0.7, 0.7, 0.625))
    sitk.WriteImage(cut_img, str(cut_path))
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros_like(cut_arr)), str(mask_path))

    # Thick-slice DICOM-like volume that does not match the mask shape.
    dicom_like = np.zeros((3, 16, 16), dtype=np.float32)
    aligned = visualize_segmentation._apply_organ_cut_to_match_mask(
        dicom_like,
        cut_arr.shape,
        status="success; organ_cut=z[9:456],y[86:381],x[60:456]",
        mask_path=mask_path,
    )
    assert aligned is not None
    vol, _pet, note, spacing = aligned
    assert vol.shape == cut_arr.shape
    assert "loaded organ-cut CT" in note
    assert spacing is not None
    assert spacing == pytest.approx((0.625, 0.7, 0.7))
    # With cut spacing, coronal aspect is ~1; thick DICOM spacing would be >>1.
    _axial, coronal, _sag = _mpr_aspects(spacing)
    assert coronal == pytest.approx(0.625 / 0.7)


def test_apply_organ_cut_prefers_cut_nifti_over_bbox(tmp_path) -> None:
    """When bbox crop shape-matches but voxels differ, use the saved cut CT."""
    sitk = pytest.importorskip("SimpleITK")

    mask_path = tmp_path / "TCGA-34-5239.nii.gz"
    cut_path = tmp_path / "TCGA-34-5239_cut.nii.gz"
    cut_arr = np.full((4, 5, 6), 100.0, dtype=np.float32)
    cut_img = sitk.GetImageFromArray(cut_arr)
    cut_img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(cut_img, str(cut_path))
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros_like(cut_arr)), str(mask_path))

    # Full FOV whose organ_cut bbox has the mask shape but different HU.
    dicom_like = np.full((8, 10, 12), -900.0, dtype=np.float32)
    aligned = visualize_segmentation._apply_organ_cut_to_match_mask(
        dicom_like,
        cut_arr.shape,
        status="success; organ_cut=z[0:4],y[0:5],x[0:6]",
        mask_path=mask_path,
    )
    assert aligned is not None
    vol, _pet, note, _spacing = aligned
    assert "loaded organ-cut CT" in note
    np.testing.assert_array_equal(vol, cut_arr)


def test_pet_overlay_matching_cut_skips_when_crop_differs(
    tmp_path, monkeypatch, capsys
) -> None:
    cut = np.full((2, 3, 4), 100.0, dtype=np.float32)
    dicom = np.full((4, 6, 8), -900.0, dtype=np.float32)
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_volume_and_spacing",
        lambda _path: (dicom, (1.0, 1.0, 1.0)),
    )
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_pet_in_ct_space",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not fuse PET")),
    )
    pet = visualize_segmentation._pet_overlay_matching_cut_ct(
        cut,
        dicom_path=tmp_path / "ct",
        pet_path=tmp_path / "pet",
        status="success; organ_cut=z[0:2],y[0:3],x[0:4]",
    )
    assert pet is None
    assert "PET overlay skipped" in capsys.readouterr().err


def test_pet_overlay_matching_cut_returns_cropped_pet(tmp_path, monkeypatch) -> None:
    cut = np.full((2, 3, 4), 100.0, dtype=np.float32)
    dicom = np.zeros((4, 6, 8), dtype=np.float32)
    dicom[0:2, 0:3, 0:4] = 100.0
    pet_full = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8)
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_volume_and_spacing",
        lambda _path: (dicom, (1.0, 1.0, 1.0)),
    )
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_pet_in_ct_space",
        lambda *_a, **_k: pet_full,
    )
    pet = visualize_segmentation._pet_overlay_matching_cut_ct(
        cut,
        dicom_path=tmp_path / "ct",
        pet_path=tmp_path / "pet",
        status="success; organ_cut=z[0:2],y[0:3],x[0:4]",
    )
    assert pet is not None
    np.testing.assert_array_equal(pet, pet_full[0:2, 0:3, 0:4])


def test_row_from_log_prefers_success_mask_over_discard_rows(tmp_path):
    log = tmp_path / "segmentation_log.csv"
    log.write_text(
        "patient_id,image_path,diagnosis,segmentation_model,models_attempted,"
        "mask_path,n_mask_voxels,status\n"
        "TCGA-17-Z013,/tmp/a,,,,"",0,discarded: organ_fraction=0.2 < 0.4\n"
        "TCGA-17-Z013,/tmp/b,lung,nnunet_msd_lung,nnunet_msd_lung:ok,"
        "/tmp/mask.nii.gz,100,success\n",
        encoding="utf-8",
    )
    row = _row_from_log(log, "TCGA-17-Z013")
    assert row["status"] == "success"
    assert row["mask_path"] == "/tmp/mask.nii.gz"


def test_fallback_mask_path_uses_segm_rslt_bak(tmp_path, monkeypatch):
    from scripts.visualize_segmentation import _fallback_mask_path

    monkeypatch.chdir(tmp_path)
    bak_dir = tmp_path / "segm_rslt_bak"
    bak_dir.mkdir()
    mask = bak_dir / "TCGA-17-Z056.nii.gz"
    mask.write_bytes(b"mask")
    found = _fallback_mask_path("TCGA-17-Z056", log_path=tmp_path / "segm_rslt" / "segmentation_log.csv")
    assert found is not None
    assert found.resolve() == mask.resolve()


def test_mpr_indices_use_mask_center():
    mask = np.zeros((8, 10, 12), dtype=np.uint8)
    mask[2:5, 3:6, 8:11] = 1

    assert _mpr_indices(mask, mask.shape) == (3, 4, 9)


def test_mpr_indices_allow_axial_slice_override():
    mask = np.zeros((8, 10, 12), dtype=np.uint8)
    mask[2:5, 3:6, 8:11] = 1

    assert _mpr_indices(mask, mask.shape, slice_index=99) == (7, 4, 9)


def test_mpr_indices_fall_back_to_volume_center_without_mask():
    mask = np.zeros((8, 10, 12), dtype=np.uint8)

    assert _mpr_indices(mask, mask.shape) == (3, 4, 5)


def test_mpr_slice_indices_select_mask_intersecting_planes_across_each_axis():
    mask = np.zeros((12, 14, 16), dtype=np.uint8)
    mask[2:6, 3:10, 5:12] = 1
    mask[8:10, 11:13, 13:15] = 1

    axial = _mask_slice_indices(mask, axis=0, count=4)
    coronal = _mask_slice_indices(mask, axis=1, count=2)
    sagittal = _mask_slice_indices(mask, axis=2, count=2)

    assert len(axial) == len(set(axial)) == 4
    assert len(coronal) == len(set(coronal)) == 2
    assert len(sagittal) == len(set(sagittal)) == 2
    assert all(mask[index, :, :].sum() > 0 for index in axial)
    assert all(mask[:, index, :].sum() > 0 for index in coronal)
    assert all(mask[:, :, index].sum() > 0 for index in sagittal)


def test_mpr_slice_indices_include_preferred_axial_slice():
    mask = np.zeros((10, 12, 14), dtype=np.uint8)
    mask[2:8, 3:9, 4:10] = 1

    selected = _mask_slice_indices(mask, axis=0, count=4, preferred_index=0)

    assert len(selected) == 4
    assert 0 in selected


def test_mpr_aspects_use_physical_voxel_spacing():
    assert _mpr_aspects((5.0, 0.8, 0.6)) == pytest.approx((4 / 3, 25 / 3, 6.25))


def test_mpr_visualization_writes_eight_view_figure(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    volume = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    mask = np.zeros_like(volume)
    mask[2:5, 3:6, 8:11] = 1
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_volume_and_spacing",
        lambda _: (volume, (5.0, 0.8, 0.6)),
    )
    monkeypatch.setattr(visualize_segmentation, "_load_mask_array", lambda *_: mask)
    monkeypatch.setattr(visualize_segmentation, "_load_mask", lambda *_: mask)
    original_subplots = plt.subplots
    captured_axes_layouts = []
    captured_axes = []

    def capture_subplots(*args, **kwargs):
        fig, axes = original_subplots(*args, **kwargs)
        captured_axes_layouts.append(axes.shape)
        captured_axes.append(axes)
        return fig, axes

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    output = tmp_path / "mpr.png"

    visualize_segmentation.visualize(
        image_path=tmp_path / "ct.npy",
        mask_path=tmp_path / "mask.npy",
        out=output,
        mpr=True,
    )

    assert output.is_file()
    assert output.stat().st_size > 0
    assert captured_axes_layouts == [(2, 4)]
    titles = [[axis.get_title() for axis in row] for row in captured_axes[0]]
    assert all(title.startswith("Axial") for title in titles[0])
    assert titles[1][0].startswith("Coronal")
    assert titles[1][1].startswith("Coronal")
    assert titles[1][2].startswith("Sagittal")
    assert titles[1][3].startswith("Sagittal")


def test_pet_volume_is_overlaid_on_ct_mpr_views(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    volume = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    mask = np.zeros_like(volume)
    mask[2:5, 3:6, 8:11] = 1
    pet = np.ones_like(volume)
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_volume_and_spacing",
        lambda _: (volume, (5.0, 0.8, 0.6)),
    )
    monkeypatch.setattr(visualize_segmentation, "_load_mask_array", lambda *_: mask)
    monkeypatch.setattr(visualize_segmentation, "_load_mask", lambda *_: mask)
    monkeypatch.setattr(
        visualize_segmentation,
        "_load_pet_in_ct_space",
        lambda *_: pet,
    )
    overlays: list[tuple[int, ...]] = []

    def record_overlay(_axis, pet_slice):
        overlays.append(pet_slice.shape)

    monkeypatch.setattr(visualize_segmentation, "_overlay_pet", record_overlay)
    output = tmp_path / "pet_mpr.png"

    visualize_segmentation.visualize(
        image_path=tmp_path / "ct",
        pet_image_path=tmp_path / "pet",
        mask_path=tmp_path / "mask.nii.gz",
        out=output,
        mpr=True,
    )

    assert output.is_file()
    assert len(overlays) == 8
    assert all(len(shape) == 2 for shape in overlays)


def test_pet_is_resampled_to_ct_physical_grid(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    from scripts.visualize_segmentation import _load_pet_in_ct_space

    ct_array = np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    pet_array = np.full(ct_array.shape, 7.5, dtype=np.float32)
    ct_image = sitk.GetImageFromArray(ct_array)
    pet_image = sitk.GetImageFromArray(pet_array)
    for image in (ct_image, pet_image):
        image.SetSpacing((0.7, 0.8, 2.0))
        image.SetOrigin((12.0, -4.0, 30.0))
    ct_path = tmp_path / "ct.nii.gz"
    pet_path = tmp_path / "pet.nii.gz"
    sitk.WriteImage(ct_image, str(ct_path))
    sitk.WriteImage(pet_image, str(pet_path))

    aligned = _load_pet_in_ct_space(ct_path, pet_path, ct_array)

    np.testing.assert_allclose(aligned, pet_array)


def test_pet_dicom_with_different_frame_uid_warns_and_resamples(
    tmp_path, monkeypatch, capsys
):
    sitk = pytest.importorskip("SimpleITK")
    ct_array = np.zeros((2, 3, 4), dtype=np.float32)
    pet_array = np.ones((2, 3, 4), dtype=np.float32)
    ct_image = sitk.GetImageFromArray(ct_array)
    pet_image = sitk.GetImageFromArray(pet_array)
    for image in (ct_image, pet_image):
        image.SetSpacing((1.0, 1.0, 1.0))
        image.SetOrigin((0.0, 0.0, 0.0))
    images = {
        tmp_path / "ct": (ct_image, "frame-ct", True),
        tmp_path / "pet": (pet_image, "frame-pet", True),
    }
    monkeypatch.setattr(
        visualize_segmentation,
        "_read_sitk_image",
        lambda path: images[path],
    )

    aligned = visualize_segmentation._load_pet_in_ct_space(
        tmp_path / "ct", tmp_path / "pet", ct_array
    )

    np.testing.assert_allclose(aligned, pet_array)
    assert "FrameOfReferenceUID values differ" in capsys.readouterr().err


def test_pet_auto_discovery_downloads_largest_series_from_ct_study(
    tmp_path, monkeypatch
):
    cache_dir = tmp_path / "data_cache" / "tcia"
    ct_path = cache_dir / "ct-series"
    ct_path.mkdir(parents=True)
    calls = []

    class FakeTciaClient:
        def __init__(self, *, cache_dir):
            assert cache_dir == cache_dir_arg

        def list_series_for_patient(self, patient_id):
            assert patient_id == "TCGA-17-Z017"
            return [
                TciaSeries(
                    patient_id,
                    "pet-other-study",
                    "PT",
                    "TCGA-LUAD",
                    image_count=100,
                    source_metadata={"StudyInstanceUID": "other-study"},
                ),
                TciaSeries(
                    patient_id,
                    "pet-small",
                    "PT",
                    "TCGA-LUAD",
                    image_count=12,
                    source_metadata={"StudyInstanceUID": "ct-study"},
                ),
                TciaSeries(
                    patient_id,
                    "pet-large",
                    "PT",
                    "TCGA-LUAD",
                    image_count=30,
                    source_metadata={"StudyInstanceUID": "ct-study"},
                ),
            ]

        def download_series(self, series_uid):
            calls.append(series_uid)
            path = cache_dir / series_uid
            path.mkdir()
            return path

    cache_dir_arg = cache_dir
    monkeypatch.setattr(
        visualize_segmentation,
        "_dicom_series_identity",
        lambda _: ("TCGA-17-Z017", "ct-study"),
    )
    monkeypatch.setattr(
        "agentic_radiogen.data.tcia_client.TciaClient", FakeTciaClient
    )

    pet_path, message = _discover_pet_series(
        image_path=ct_path,
        patient_id="",
        series_uid="ct-series",
    )

    assert pet_path == cache_dir / "pet-large"
    assert calls == ["pet-large"]
    assert "pet-large" in message


def test_visualizer_main_auto_passes_discovered_pet_to_visualize(
    tmp_path, monkeypatch
):
    pet_path = tmp_path / "pet"
    received = {}
    monkeypatch.setattr(sys, "argv", [
        "visualize_segmentation.py",
        "--image",
        str(tmp_path / "ct.nii.gz"),
        "--mask",
        str(tmp_path / "mask.nii.gz"),
    ])
    monkeypatch.setattr(
        visualize_segmentation,
        "_discover_pet_series",
        lambda **_: (pet_path, "using paired PET"),
    )
    monkeypatch.setattr(
        visualize_segmentation,
        "visualize",
        lambda **kwargs: received.update(kwargs),
    )

    visualize_segmentation.main()

    assert received["pet_image_path"] == pet_path
