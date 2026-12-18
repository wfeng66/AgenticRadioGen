from pathlib import Path

import numpy as np
import pytest

from scripts import visualize_mask_comparison as viewer


def test_patient_id_is_extracted_from_mask_name_or_parent():
    assert viewer._patient_id_from_path(
        Path("predictions/TCGA-17-Z056_prediction.nii.gz")
    ) == "TCGA-17-Z056"
    assert viewer._patient_id_from_path(
        Path("labels/patient_001/ground_truth.nii.gz")
    ) == "patient_001"


def test_discover_cases_matches_by_patient_id_and_reports_missing_gt(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        viewer,
        "_discover_dicom_series",
        lambda *_args, **_kwargs: pytest.fail("CT discovery should be lazy"),
    )

    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    gt = gt_dir / "TCGA-17-Z056.nii.gz"
    pred = pred_dir / "TCGA-17-Z056.nii.gz"
    other_pred = pred_dir / "TCGA-99-Z999.nii.gz"
    for path in (gt, pred, other_pred):
        path.write_bytes(b"")

    cases, messages = viewer._discover_cases(tmp_path, gt_dir, pred_dir)

    assert len(cases) == 1
    assert cases[0].ct is None
    assert cases[0].ground_truth == gt
    assert cases[0].prediction == pred
    assert any("TCGA-99-Z999: ground truth not found" in message for message in messages)


def test_ct_lookup_is_scoped_to_the_current_patient(tmp_path, monkeypatch):
    selected = viewer.DicomSeries("patient-001", "series-1", tmp_path, 4)
    calls = []
    monkeypatch.setattr(
        viewer,
        "_discover_dicom_series",
        lambda root, patient_id: calls.append((root, patient_id)) or [selected],
    )
    monkeypatch.setattr(
        viewer,
        "_select_ct_series",
        lambda candidates, _reference: candidates[0],
    )
    case = viewer.PatientCase(
        "patient-001",
        None,
        tmp_path / "label.nii.gz",
        tmp_path / "prediction.nii.gz",
    )

    result = viewer._resolve_ct_series(tmp_path / "ct", case)

    assert result is selected
    assert calls == [(tmp_path / "ct", "patient-001")]


def test_discover_dicom_series_groups_files_by_patient_and_series(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    series_uid = generate_uid()
    patient_dir = tmp_path / "ct" / "patient-001" / "series"
    patient_dir.mkdir(parents=True)
    for index in range(2):
        dataset = Dataset()
        dataset.file_meta = FileMetaDataset()
        dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset.file_meta.MediaStorageSOPClassUID = generate_uid()
        dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        dataset.SOPClassUID = dataset.file_meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID
        dataset.PatientID = "patient-001"
        dataset.SeriesInstanceUID = series_uid
        dataset.Modality = "CT"
        dataset.InstanceNumber = index + 1
        pydicom.dcmwrite(
            str(patient_dir / f"{index}.dcm"), dataset, enforce_file_format=True
        )

    series = viewer._discover_dicom_series(tmp_path / "ct")

    assert len(series) == 1
    assert series[0].patient_id == "patient-001"
    assert series[0].series_uid == series_uid
    assert series[0].directory == patient_dir
    assert series[0].file_count == 2


def test_select_ct_series_uses_reference_shape_and_spacing(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("nibabel")

    reference = sitk.GetImageFromArray(np.zeros((8, 10, 12), dtype=np.float32))
    reference.SetSpacing((0.7, 0.8, 2.0))
    reference_path = tmp_path / "image.nii.gz"
    sitk.WriteImage(reference, str(reference_path))
    candidates = [
        viewer.DicomSeries(
            "patient", "wrong", tmp_path / "wrong", 8,
            (12, 10, 8), (0.7, 0.8, 1.0),
        ),
        viewer.DicomSeries(
            "patient", "right", tmp_path / "right", 8,
            (12, 10, 8), (0.7, 0.8, 2.0),
        ),
    ]

    selected = viewer._select_ct_series(candidates, reference_path)

    assert selected is candidates[1]


def test_best_overlap_slice_is_selected_independently_on_each_axis():
    gt = np.zeros((8, 9, 10), dtype=bool)
    pred = np.zeros_like(gt)
    gt[1:3, 2:5, 3:6] = True
    pred[2:5, 3:6, 4:7] = True

    indices, has_overlap = viewer._best_overlap_indices(gt, pred)

    assert has_overlap
    assert indices == (2, 3, 4)


def test_overlay_uses_yellow_gt_blue_prediction_and_green_overlap():
    gt = np.array([[True, True, False]])
    pred = np.array([[True, False, True]])

    overlay = viewer._rgba_overlay(gt, pred)

    np.testing.assert_allclose(overlay[0, 0], (0.125, 0.788, 0.439, 0.72))
    np.testing.assert_allclose(overlay[0, 1], (1.0, 0.831, 0.0, 0.58))
    np.testing.assert_allclose(overlay[0, 2], (0.086, 0.514, 1.0, 0.58))


def test_alignment_resamples_cropped_mask_using_physical_origin(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("nibabel")

    ct_image = sitk.GetImageFromArray(np.zeros((6, 6, 6), dtype=np.int16))
    ct_image.SetSpacing((1.0, 1.0, 1.0))
    ct_dir = tmp_path / "ct"
    ct_dir.mkdir()

    # The test reads a NIfTI CT reference through a one-file series-like fixture;
    # the DICOM reader itself is outside this geometry-resampling test.
    mask = np.ones((2, 2, 2), dtype=np.uint8)
    mask_image = sitk.GetImageFromArray(mask)
    mask_image.SetSpacing((1.0, 1.0, 1.0))
    mask_image.SetOrigin((2.0, 2.0, 2.0))
    gt_path = tmp_path / "gt.nii.gz"
    pred_path = tmp_path / "pred.nii.gz"
    sitk.WriteImage(mask_image, str(gt_path))
    sitk.WriteImage(mask_image, str(pred_path))

    class FakeReader:
        def SetFileNames(self, _files):
            pass

        def Execute(self):
            return ct_image

    monkeypatch.setattr(sitk, "ImageSeriesReader", type(
        "ReaderFactory",
        (),
        {
            "GetGDCMSeriesFileNames": staticmethod(lambda *_args: ["ct.dcm"]),
            "__new__": lambda cls: FakeReader(),
        },
    ))
    ct, aligned_gt, aligned_pred, _spacing, warnings, _ct = viewer._load_and_align(
        viewer.DicomSeries("patient", "uid", ct_dir, 1),
        (gt_path, pred_path),
    )

    assert ct.shape == (6, 6, 6)
    assert np.argwhere(aligned_gt).min(axis=0).tolist() == [2, 2, 2]
    assert np.argwhere(aligned_gt).max(axis=0).tolist() == [3, 3, 3]
    np.testing.assert_array_equal(aligned_gt, aligned_pred)
    assert not warnings


def test_alignment_uses_verified_voxel_grid_when_nifti_origin_is_wrong(
    tmp_path, monkeypatch
):
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("nibabel")

    ct_array = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    ct_image = sitk.GetImageFromArray(ct_array)
    ct_image.SetSpacing((0.7, 0.8, 2.0))
    ct_image.SetOrigin((50.0, -30.0, 100.0))
    reference_image = sitk.GetImageFromArray(ct_array)
    reference_image.SetSpacing((0.7, 0.8, 1.0))
    reference_path = tmp_path / "image.nii.gz"
    sitk.WriteImage(reference_image, str(reference_path))

    mask = np.zeros_like(ct_array, dtype=np.uint8)
    mask[1:3, 2:4, 2:5] = 1
    mask_image = sitk.GetImageFromArray(mask)
    mask_image.SetSpacing((0.7, 0.8, 1.0))
    gt_path = tmp_path / "label.nii.gz"
    pred_path = tmp_path / "prediction.nii.gz"
    sitk.WriteImage(mask_image, str(gt_path))
    sitk.WriteImage(mask_image, str(pred_path))

    class FakeReader:
        def SetFileNames(self, _files):
            pass

        def Execute(self):
            return ct_image

    monkeypatch.setattr(viewer, "_read_nifti_geometry", lambda _path: [])
    monkeypatch.setattr(
        sitk,
        "ImageSeriesReader",
        type(
            "ReaderFactory",
            (),
            {
                "GetGDCMSeriesFileNames": staticmethod(lambda *_args: ["ct.dcm"]),
                "__new__": lambda cls: FakeReader(),
            },
        ),
    )

    _ct, aligned_gt, aligned_pred, _spacing, warnings, _image = viewer._load_and_align(
        viewer.DicomSeries("patient", "uid", tmp_path, 1),
        (gt_path, pred_path),
        reference_path,
    )

    np.testing.assert_array_equal(aligned_gt, mask.astype(bool))
    np.testing.assert_array_equal(aligned_pred, mask.astype(bool))
    assert any("aligned by voxel index" in warning for warning in warnings)


def test_alignment_warning_is_red_below_image_views():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, _axes = plt.subplots(1, 3)
    viewer._set_alignment_warning(figure, ["mask affine is missing"])

    warning = figure.texts[0]
    assert "Alignment warning:" in warning.get_text()
    assert warning.get_color() == "red"
    assert warning.get_position()[1] < 0.05
    plt.close(figure)


def test_missing_nifti_transform_is_reported_as_alignment_warning(tmp_path):
    nib = pytest.importorskip("nibabel")

    image = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))
    image.set_qform(np.eye(4), code=0)
    image.set_sform(np.eye(4), code=0)
    path = tmp_path / "header_without_transform.nii.gz"
    nib.save(image, str(path))

    warnings = viewer._read_nifti_geometry(path)

    assert any("no coded qform/sform" in warning for warning in warnings)


def test_render_case_draws_three_planes_and_3d_mask_surfaces(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("skimage")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class Geometry:
        def GetSpacing(self):
            return (1.0, 1.0, 1.0)

        def GetDirection(self):
            return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        def GetOrigin(self):
            return (0.0, 0.0, 0.0)

    ct = np.zeros((8, 9, 10), dtype=np.float32)
    gt = np.zeros_like(ct, dtype=bool)
    pred = np.zeros_like(ct, dtype=bool)
    gt[2:5, 3:6, 4:7] = True
    pred[3:6, 4:7, 5:8] = True
    data = (ct, gt, pred, (1.0, 1.0, 1.0), ["geometry warning"], Geometry())
    case = viewer.PatientCase(
        "patient",
        viewer.DicomSeries("patient", "series", Path("ct"), 1),
        Path("gt.nii.gz"),
        Path("pred.nii.gz"),
        Path("cached-image.nii.gz"),
    )
    received = {}
    monkeypatch.setattr(
        viewer,
        "_load_and_align",
        lambda ct_series, masks, reference_image_path: (
            received.update(reference=reference_image_path) or data
        ),
    )
    figure = plt.figure(figsize=(8, 6))

    result = viewer._render_case(case, figure, 1, 1)

    assert result is data
    assert received["reference"] == case.reference_image
    assert len(figure.axes) == 4
    assert figure.axes[0].get_title().startswith("Axial")
    assert figure.axes[1].get_title().startswith("Coronal")
    assert figure.axes[2].get_title().startswith("Sagittal")
    assert len(figure.axes[3].collections) == 3
    assert figure.axes[3].get_legend() is None
    assert [
        text.get_text() for text in figure.legends[0].get_texts()
    ] == ["GT only", "Prediction only", "Overlap"]
    metrics = figure._suptitle.get_text()
    assert "GT voxels=27" in metrics
    assert "Prediction voxels=27" in metrics
    assert "Overlap voxels=8" in metrics
    assert "Dice=0.2963" in metrics
    warning = next(
        text for text in figure.texts if text.get_text().startswith("Alignment warning:")
    )
    assert warning.get_color() == "red"
    plt.close(figure)


def test_3d_surface_keeps_sparse_masks_when_downsampling():
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("skimage")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class Geometry:
        def GetSpacing(self):
            return (1.0, 1.0, 1.0)

        def GetDirection(self):
            return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        def GetOrigin(self):
            return (0.0, 0.0, 0.0)

    mask = np.zeros((8, 100, 100), dtype=bool)
    mask[4, 51, 51] = True
    figure = plt.figure()
    axis = figure.add_subplot(projection="3d")

    viewer._add_mask_surface(axis, mask, Geometry(), "#ffd400", "sparse", wireframe=True)

    assert len(axis.collections) == 1
    plt.close(figure)


def test_space_and_enter_advance_patients_and_q_closes_viewer(monkeypatch, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent

    cases = [
        viewer.PatientCase(str(index), None, tmp_path / "gt.nii.gz", tmp_path / "pred.nii.gz")
        for index in range(3)
    ]
    rendered = []
    monkeypatch.setattr(
        viewer,
        "_render_case",
        lambda case, *_args, **_kwargs: rendered.append(case.patient_id),
    )

    def show_until_quit():
        figure = plt.gcf()
        for key in (" ", "enter", "q"):
            event = KeyEvent("key_press_event", figure.canvas, key=key)
            figure.canvas.callbacks.process("key_press_event", event)
        assert not plt.fignum_exists(figure.number)

    monkeypatch.setattr(plt, "show", show_until_quit)
    viewer._show_cases(cases, tmp_path)

    assert rendered == ["0", "1", "2"]


@pytest.mark.parametrize(
    ("viz_size", "expected_inches"),
    [
        ("small", (10.0, 7.0)),
        ("median", (13.0, 9.0)),
        ("big", (16.0, 11.0)),
    ],
)
def test_visualization_size_presets(monkeypatch, tmp_path, viz_size, expected_inches):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case = viewer.PatientCase("patient", None, tmp_path / "gt.nii.gz", tmp_path / "pred.nii.gz")
    monkeypatch.setattr(viewer, "_render_case", lambda *_args, **_kwargs: None)
    observed_size = []

    def show_and_close():
        figure = plt.gcf()
        observed_size.append(tuple(figure.get_size_inches()))
        plt.close(figure)

    monkeypatch.setattr(plt, "show", show_and_close)
    viewer._show_cases([case], tmp_path, viz_size)

    assert observed_size == [expected_inches]
