#!/usr/bin/env python3
"""Compare ground-truth and predicted NIfTI masks on their CT DICOM series.

Example:
    python scripts/visualize_mask_comparison.py \
        --series-path data/ct --gt-path data/labels --mask-path data/predictions

Use the mouse wheel over a slice to navigate that plane. Press 1/2/3 to choose
the active plane, Up/Down to move through it, Space/Enter or n to advance to
the next patient, p to go back, and q to quit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

_GT_COLOR = "#ffd400"
_PREDICTION_COLOR = "#1683ff"
_OVERLAP_COLOR = "#20c970"
_VIZ_SIZES = {
    "small": (10, 7),
    "median": (13, 9),
    "big": (16, 11),
}


@dataclass(frozen=True)
class DicomSeries:
    patient_id: str
    series_uid: str
    directory: Path
    file_count: int
    size_xyz: tuple[int, int, int] | None = None
    spacing_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class PatientCase:
    patient_id: str
    ct: DicomSeries | None
    ground_truth: Path
    prediction: Path
    reference_image: Path | None = None


def _normalized_id(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _patient_id_from_path(path: Path) -> str:
    """Extract a TCGA ID or a filename/directory patient token."""
    for part in reversed(path.parts):
        match = re.search(r"TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}", part, re.I)
        if match:
            return match.group(0).upper()

    ignored = {
        "MASK", "MASKS", "PRED", "PREDICTION", "PREDICTIONS", "SEG",
        "SEGMENTATION", "LABEL", "LABELS", "GT", "GROUNDTRUTH",
        "GROUND_TRUTH", "GROUNDTRUTHS", "CT", "SERIES", "OUTPUT",
        "OUTPUTS", "IMAGES", "DATA",
    }
    for part in reversed(path.parts):
        stem = part
        for suffix in (".nii.gz", ".nii", ".gz"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        stem = re.sub(
            r"(?i)(?:[_\-.](?:mask|pred|prediction|seg|segmentation|label|gt|groundtruth|ground_truth))+$",
            "",
            stem,
        )
        if stem and stem.upper() not in ignored and _normalized_id(stem):
            return stem
    return ""


def _nifti_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.name.lower().endswith(".nii.gz") else []
    return sorted(item for item in path.rglob("*.nii.gz") if item.is_file())


def _discover_dicom_series(
    root: Path, patient_id: str | None = None
) -> list[DicomSeries]:
    import pydicom
    from pydicom.errors import InvalidDicomError

    expected_patient_id = patient_id
    if root.is_file():
        directories = [(str(root.parent), [], [root.name])]
    else:
        search_roots = [root]
        if patient_id:
            wanted_id = _normalized_id(patient_id)
            patient_roots = [
                child
                for child in root.iterdir()
                if child.is_dir() and _normalized_id(child.name) == wanted_id
            ]
            if patient_roots:
                search_roots = patient_roots
            else:
                print(
                    f"No CT folder named {patient_id} under {root}; "
                    "falling back to DICOM PatientID search",
                    flush=True,
                )
        directories = (
            entry
            for search_root in search_roots
            for entry in os.walk(search_root)
        )

    result_by_uid: dict[tuple[str, str], DicomSeries] = {}
    scanned = 0
    for current, _, filenames in directories:
        dcm_names = [
            name for name in filenames if name.lower().endswith(".dcm")
        ]
        if not dcm_names:
            continue
        scanned += 1
        if scanned == 1 or scanned % 100 == 0:
            print(
                f"Scanning CT DICOM directories: {scanned} checked, "
                f"{len(result_by_uid)} CT series found",
                flush=True,
            )

        header = None
        for name in dcm_names:
            try:
                header = pydicom.dcmread(
                    str(Path(current) / name),
                    stop_before_pixels=True,
                    specific_tags=[
                        "PatientID", "SeriesInstanceUID", "Modality",
                        "Rows", "Columns", "PixelSpacing",
                        "SpacingBetweenSlices", "SliceThickness",
                    ],
                )
                break
            except (InvalidDicomError, OSError, EOFError, ValueError):
                continue
        if header is None or str(getattr(header, "Modality", "")).upper() != "CT":
            continue
        patient_id = str(getattr(header, "PatientID", "") or "").strip()
        series_uid = str(getattr(header, "SeriesInstanceUID", "") or "").strip()
        if not patient_id:
            continue
        if expected_patient_id and _normalized_id(patient_id) != _normalized_id(
            expected_patient_id
        ):
            continue

        rows = int(getattr(header, "Rows", 0) or 0)
        columns = int(getattr(header, "Columns", 0) or 0)
        pixel_spacing = getattr(header, "PixelSpacing", None)
        z_spacing = getattr(
            header,
            "SpacingBetweenSlices",
            getattr(header, "SliceThickness", None),
        )
        size_xyz = (
            (columns, rows, len(dcm_names)) if columns and rows else None
        )
        spacing_xyz = None
        if pixel_spacing is not None and len(pixel_spacing) >= 2:
            spacing_xyz = (
                float(pixel_spacing[1]),
                float(pixel_spacing[0]),
                abs(float(z_spacing)) if z_spacing is not None else 0.0,
            )
        key = (patient_id, series_uid or str(Path(current)))
        discovered = DicomSeries(
            patient_id,
            series_uid,
            Path(current),
            len(dcm_names),
            size_xyz,
            spacing_xyz,
        )
        previous = result_by_uid.get(key)
        if previous is None or discovered.file_count > previous.file_count:
            result_by_uid[key] = discovered

    result = list(result_by_uid.values())
    print(
        f"Finished DICOM scan: {scanned} directories checked, "
        f"{len(result)} CT series found",
        flush=True,
    )
    return result


def _index_by_patient(paths: list[Path]) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for path in paths:
        patient_id = _patient_id_from_path(path)
        if patient_id:
            result.setdefault(_normalized_id(patient_id), []).append(path)
    return result


def _discover_cases(
    series_path: Path, gt_path: Path, mask_path: Path
) -> tuple[list[PatientCase], list[str]]:
    print(f"Discovering predicted masks under {mask_path}...", flush=True)
    ground_truths = _index_by_patient(_nifti_files(gt_path))
    prediction_files = _nifti_files(mask_path)
    predictions = _index_by_patient(prediction_files)
    print(
        f"Found {len(predictions)} predicted patient IDs; "
        f"CT lookup will happen per patient under {series_path}.",
        flush=True,
    )

    cases: list[PatientCase] = []
    messages: list[str] = []
    for patient_key, predicted_paths in sorted(predictions.items()):
        patient_id = _patient_id_from_path(predicted_paths[0])
        if len(predicted_paths) != 1:
            messages.append(
                f"{patient_id}: found {len(predicted_paths)} predicted masks; skipping ambiguous match"
            )
            continue
        gt_matches = ground_truths.get(patient_key, [])
        if len(gt_matches) != 1:
            state = "not found" if not gt_matches else f"found {len(gt_matches)} files"
            messages.append(f"{patient_id}: ground truth {state}; skipping")
            continue
        reference_image = gt_matches[0].parent / "image.nii.gz"
        if not reference_image.is_file():
            reference_image = None
        cases.append(
            PatientCase(
                patient_id=patient_id,
                ct=None,
                ground_truth=gt_matches[0],
                prediction=predicted_paths[0],
                reference_image=reference_image,
            )
        )

    if not predictions:
        if prediction_files:
            messages.append(
                f"Could not identify patient IDs in any prediction masks under {mask_path}"
            )
        else:
            messages.append(f"No .nii.gz prediction masks found under {mask_path}")
    print(f"Matched {len(cases)} patient case(s).", flush=True)
    return cases, messages


def _resolve_ct_series(series_root: Path, case: PatientCase) -> DicomSeries:
    candidates = _discover_dicom_series(series_root, patient_id=case.patient_id)
    if not candidates:
        raise ValueError(f"No CT DICOM series found for patient {case.patient_id}")
    selected = _select_ct_series(
        candidates, case.reference_image or case.ground_truth
    )
    if selected is None:
        raise ValueError(
            f"Found {len(candidates)} CT series for {case.patient_id}, but none "
            "uniquely matched the ground-truth volume geometry"
        )
    return selected


def _select_ct_series(
    candidates: list[DicomSeries], reference_path: Path
) -> DicomSeries | None:
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None

    import nibabel as nib

    reference = nib.load(str(reference_path))
    if len(reference.shape) != 3:
        return None
    expected_shape = tuple(int(value) for value in reference.shape)
    expected_spacing = np.asarray(nib.affines.voxel_sizes(reference.affine))
    shape_matches = [
        series
        for series in candidates
        if series.size_xyz == expected_shape
        and series.spacing_xyz is not None
        and np.allclose(
            series.spacing_xyz[:2], expected_spacing[:2], rtol=0.01, atol=0.01
        )
    ]
    if len(shape_matches) == 1:
        return shape_matches[0]
    matches = [
        series
        for series in shape_matches
        if series.spacing_xyz is not None
        and np.isclose(series.spacing_xyz[2], expected_spacing[2], rtol=0.01, atol=0.01)
    ]
    return matches[0] if len(matches) == 1 else None


def _read_nifti_geometry(path: Path) -> list[str]:
    """Check that the NIfTI has usable and unambiguous spatial transform metadata."""
    import nibabel as nib

    image = nib.load(str(path))
    header = image.header
    qform, qcode = header.get_qform(coded=True)
    sform, scode = header.get_sform(coded=True)
    warnings: list[str] = []
    if not int(qcode or 0) and not int(scode or 0):
        warnings.append(
            f"{path.name}: NIfTI has no coded qform/sform; crop position and orientation may be unreliable"
        )
    elif qcode and scode and qform is not None and sform is not None:
        if not np.allclose(qform, sform, atol=1e-3):
            warnings.append(
                f"{path.name}: NIfTI qform and sform disagree; selected physical transform may be ambiguous"
            )

    affine = np.asarray(image.affine, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8
    ):
        warnings.append(f"{path.name}: NIfTI affine is invalid; spatial alignment is uncertain")
    return warnings


def _valid_geometry(image) -> bool:
    if image.GetDimension() != 3:
        return False
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64)
    return bool(
        np.isfinite(spacing).all()
        and np.all(spacing > 0)
        and np.isfinite(origin).all()
        and np.isfinite(direction).all()
        and abs(float(np.linalg.det(direction.reshape(3, 3)))) > 1e-8
    )


def _same_grid(left, right) -> bool:
    return bool(
        left.GetDimension() == right.GetDimension() == 3
        and left.GetSize() == right.GetSize()
        and np.allclose(left.GetSpacing(), right.GetSpacing(), atol=1e-4)
        and np.allclose(left.GetOrigin(), right.GetOrigin(), atol=1e-3)
        and np.allclose(left.GetDirection(), right.GetDirection(), atol=1e-5)
    )


def _reference_voxels_match(reference_image, ct_image, ct_array: np.ndarray) -> bool:
    if (
        reference_image.GetDimension() != 3
        or reference_image.GetSize() != ct_image.GetSize()
        or not np.allclose(
            reference_image.GetSpacing()[:2],
            ct_image.GetSpacing()[:2],
            atol=1e-4,
        )
    ):
        return False
    import SimpleITK as sitk

    reference_array = sitk.GetArrayViewFromImage(reference_image)
    sample_indices = sorted(
        {
            0,
            ct_array.shape[0] // 4,
            ct_array.shape[0] // 2,
            (3 * ct_array.shape[0]) // 4,
            ct_array.shape[0] - 1,
        }
    )
    return all(
        np.allclose(
            reference_array[index],
            ct_array[index],
            rtol=0,
            atol=1e-3,
        )
        for index in sample_indices
    )


def _load_and_align(
    ct_series: DicomSeries,
    mask_paths: tuple[Path, Path],
    reference_image_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float], list[str], object]:
    import SimpleITK as sitk

    warnings: list[str] = []
    for mask_path in mask_paths:
        warnings.extend(_read_nifti_geometry(mask_path))

    reader = sitk.ImageSeriesReader()
    if ct_series.series_uid:
        gdcm_order = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(ct_series.directory), ct_series.series_uid
        )
    else:
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(
            str(ct_series.directory)
        ) or ()
        if len(series_ids) != 1:
            raise ValueError(
                f"Cannot identify one DICOM series in {ct_series.directory}"
            )
        gdcm_order = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(ct_series.directory), series_ids[0]
        )
    if not gdcm_order:
        raise ValueError(
            f"No DICOM instances for series {ct_series.series_uid} in {ct_series.directory}"
        )
    reader.SetFileNames(gdcm_order)
    ct_image = reader.Execute()
    if not _valid_geometry(ct_image):
        warnings.append("CT DICOM geometry is invalid; spatial alignment is uncertain")

    ct_array = np.asarray(sitk.GetArrayFromImage(ct_image), dtype=np.float32)
    if ct_array.ndim != 3:
        raise ValueError(f"Expected a 3D CT series, got array shape {ct_array.shape}")

    reference_image = None
    use_index_alignment = False
    if reference_image_path is not None:
        reference_image = sitk.ReadImage(str(reference_image_path))
        use_index_alignment = _reference_voxels_match(
            reference_image, ct_image, ct_array
        ) and not _same_grid(reference_image, ct_image)
        if use_index_alignment:
            warnings.append(
                "NIfTI physical geometry disagrees with DICOM; cached image voxels "
                "match the CT, so masks are aligned by voxel index"
            )

    aligned_masks = []
    for mask_path in mask_paths:
        mask_image = sitk.ReadImage(str(mask_path))
        if not _valid_geometry(mask_image):
            warnings.append(
                f"{mask_path.name}: invalid mask geometry; spatial alignment is uncertain"
            )
        if mask_image.GetDimension() != 3:
            raise ValueError(f"{mask_path} is not a 3D NIfTI volume")
        binary = sitk.Cast(mask_image > 0, sitk.sitkUInt8)
        if (
            use_index_alignment
            and reference_image is not None
            and _same_grid(mask_image, reference_image)
            and mask_image.GetSize() == ct_image.GetSize()
        ):
            aligned_array = np.asarray(
                sitk.GetArrayFromImage(binary), dtype=bool
            )
        else:
            aligned = sitk.Resample(
                binary,
                ct_image,
                sitk.Transform(),
                sitk.sitkNearestNeighbor,
                0,
                sitk.sitkUInt8,
            )
            aligned_array = np.asarray(sitk.GetArrayFromImage(aligned), dtype=bool)
        source_nonempty = bool(np.any(sitk.GetArrayViewFromImage(binary)))
        if source_nonempty and not aligned_array.any():
            warnings.append(
                f"{mask_path.name}: foreground falls outside the CT field of view after physical-space resampling"
            )
        aligned_masks.append(aligned_array)

    spacing_xyz = ct_image.GetSpacing()
    spacing_zyx = (
        float(spacing_xyz[2]),
        float(spacing_xyz[1]),
        float(spacing_xyz[0]),
    )
    return ct_array, aligned_masks[0], aligned_masks[1], spacing_zyx, warnings, ct_image


def _best_overlap_indices(
    ground_truth: np.ndarray, prediction: np.ndarray
) -> tuple[tuple[int, int, int], bool]:
    intersection = ground_truth & prediction
    has_overlap = bool(intersection.any())
    score = intersection if has_overlap else (ground_truth.astype(np.uint8) + prediction)
    indices = []
    for axis in range(3):
        reduce_axes = tuple(index for index in range(3) if index != axis)
        counts = score.sum(axis=reduce_axes)
        indices.append(int(np.argmax(counts)) if np.any(counts) else score.shape[axis] // 2)
    return (indices[0], indices[1], indices[2]), has_overlap


def _rgba_overlay(ground_truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Yellow ground truth, blue prediction, and green shared voxels."""
    image = np.zeros((*ground_truth.shape, 4), dtype=np.float32)
    both = ground_truth & prediction
    image[ground_truth & ~prediction] = (1.0, 0.831, 0.0, 0.58)
    image[prediction & ~ground_truth] = (0.086, 0.514, 1.0, 0.58)
    image[both] = (0.125, 0.788, 0.439, 0.72)
    return image


def _add_mask_surface(
    ax,
    mask: np.ndarray,
    ct_image,
    color: str,
    label: str,
    *,
    wireframe: bool = False,
    alpha: float = 0.55,
) -> None:
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from skimage.measure import block_reduce, marching_cubes

    if not mask.any():
        return
    factors_zyx = tuple(max(1, math.ceil(size / 96)) for size in mask.shape)
    reduced = block_reduce(
        mask.astype(np.uint8),
        block_size=factors_zyx,
        func=np.max,
    )
    if not reduced.any():
        return
    padded = np.pad(reduced.astype(np.uint8), 1)
    mesh = marching_cubes(padded, level=0.5, step_size=1)
    vertices, faces = mesh[0], mesh[1]
    factors_xyz = np.asarray(factors_zyx[::-1], dtype=np.float64)
    indices_xyz = (
        (vertices[:, [2, 1, 0]] - 1.0) * factors_xyz
        + (factors_xyz - 1.0) / 2.0
    )
    spacing_xyz = np.asarray(ct_image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(ct_image.GetDirection(), dtype=np.float64).reshape(3, 3)
    physical_xyz = (
        direction @ (indices_xyz * spacing_xyz).T
    ).T + np.asarray(ct_image.GetOrigin(), dtype=np.float64)
    if wireframe:
        edges = np.concatenate(
            (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
        )
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        surface = Line3DCollection(
            physical_xyz[edges], colors=color, linewidths=0.45, label=label
        )
    else:
        surface = Poly3DCollection(physical_xyz[faces], alpha=alpha)
        surface.set_facecolor(color)
        surface.set_edgecolor("none")
        surface.set_label(label)
    ax.add_collection3d(surface)


def _set_alignment_warning(fig, messages: list[str]) -> None:
    if messages:
        fig.text(
            0.5,
            0.012,
            "Alignment warning: " + " | ".join(messages),
            color="red",
            ha="center",
            va="bottom",
            fontsize=9,
            wrap=True,
        )


def _render_case(
    case: PatientCase,
    figure,
    patient_number: int,
    total: int,
    data=None,
    series_root: Path | None = None,
):
    figure.clear()
    grid = figure.add_gridspec(2, 2, width_ratios=(1, 1.15))
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
    ]
    surface_ax = figure.add_subplot(grid[1, 1], projection="3d")
    try:
        if data is None:
            ct_series = case.ct
            if ct_series is None:
                if series_root is None:
                    raise ValueError("CT series path is required for patient lookup")
                ct_series = _resolve_ct_series(series_root, case)
            data = _load_and_align(
                ct_series,
                (case.ground_truth, case.prediction),
                case.reference_image,
            )
        ct, gt, pred, spacing_zyx, warnings, ct_image = data
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        figure.suptitle(f"{case.patient_id} ({patient_number}/{total}) — load failed")
        figure.text(0.5, 0.012, f"Alignment warning: {exc}", color="red", ha="center")
        figure.canvas.draw_idle()
        return None

    indices, has_overlap = _best_overlap_indices(gt, pred)
    sizes = ct.shape
    planes = (
        ("Axial", 0, spacing_zyx[1] / spacing_zyx[2],
         lambda index: (ct[index, :, :], gt[index, :, :], pred[index, :, :])),
        ("Coronal", 1, spacing_zyx[0] / spacing_zyx[2],
         lambda index: (ct[:, index, :], gt[:, index, :], pred[:, index, :])),
        ("Sagittal", 2, spacing_zyx[0] / spacing_zyx[1],
         lambda index: (ct[:, :, index], gt[:, :, index], pred[:, :, index])),
    )
    for axis, (name, dimension, aspect, get_slice) in zip(axes, planes):
        image_slice, gt_slice, pred_slice = get_slice(indices[dimension])
        axis.imshow(
            image_slice, cmap="gray", vmin=-1000, vmax=400, origin="lower",
            aspect=aspect,
        )
        axis.imshow(_rgba_overlay(gt_slice, pred_slice), origin="lower", aspect=aspect)
        axis.set_title(f"{name} — slice {indices[dimension]}/{sizes[dimension] - 1}")
        axis.axis("off")

    gt_only = gt & ~pred
    prediction_only = pred & ~gt
    overlap = gt & pred
    gt_voxel_count = int(np.count_nonzero(gt))
    prediction_voxel_count = int(np.count_nonzero(pred))
    overlap_voxel_count = int(np.count_nonzero(overlap))
    total_foreground = gt_voxel_count + prediction_voxel_count
    dice = (
        2.0 * overlap_voxel_count / total_foreground
        if total_foreground
        else 1.0
    )
    _add_mask_surface(
        surface_ax,
        prediction_only,
        ct_image,
        _PREDICTION_COLOR,
        "Prediction only (transparent)",
        alpha=0.22,
    )
    _add_mask_surface(
        surface_ax,
        gt_only,
        ct_image,
        _GT_COLOR,
        "GT only (wireframe)",
        wireframe=True,
    )
    _add_mask_surface(
        surface_ax,
        overlap,
        ct_image,
        _OVERLAP_COLOR,
        "Overlap",
        alpha=0.75,
    )
    surface_ax.set_title("3D masks (GT yellow, prediction blue, overlap green)")
    surface_ax.set_xlabel("LPS X (mm)")
    surface_ax.set_ylabel("LPS Y (mm)")
    surface_ax.set_zlabel("LPS Z (mm)")
    if not has_overlap:
        warnings.append("Masks have no overlap; slices are selected by combined foreground")

    figure.suptitle(
        f"{case.patient_id} ({patient_number}/{total})\n"
        f"GT voxels={gt_voxel_count:,}  |  Prediction voxels={prediction_voxel_count:,}  |  "
        f"Overlap voxels={overlap_voxel_count:,}  |  Dice={dice:.4f}\n"
        "Space/Enter: next patient  |  q: quit  |  scroll: slices  |  1-3: plane  |  n/p: patient"
    )
    from matplotlib.patches import Patch

    figure.legend(
        handles=[
            Patch(facecolor=_GT_COLOR, label="GT only"),
            Patch(facecolor=_PREDICTION_COLOR, label="Prediction only"),
            Patch(facecolor=_OVERLAP_COLOR, label="Overlap"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=3,
        frameon=False,
    )
    _set_alignment_warning(figure, warnings)
    figure.tight_layout(rect=(0, 0.065, 1, 0.84))
    figure.canvas.draw_idle()
    return data


def _show_cases(
    cases: list[PatientCase], series_root: Path, viz_size: str = "median"
) -> None:
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=_VIZ_SIZES[viz_size])
    state = {"case": 0, "plane": 0, "data": None}

    def render() -> None:
        index = state["case"]
        data = _render_case(
            cases[index],
            figure,
            index + 1,
            len(cases),
            state["data"],
            series_root,
        )
        if data is not None:
            state["data"] = data
        figure.canvas.draw_idle()

    def on_key(event) -> None:
        if event.key in {" ", "enter", "return", "n", "right"}:
            state["case"] = (state["case"] + 1) % len(cases)
            state["data"] = None
            render()
        elif event.key in {"p", "left"}:
            state["case"] = (state["case"] - 1) % len(cases)
            state["data"] = None
            render()
        elif event.key == "q":
            plt.close(figure)
            return
        elif event.key in {"1", "2", "3"}:
            state["plane"] = int(event.key) - 1
        elif event.key in {"up", "down"}:
            dimension = state["plane"]
            image_axis = figure.axes[dimension]
            text = image_axis.get_title()
            match = re.search(r"slice \d+/(\d+)", text)
            axis_length = int(match.group(1)) + 1 if match else 1
            match = re.search(r"slice (\d+)/", text)
            current = int(match.group(1)) if match else 0
            updated = max(
                0,
                min(axis_length - 1, current + (1 if event.key == "up" else -1)),
            )
            _update_single_slice(
                figure, dimension, updated, state["data"]
            )
        figure.canvas.draw_idle()

    def on_scroll(event) -> None:
        if event.inaxes not in figure.axes[:3]:
            return
        dimension = figure.axes[:3].index(event.inaxes)
        title = event.inaxes.get_title()
        match = re.search(r"slice (\d+)/", title)
        current = int(match.group(1)) if match else 0
        _update_single_slice(
            figure, dimension, current + (1 if event.button == "up" else -1),
            state["data"],
        )

    figure.canvas.mpl_connect("key_press_event", on_key)
    figure.canvas.mpl_connect("scroll_event", on_scroll)
    render()
    plt.show()


def _update_single_slice(figure, dimension: int, index: int, data) -> None:
    if data is None:
        return
    axis = figure.axes[dimension]
    ct, gt, pred = data[:3]
    spacing = data[3]
    sizes = ct.shape
    index = max(0, min(sizes[dimension] - 1, index))
    if dimension == 0:
        image_slice, gt_slice, pred_slice = ct[index], gt[index], pred[index]
    elif dimension == 1:
        image_slice, gt_slice, pred_slice = ct[:, index, :], gt[:, index, :], pred[:, index, :]
    else:
        image_slice, gt_slice, pred_slice = ct[:, :, index], gt[:, :, index], pred[:, :, index]
    aspect = (
        spacing[1] / spacing[2]
        if dimension == 0
        else spacing[0] / spacing[2]
        if dimension == 1
        else spacing[0] / spacing[1]
    )
    axis.images[0].set_data(image_slice)
    axis.images[0].set_aspect(aspect)
    axis.images[1].set_data(_rgba_overlay(gt_slice, pred_slice))
    axis.images[1].set_aspect(aspect)
    axis.set_title(f"{('Axial', 'Coronal', 'Sagittal')[dimension]} — slice {index}/{sizes[dimension] - 1}")
    axis.figure.canvas.draw_idle()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare predicted and ground-truth NIfTI masks on CT DICOM series."
    )
    parser.add_argument("--series-path", required=True, type=Path, help="Root containing CT .dcm series")
    parser.add_argument("--gt-path", required=True, type=Path, help="Ground-truth .nii.gz file or directory")
    parser.add_argument("--mask-path", required=True, type=Path, help="Predicted .nii.gz file or directory")
    parser.add_argument(
        "--viz-size",
        choices=tuple(_VIZ_SIZES),
        default="median",
        help="Visualization window size: small (10x7), median (13x9, default), or big (16x11)",
    )
    args = parser.parse_args()

    for label, path in (
        ("CT series", args.series_path),
        ("Ground truth", args.gt_path),
        ("Predicted masks", args.mask_path),
    ):
        if not path.exists():
            parser.error(f"{label} path does not exist: {path}")

    cases, messages = _discover_cases(args.series_path, args.gt_path, args.mask_path)
    for message in messages:
        print(f"WARNING: {message}", file=sys.stderr)
    if not cases:
        raise SystemExit("No unambiguous patient cases matched across CT, GT, and predictions.")
    _show_cases(cases, args.series_path, args.viz_size)


if __name__ == "__main__":
    main()
