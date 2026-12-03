"""NSCLC-Radiogenomics (TCIA) DICOM CT + DICOM-SEG → cached NIfTI pairs.

Expected tree (NBIA / Version-4 layout)::

    NSCLC Radiogenomics/
      R01-001/
        <study>/
          <series>/*.dcm          # CT / PT / SEG
      R01-002/
        ...

Only ~144/211 subjects ship a SEG. This module pairs each SEG with its
referenced CT series (via ``ReferencedSeriesSequence``), rasterizes the tumor
mask, and writes::

    <cache>/<case_id>/image.nii.gz
    <cache>/<case_id>/label.nii.gz
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair
from agentic_radiogen.util.progress import log

_PATIENT_RE = re.compile(r"^(R01|AMC)-[0-9A-Za-z]+$", re.IGNORECASE)
_MIN_CT_SLICES = 8
_SKIP_LOG_NAME = "_skip_log.json"


def looks_like_nsclc_root(root: Path) -> bool:
    """True for an NSCLC-Radiogenomics patient tree (not a NIfTI cache)."""
    if not root.is_dir():
        return False
    if root.name.lower() == "_finetune_cache":
        return False
    if (root / _SKIP_LOG_NAME).is_file() and _cache_looks_nifti_only(root):
        return False
    hits = sum(
        1 for p in root.iterdir() if p.is_dir() and _PATIENT_RE.match(p.name)
    )
    if hits >= 2:
        return True
    # Nested ``NSCLC Radiogenomics`` / ``NSCLC_Radiogenomics`` folder.
    for child in root.iterdir() if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and "radiogenomic" in low:
            return looks_like_nsclc_root(child)
    return False


def _cache_looks_nifti_only(root: Path) -> bool:
    checked = 0
    nifti = 0
    for child in root.iterdir():
        if not child.is_dir() or not _PATIENT_RE.match(child.name):
            continue
        checked += 1
        if (child / "image.nii.gz").is_file() or (child / "label.nii.gz").is_file():
            nifti += 1
        if checked >= 5:
            break
    return checked > 0 and nifti == checked


def discover_nsclc_cases(
    root: Path,
    *,
    cache_dir: Path | None = None,
    max_cases: int | None = None,
    verbose: bool = True,
) -> list[CasePair]:
    """Convert / reuse NSCLC CT+SEG into CasePair NIfTI paths."""
    root = _resolve_nsclc_dicom_root(Path(root).expanduser().resolve())
    if root is None or not looks_like_nsclc_root(root):
        return []
    _require_dicom_deps()

    cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (root / "_finetune_cache").resolve()
    )
    if cache.name.lower() == "_finetune_cache" and root.name.lower() == "_finetune_cache":
        cache = root
    cache.mkdir(parents=True, exist_ok=True)

    prev_skips = _load_skip_log(cache)
    if prev_skips and verbose:
        log(
            f"[finetune:nsclc] Re-checking {len(prev_skips)} patient(s) skipped "
            "in a previous run.",
            enabled=True,
        )

    patients = sorted(
        p for p in root.iterdir() if p.is_dir() and _PATIENT_RE.match(p.name)
    )
    if max_cases is not None:
        patients = patients[: max(0, int(max_cases))]

    cases: list[CasePair] = []
    n_cache_hit = 0
    n_new = 0
    skipped = 0
    skip_reasons: dict[str, int] = {}
    new_skip_log: dict[str, str] = {}

    for i, patient in enumerate(patients, start=1):
        pid = patient.name
        force_retry = pid in prev_skips or pid.upper() in {k.upper() for k in prev_skips}
        try:
            pair, status = _ensure_patient_pair(
                patient, cache=cache, verbose=verbose, force_retry=force_retry
            )
        except Exception as exc:
            skipped += 1
            reason = _short_skip_reason(exc)
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            new_skip_log[pid] = reason
            log(f"[finetune:nsclc] skip {pid}: {reason}", enabled=verbose)
            continue
        if pair is None:
            skipped += 1
            new_skip_log[pid] = "unknown"
            continue
        cases.append(pair)
        if status == "cache_hit":
            n_cache_hit += 1
        else:
            n_new += 1
        if verbose and (i % 25 == 0 or i == len(patients)):
            log(
                f"[finetune:nsclc] progress {i}/{len(patients)}: "
                f"ok={len(cases)} (cache_hit={n_cache_hit}, newly_converted={n_new}), "
                f"skipped={skipped}",
                enabled=True,
            )

    _save_skip_log(cache, new_skip_log)
    if skip_reasons and verbose:
        summary = "; ".join(
            f"{n}× {msg}" for msg, n in sorted(skip_reasons.items(), key=lambda x: -x[1])
        )
        log(f"[finetune:nsclc] skip reasons: {summary}", enabled=True)
    log(
        f"[finetune:nsclc] Ready {len(cases)} labeled cases under {cache} "
        f"(attempted={len(patients)}, cache_hit={n_cache_hit}, "
        f"newly_converted={n_new}, skipped={skipped}). "
        "Source DICOM trees are read-only; only _finetune_cache/ is written.",
        enabled=verbose,
    )
    return cases


def _resolve_nsclc_dicom_root(root: Path) -> Path | None:
    if looks_like_nsclc_root(root):
        # Prefer nested collection folder when present.
        for child in sorted(root.iterdir()) if root.is_dir() else []:
            if not child.is_dir():
                continue
            low = child.name.lower().replace(" ", "_").replace("-", "_")
            if "nsclc" in low and "radiogenomic" in low and looks_like_nsclc_root(child):
                return child
        if any(p.is_dir() and _PATIENT_RE.match(p.name) for p in root.iterdir()):
            return root
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and ("radiogenomic" in low or "radiomics" in low):
            hit = _resolve_nsclc_dicom_root(child)
            if hit is not None:
                return hit
    return root if looks_like_nsclc_root(root) else None


def _require_dicom_deps() -> None:
    missing: list[str] = []
    try:
        import pydicom  # noqa: F401
    except ImportError:
        missing.append("pydicom")
    try:
        import nibabel  # noqa: F401
    except ImportError:
        try:
            import SimpleITK  # noqa: F401
        except ImportError:
            missing.append("nibabel or SimpleITK")
    if missing:
        raise ModuleNotFoundError(
            "NSCLC DICOM CT+SEG → NIfTI conversion needs: "
            + ", ".join(missing)
            + ". Install with: pip install pydicom nibabel"
        )


def _short_skip_reason(exc: BaseException) -> str:
    msg = str(exc)
    if isinstance(exc, ModuleNotFoundError) or "No module named" in msg:
        return f"missing dependency: {msg}"
    if "no SEG" in msg.lower() or "no dicom-seg" in msg.lower():
        return "no DICOM-SEG annotation for this patient"
    if "no CT" in msg.lower() or "could not pair" in msg.lower():
        return "SEG present but could not pair to a CT series"
    if "empty" in msg.lower() and "mask" in msg.lower():
        return "SEG present but rasterized tumor mask is empty"
    if "too few" in msg.lower():
        return "incomplete CT (too few slices)"
    return msg[:160]


def _ensure_patient_pair(
    patient: Path,
    *,
    cache: Path,
    verbose: bool,
    force_retry: bool = False,
) -> tuple[CasePair | None, str]:
    out_dir = cache / patient.name
    image_path = out_dir / "image.nii.gz"
    label_path = out_dir / "label.nii.gz"

    if image_path.is_file() and label_path.is_file() and _label_nonempty(label_path):
        return (
            CasePair(case_id=patient.name, image=image_path, label=label_path),
            "cache_hit",
        )

    if force_retry:
        log(
            f"[finetune:nsclc] retry {patient.name}: was skipped previously; "
            "re-checking CT/SEG",
            enabled=verbose,
        )
    elif image_path.is_file() or label_path.is_file():
        _clear_patient_cache(out_dir)

    ct_dir, seg_path = _select_ct_and_seg(patient)
    if seg_path is None:
        raise FileNotFoundError("no DICOM-SEG annotation for this patient")
    if ct_dir is None:
        raise FileNotFoundError("SEG present but could not pair to a CT series")

    volume, spacing, geometry = _load_ct_for_seg(ct_dir, seg_path)
    mask = _rasterize_dicom_seg(seg_path, volume.shape, geometry)
    if not np.any(mask):
        raise RuntimeError(f"empty tumor mask from {seg_path.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti

    _save_nifti(image_path, volume.astype(np.float32), spacing_zyx=spacing)
    _save_nifti(label_path, mask.astype(np.uint8), spacing_zyx=spacing)
    log(
        f"[finetune:nsclc] convert {patient.name}: ct={ct_dir.name} "
        f"seg={seg_path.name} shape={volume.shape} tumor_voxels={int(mask.sum())}",
        enabled=verbose,
    )
    return (
        CasePair(case_id=patient.name, image=image_path, label=label_path),
        "converted",
    )


def _select_ct_and_seg(patient: Path) -> tuple[Path | None, Path | None]:
    series_dirs = _iter_series_dirs(patient)
    by_uid: dict[str, Path] = {}
    segs: list[tuple[Path, str]] = []  # (seg_file, referenced_ct_uid)
    ct_dirs: list[Path] = []

    for series in series_dirs:
        mod, series_uid, first_dcm = _peek_series(series)
        if series_uid:
            by_uid[series_uid] = series
        if mod == "SEG" and first_dcm is not None:
            ref = _referenced_ct_series_uid(first_dcm)
            segs.append((first_dcm, ref or ""))
        elif mod == "CT":
            ct_dirs.append(series)

    if not segs:
        return None, None

    # Prefer a SEG that references a CT we have on disk.
    for seg_path, ref_uid in segs:
        if ref_uid and ref_uid in by_uid:
            return by_uid[ref_uid], seg_path
        # Folder name often contains the Series UID.
        if ref_uid:
            for series in series_dirs:
                if ref_uid in series.name:
                    return series, seg_path

    # Fallback: first SEG + largest CT series under the patient.
    seg_path = segs[0][0]
    if not ct_dirs:
        return None, seg_path
    ct_dirs.sort(key=lambda d: _count_dicom(d), reverse=True)
    return ct_dirs[0], seg_path


def _iter_series_dirs(patient: Path) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)

    for study in sorted(p for p in patient.iterdir() if p.is_dir()):
        children = [p for p in study.iterdir() if p.is_dir()]
        if children:
            for series in sorted(children):
                grand = [p for p in series.iterdir() if p.is_dir()]
                if grand and _count_dicom(series) < 1:
                    for g in sorted(grand):
                        _add(g)
                else:
                    _add(series)
        else:
            _add(study)
    return out


def _count_dicom(folder: Path) -> int:
    try:
        return sum(1 for p in folder.iterdir() if p.is_file() and _is_dicom_name(p))
    except OSError:
        return 0


def _is_dicom_name(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith((".xml", ".txt", ".json", ".nii", ".gz", ".png", ".jpg", ".csv")):
        return False
    return (
        name.endswith(".dcm")
        or name.endswith(".dicom")
        or path.suffix == ""
        or bool(re.match(r"^\d+-\d+", name))
    )


def _peek_series(series_dir: Path) -> tuple[str, str, Path | None]:
    """Return (modality, series_uid, first_dicom_path)."""
    import pydicom

    files = [p for p in series_dir.iterdir() if p.is_file() and _is_dicom_name(p)]
    if not files:
        return "", "", None
    # Prefer a small series read for SEG (often 1 file).
    files = sorted(files, key=lambda p: p.name)[:3]
    for path in files:
        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True,
                specific_tags=["Modality", "SeriesInstanceUID"],
            )
        except Exception:
            continue
        mod = str(getattr(ds, "Modality", "") or "").upper()
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        return mod, uid, path
    return "", "", files[0] if files else None


def _referenced_ct_series_uid(seg_path: Path) -> str | None:
    import pydicom

    try:
        ds = pydicom.dcmread(str(seg_path), stop_before_pixels=True, force=True)
    except Exception:
        return None
    refs = getattr(ds, "ReferencedSeriesSequence", None)
    if not refs:
        return None
    try:
        return str(refs[0].SeriesInstanceUID)
    except Exception:
        return None


def _referenced_sop_uids(seg_path: Path) -> set[str]:
    import pydicom

    try:
        ds = pydicom.dcmread(str(seg_path), stop_before_pixels=True, force=True)
    except Exception:
        return set()
    out: set[str] = set()
    refs = getattr(ds, "ReferencedSeriesSequence", None) or []
    for series in refs:
        for inst in getattr(series, "ReferencedInstanceSequence", []) or []:
            uid = str(getattr(inst, "ReferencedSOPInstanceUID", "") or "")
            if uid:
                out.add(uid)
    return out


def _load_ct_for_seg(
    series_dir: Path, seg_path: Path
) -> tuple[np.ndarray, tuple[float, float, float], dict]:
    import pydicom
    from collections import Counter

    ref_sops = _referenced_sop_uids(seg_path)
    files = [p for p in series_dir.iterdir() if p.is_file() and _is_dicom_name(p)]
    slices = []
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        mod = str(getattr(ds, "Modality", "CT") or "CT").upper()
        if mod not in {"CT", "DX"}:
            continue
        slices.append(ds)
    if len(slices) < _MIN_CT_SLICES:
        raise ValueError(f"too few CT slices in {series_dir} ({len(slices)})")

    # Prefer the acquisition referenced by the SEG when slices overlap in z.
    acq_counter: Counter = Counter()
    for ds in slices:
        sop = str(getattr(ds, "SOPInstanceUID", "") or "")
        if sop in ref_sops:
            acq_counter[ds.get("AcquisitionNumber")] += 1
    preferred_acq = acq_counter.most_common(1)[0][0] if acq_counter else None

    by_z: dict[float, tuple] = {}
    for ds in slices:
        try:
            z = round(float(ds.ImagePositionPatient[2]), 2)
        except Exception:
            z = float(getattr(ds, "InstanceNumber", len(by_z)))
        sop = str(getattr(ds, "SOPInstanceUID", "") or "")
        priority = (sop in ref_sops, ds.get("AcquisitionNumber") == preferred_acq)
        if z not in by_z or priority > by_z[z][0]:
            by_z[z] = (priority, ds)
    ordered = [item[1] for item in sorted(by_z.values(), key=lambda t: _z_of(t[1]))]
    if len(ordered) < _MIN_CT_SLICES:
        raise ValueError(f"too few unique-z CT slices in {series_dir}")

    arrays = []
    sop_to_index: dict[str, int] = {}
    z_positions: list[float] = []
    for ds in ordered:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        if arr.ndim != 2:
            continue
        idx = len(arrays)
        arrays.append(arr * slope + intercept)
        sop = str(getattr(ds, "SOPInstanceUID", "") or "")
        if sop:
            sop_to_index[sop] = idx
        try:
            z_positions.append(float(ds.ImagePositionPatient[2]))
        except Exception:
            z_positions.append(float(idx))
    volume = np.stack(arrays, axis=0)
    from agentic_radiogen.imaging.dicom_io import _estimate_spacing_zyx

    spacing = _estimate_spacing_zyx(ordered[: len(arrays)])
    try:
        orientation = np.round(
            [float(v) for v in ordered[0].ImageOrientationPatient]
        ).astype(int)
    except Exception:
        orientation = np.array([1, 0, 0, 0, 1, 0], dtype=int)
    geometry = {
        "sop_uids": sop_to_index,
        "z_positions": np.asarray(z_positions, dtype=float),
        "orientation": orientation,
    }
    return volume, spacing, geometry


def _z_of(ds) -> float:  # type: ignore[no-untyped-def]
    try:
        return float(ds.ImagePositionPatient[2])
    except Exception:
        try:
            return float(ds.InstanceNumber)
        except Exception:
            return 0.0


def _rasterize_dicom_seg(
    seg_path: Path, shape_zyx: tuple[int, ...], geometry: dict
) -> np.ndarray:
    """Convert DICOM-SEG frames into a binary mask aligned to the CT volume."""
    import pydicom

    seg = pydicom.dcmread(str(seg_path), force=True)
    frames = np.asarray(seg.pixel_array)
    if frames.ndim == 2:
        frames = frames[None]
    mask = np.zeros(shape_zyx, dtype=np.uint8)

    flip_axes: list[int] = []
    try:
        seg_orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[
            0
        ].ImageOrientationPatient
        seg_orientation = np.round([float(v) for v in seg_orientation]).astype(int)
        orientation = geometry["orientation"]
        if np.any(seg_orientation[3:] != orientation[3:]):
            flip_axes.append(0)
        if np.any(seg_orientation[:3] != orientation[:3]):
            flip_axes.append(1)
    except Exception:
        flip_axes = []

    z_positions = np.asarray(geometry["z_positions"], dtype=float)
    sop_to_index: dict[str, int] = geometry["sop_uids"]
    tolerance = (
        float(np.diff(z_positions).min() / 2.0) if z_positions.size > 1 else 1.0
    )
    per_frame = getattr(seg, "PerFrameFunctionalGroupsSequence", None) or []

    for frame, frame_group in zip(frames, per_frame):
        frame_mask = np.asarray(frame).astype(bool)
        z: int | None = None
        try:
            derivation = frame_group.get("DerivationImageSequence", [])
            if derivation and derivation[0].get("SourceImageSequence"):
                src = derivation[0].SourceImageSequence[0]
                z = sop_to_index.get(str(src.ReferencedSOPInstanceUID))
        except Exception:
            z = None
        if z is None:
            try:
                frame_z = float(
                    frame_group.PlanePositionSequence[0].ImagePositionPatient[2]
                )
                z = int(np.argmin(np.abs(z_positions - frame_z)))
                if abs(float(z_positions[z]) - frame_z) > tolerance:
                    continue
            except Exception:
                continue
        if z is None or not (0 <= int(z) < shape_zyx[0]):
            continue
        if flip_axes:
            frame_mask = np.flip(frame_mask, axis=flip_axes)
        # In-plane size mismatch: center-crop / pad.
        fm = np.asarray(frame_mask, dtype=bool)
        hz, hy, hx = shape_zyx
        if fm.shape != (hy, hx):
            fm = _fit_frame_to_slice(fm, (hy, hx))
        mask[int(z)] |= fm.astype(np.uint8)
    return mask


def _fit_frame_to_slice(frame: np.ndarray, shape_yx: tuple[int, int]) -> np.ndarray:
    hy, hx = shape_yx
    out = np.zeros(shape_yx, dtype=bool)
    fy, fx = frame.shape[:2]
    y0 = max(0, (hy - fy) // 2)
    x0 = max(0, (hx - fx) // 2)
    y1 = min(hy, y0 + fy)
    x1 = min(hx, x0 + fx)
    fy1 = y1 - y0
    fx1 = x1 - x0
    out[y0:y1, x0:x1] = frame[:fy1, :fx1]
    return out


def _label_nonempty(label_path: Path) -> bool:
    try:
        import nibabel as nib

        arr = np.asanyarray(nib.load(str(label_path)).dataobj)
        return bool(np.any(arr > 0))
    except Exception:
        try:
            return label_path.stat().st_size > 200
        except OSError:
            return False


def _clear_patient_cache(out_dir: Path) -> None:
    if not out_dir.exists():
        return
    for name in ("image.nii.gz", "label.nii.gz", "image.nii", "label.nii"):
        p = out_dir / name
        try:
            p.unlink(missing_ok=True)  # type: ignore[call-arg]
        except TypeError:
            if p.is_file():
                p.unlink()
        except OSError:
            pass
    try:
        if out_dir.is_dir() and not any(out_dir.iterdir()):
            out_dir.rmdir()
    except OSError:
        pass


def _load_skip_log(cache: Path) -> dict[str, str]:
    path = cache / _SKIP_LOG_NAME
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if k}


def _save_skip_log(cache: Path, skips: dict[str, str]) -> None:
    path = cache / _SKIP_LOG_NAME
    path.write_text(json.dumps(skips, indent=2, sort_keys=True), encoding="utf-8")


def _max_cases_env() -> int | None:
    raw = (os.environ.get("AGENTIC_RADIOGEN_NSCLC_MAX_CASES") or "").strip()
    if not raw:
        raw = (os.environ.get("AGENTIC_RADIOGEN_LIDC_MAX_CASES") or "").strip()
    if not raw:
        return None
    try:
        return max(0, int(raw))
    except ValueError:
        return None
