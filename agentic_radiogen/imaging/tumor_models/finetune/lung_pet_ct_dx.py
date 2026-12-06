"""Lung-PET-CT-Dx (TCIA) CT + PASCAL-VOC XML boxes → cached NIfTI pairs.

Expected image tree::

    Lung-PET-CT-Dx/
      Lung_Dx-A0012/
        <study>/
          <series>/*.dcm     # CT and/or PT (PT is ignored)

Annotations are a **separate** TCIA download (``Annotation Box Files``,
PASCAL VOC XML named by SOP Instance UID). Looked up under::

    <root>/Annotation*/**/*.xml
    <parent>/Lung-PET-CT-Dx-Annotation*/**/*.xml
    <parent>/Annotation*/**/*.xml

Only CT series are used. Each XML bounding box is rasterized into a
rectangular weak label on the matching CT slice (not a pixel-wise SEG).
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair
from agentic_radiogen.util.progress import log

_PATIENT_RE = re.compile(r"^Lung_Dx-[ABEG]\d+$", re.IGNORECASE)
_SKIP_LOG_NAME = "_skip_log.json"
_MIN_CT_SLICES = 1


def looks_like_lung_pet_ct_dx_root(root: Path) -> bool:
    """True for a Lung-PET-CT-Dx ``Lung_Dx-*`` patient tree."""
    if not root.is_dir() or root.name.lower() == "_finetune_cache":
        return False
    hits = sum(1 for p in root.iterdir() if p.is_dir() and _PATIENT_RE.match(p.name))
    if hits >= 1:
        return True
    for child in root.iterdir():
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "lung" in low and "pet" in low and "ct" in low and "dx" in low:
            return looks_like_lung_pet_ct_dx_root(child)
    return False


def discover_lung_pet_ct_dx_cases(
    root: Path,
    *,
    cache_dir: Path | None = None,
    max_cases: int | None = None,
    verbose: bool = True,
    annotation_root: Path | None = None,
) -> list[CasePair]:
    """Convert CT + VOC boxes into CasePair NIfTI paths (PET ignored)."""
    root = _resolve_image_root(Path(root).expanduser().resolve())
    if root is None or not looks_like_lung_pet_ct_dx_root(root):
        return []
    _require_deps()

    cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (root / "_finetune_cache").resolve()
    )
    if cache.name.lower() == "_finetune_cache" and root.name.lower() == "_finetune_cache":
        cache = root
    cache.mkdir(parents=True, exist_ok=True)

    if max_cases is None:
        raw = (os.environ.get("AGENTIC_RADIOGEN_NSCLC_MAX_CASES") or "").strip()
        if not raw:
            raw = (os.environ.get("AGENTIC_RADIOGEN_LIDC_MAX_CASES") or "").strip()
        if raw:
            try:
                max_cases = max(0, int(raw))
            except ValueError:
                max_cases = None

    xml_index = build_xml_annotation_index(
        root, annotation_root=annotation_root, verbose=verbose
    )
    if not xml_index:
        raise FileNotFoundError(
            "Lung-PET-CT-Dx has CT/PET DICOM only; tumor labels are PASCAL VOC "
            "XML bounding boxes from the separate TCIA 'Annotation Box Files' "
            "download. Place them under "
            f"{root / 'Annotation'} (or a sibling "
            "Lung-PET-CT-Dx-Annotations* / Annotation* folder). No XML found."
        )

    patients = sorted(p for p in root.iterdir() if p.is_dir() and _PATIENT_RE.match(p.name))
    if max_cases is not None:
        patients = patients[: max(0, int(max_cases))]

    prev_skips = _load_skip_log(cache)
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
                patient,
                cache=cache,
                xml_index=xml_index,
                verbose=verbose,
                force_retry=force_retry,
            )
        except Exception as exc:
            skipped += 1
            reason = _short_skip_reason(exc)
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            new_skip_log[pid] = reason
            log(f"[finetune:lung-pet-ct-dx] skip {pid}: {reason}", enabled=verbose)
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
        if verbose and (i % 10 == 0 or i == len(patients)):
            log(
                f"[finetune:lung-pet-ct-dx] progress {i}/{len(patients)}: "
                f"ok={len(cases)} (cache_hit={n_cache_hit}, newly_converted={n_new}), "
                f"skipped={skipped}",
                enabled=True,
            )

    _save_skip_log(cache, new_skip_log)
    if skip_reasons and verbose:
        summary = "; ".join(
            f"{n}× {msg}" for msg, n in sorted(skip_reasons.items(), key=lambda x: -x[1])
        )
        log(f"[finetune:lung-pet-ct-dx] skip reasons: {summary}", enabled=True)
    log(
        f"[finetune:lung-pet-ct-dx] Ready {len(cases)} labeled CT cases under {cache} "
        f"(attempted={len(patients)}, cache_hit={n_cache_hit}, "
        f"newly_converted={n_new}, skipped={skipped}). PET series ignored.",
        enabled=verbose,
    )
    return cases


def build_xml_annotation_index(
    image_root: Path,
    *,
    annotation_root: Path | None = None,
    verbose: bool = True,
) -> dict[str, Path]:
    """Map SOP Instance UID (XML stem) → XML path."""
    roots = _annotation_search_roots(image_root, annotation_root)
    index: dict[str, Path] = {}
    for base in roots:
        if verbose:
            log(
                f"[finetune:lung-pet-ct-dx] Scanning annotations under {base} …",
                enabled=True,
            )
        for xml_path in base.rglob("*.xml"):
            if not xml_path.is_file():
                continue
            uid = xml_path.stem.strip()
            if not uid or uid.lower() in {"desktop", "thumbs"}:
                continue
            index.setdefault(uid, xml_path)
    if verbose:
        log(
            f"[finetune:lung-pet-ct-dx] XML annotation index: {len(index)} files "
            f"from {len(roots)} root(s).",
            enabled=True,
        )
    return index


def _annotation_search_roots(
    image_root: Path, annotation_root: Path | None
) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path | None) -> None:
        if p is None or not p.is_dir():
            return
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key in seen:
            return
        seen.add(key)
        out.append(p)

    _add(annotation_root)
    for base in (image_root, image_root.parent, image_root.parent.parent):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            low = child.name.lower().replace(" ", "_").replace("-", "_")
            if "annot" in low or (low.startswith("lung") and "pet" in low and "xml" in low):
                _add(child)
        # Direct Annotation folder under image root.
        _add(base / "Annotation")
        _add(base / "Annotations")
    return out


def _resolve_image_root(root: Path) -> Path | None:
    if looks_like_lung_pet_ct_dx_root(root):
        if any(p.is_dir() and _PATIENT_RE.match(p.name) for p in root.iterdir()):
            return root
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            low = child.name.lower().replace(" ", "_").replace("-", "_")
            if "lung" in low and "pet" in low and "ct" in low:
                if looks_like_lung_pet_ct_dx_root(child):
                    return child
        return root
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "lung" in low and "pet" in low and "ct" in low:
            hit = _resolve_image_root(child)
            if hit is not None:
                return hit
    return None


def _require_deps() -> None:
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
            "Lung-PET-CT-Dx CT+XML → NIfTI needs: "
            + ", ".join(missing)
            + ". Install with: pip install pydicom nibabel"
        )


def _short_skip_reason(exc: BaseException) -> str:
    msg = str(exc)
    if isinstance(exc, ModuleNotFoundError) or "No module named" in msg:
        return f"missing dependency: {msg}"
    if "no xml" in msg.lower() or "no annotation" in msg.lower():
        return "no matching XML bounding boxes for CT slices"
    if "no ct" in msg.lower():
        return "no CT series (PET-only study skipped)"
    if "empty" in msg.lower() and "mask" in msg.lower():
        return "XML present but rasterized box mask is empty"
    return msg[:160]


def _ensure_patient_pair(
    patient: Path,
    *,
    cache: Path,
    xml_index: dict[str, Path],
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
            f"[finetune:lung-pet-ct-dx] retry {patient.name}: was skipped previously; "
            "re-checking CT/XML",
            enabled=verbose,
        )
    elif image_path.is_file() or label_path.is_file():
        _clear_patient_cache(out_dir)

    ct_dir, n_xml = _select_ct_series(patient, xml_index)
    if ct_dir is None:
        raise FileNotFoundError("no CT series (PET-only study skipped)")
    if n_xml <= 0:
        raise FileNotFoundError("no matching XML bounding boxes for CT slices")

    volume, spacing, sop_to_index = _load_ct_volume(ct_dir)
    mask = _rasterize_boxes(xml_index, sop_to_index, volume.shape)
    if not np.any(mask):
        raise RuntimeError("empty tumor mask from XML bounding boxes")

    out_dir.mkdir(parents=True, exist_ok=True)
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti

    _save_nifti(image_path, volume.astype(np.float32), spacing_zyx=spacing)
    _save_nifti(label_path, mask.astype(np.uint8), spacing_zyx=spacing)
    log(
        f"[finetune:lung-pet-ct-dx] convert {patient.name}: ct={ct_dir.name} "
        f"shape={volume.shape} xml_slices={n_xml} tumor_voxels={int(mask.sum())}",
        enabled=verbose,
    )
    return (
        CasePair(case_id=patient.name, image=image_path, label=label_path),
        "converted",
    )


def _select_ct_series(
    patient: Path, xml_index: dict[str, Path]
) -> tuple[Path | None, int]:
    """Pick the CT series with the most XML-matched SOP UIDs (ignore PT)."""
    best: tuple[int, int, Path] | None = None  # (n_xml, n_slices, dir)
    for series in _iter_series_dirs(patient):
        mod, sops = _peek_ct_series(series)
        if mod != "CT":
            continue
        n_xml = sum(1 for uid in sops if uid in xml_index)
        n_slices = len(sops)
        if n_slices < _MIN_CT_SLICES:
            continue
        score = (n_xml, n_slices)
        if best is None or score > (best[0], best[1]):
            best = (n_xml, n_slices, series)
    if best is None:
        return None, 0
    return best[2], best[0]


def _peek_ct_series(series_dir: Path) -> tuple[str, list[str]]:
    """Return (modality, ordered SOP UIDs) for a series. PT → ignored."""
    import pydicom

    files = _dicom_files(series_dir)
    if not files:
        return "", []
    try:
        first = pydicom.dcmread(
            str(files[0]),
            stop_before_pixels=True,
            force=True,
            specific_tags=["Modality"],
        )
        mod = str(getattr(first, "Modality", "") or "").upper()
    except Exception:
        return "", []
    if mod in {"PT", "PET"}:
        return "PT", []
    if mod and mod != "CT":
        return mod, []
    sops: list[str] = []
    for path in files:
        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True,
                specific_tags=["Modality", "SOPInstanceUID"],
            )
        except Exception:
            continue
        m = str(getattr(ds, "Modality", "") or "").upper()
        if m in {"PT", "PET"}:
            return "PT", []
        uid = str(getattr(ds, "SOPInstanceUID", "") or "").strip()
        if uid:
            sops.append(uid)
    return "CT", sops


def _load_ct_volume(
    series_dir: Path,
) -> tuple[np.ndarray, tuple[float, float, float], dict[str, int]]:
    import pydicom

    files = _dicom_files(series_dir)
    slices = []
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        mod = str(getattr(ds, "Modality", "CT") or "CT").upper()
        if mod != "CT":
            continue
        slices.append(ds)
    if not slices:
        raise ValueError(f"no readable CT slices in {series_dir}")

    by_z: dict[float, object] = {}
    for ds in slices:
        try:
            z = round(float(ds.ImagePositionPatient[2]), 2)
        except Exception:
            z = float(getattr(ds, "InstanceNumber", len(by_z)))
        by_z[z] = ds
    ordered = [
        item
        for _, item in sorted(
            by_z.items(),
            key=lambda t: _z_of(t[1]),
        )
    ]
    arrays = []
    sop_to_index: dict[str, int] = {}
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
    volume = np.stack(arrays, axis=0)
    from agentic_radiogen.imaging.dicom_io import _estimate_spacing_zyx

    spacing = _estimate_spacing_zyx(ordered[: len(arrays)])
    return volume, spacing, sop_to_index


def _rasterize_boxes(
    xml_index: dict[str, Path],
    sop_to_index: dict[str, int],
    shape_zyx: tuple[int, ...],
) -> np.ndarray:
    mask = np.zeros(shape_zyx, dtype=np.uint8)
    _, hy, hx = shape_zyx
    for sop, z in sop_to_index.items():
        xml_path = xml_index.get(sop)
        if xml_path is None:
            continue
        boxes = _parse_voc_boxes(xml_path)
        if not boxes:
            continue
        if not (0 <= int(z) < shape_zyx[0]):
            continue
        for xmin, ymin, xmax, ymax in boxes:
            x0 = max(0, min(hx, int(xmin)))
            x1 = max(0, min(hx, int(xmax)))
            y0 = max(0, min(hy, int(ymin)))
            y1 = max(0, min(hy, int(ymax)))
            if x1 <= x0 or y1 <= y0:
                continue
            mask[int(z), y0:y1, x0:x1] = 1
    return mask


def _parse_voc_boxes(xml_path: Path) -> list[tuple[int, int, int, int]]:
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = int(float(bnd.findtext("xmin", "0")))
            ymin = int(float(bnd.findtext("ymin", "0")))
            xmax = int(float(bnd.findtext("xmax", "0")))
            ymax = int(float(bnd.findtext("ymax", "0")))
        except Exception:
            continue
        if xmin <= 0 and xmax <= 0:
            continue
        if xmin == xmax or ymin == ymax:
            continue
        if xmax < xmin:
            xmin, xmax = xmax, xmin
        if ymax < ymin:
            ymin, ymax = ymax, ymin
        boxes.append((xmin, ymin, xmax, ymax))
    return boxes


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
                _add(series)
        else:
            _add(study)
    return out


def _dicom_files(folder: Path) -> list[Path]:
    try:
        names = sorted(
            entry.name
            for entry in os.scandir(folder)
            if entry.is_file(follow_symlinks=False) and _is_dicom_name(Path(entry.name))
        )
    except OSError:
        return []
    return [folder / n for n in names]


def _is_dicom_name(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(
        (".xml", ".txt", ".json", ".nii", ".gz", ".png", ".jpg", ".csv", ".log", ".filepart")
    ):
        return False
    return (
        name.endswith(".dcm")
        or name.endswith(".dicom")
        or path.suffix == ""
        or bool(re.match(r"^\d+-\d+", name))
    )


def _z_of(ds) -> float:  # type: ignore[no-untyped-def]
    try:
        return float(ds.ImagePositionPatient[2])
    except Exception:
        try:
            return float(ds.InstanceNumber)
        except Exception:
            return 0.0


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
