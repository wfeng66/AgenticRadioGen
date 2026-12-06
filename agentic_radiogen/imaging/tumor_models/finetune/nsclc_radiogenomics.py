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
# No minimum slice count: keep every SEG-paired CT (user request). Even a
# handful of slices is better than dropping the labeled case.
_MIN_CT_SLICES = 1
_SKIP_LOG_NAME = "_skip_log.json"


def looks_like_nsclc_root(
    root: Path, *, patient_re: re.Pattern[str] | None = None
) -> bool:
    """True for an NSCLC-Radiogenomics patient tree (not a NIfTI cache)."""
    pat = patient_re or _PATIENT_RE
    if not root.is_dir():
        return False
    if root.name.lower() == "_finetune_cache":
        return False
    if (root / _SKIP_LOG_NAME).is_file() and _cache_looks_nifti_only(
        root, patient_re=pat
    ):
        return False
    hits = sum(1 for p in root.iterdir() if p.is_dir() and pat.match(p.name))
    if hits >= 2:
        return True
    # Nested ``NSCLC Radiogenomics`` / ``NSCLC_Radiogenomics`` folder.
    for child in root.iterdir() if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and "radiogenomic" in low:
            return looks_like_nsclc_root(child, patient_re=pat)
    return False


def _cache_looks_nifti_only(
    root: Path, *, patient_re: re.Pattern[str] | None = None
) -> bool:
    pat = patient_re or _PATIENT_RE
    checked = 0
    nifti = 0
    for child in root.iterdir():
        if not child.is_dir() or not pat.match(child.name):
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
    patient_re: re.Pattern[str] | None = None,
    log_tag: str = "nsclc",
    keep_tumor_segments_only: bool = False,
) -> list[CasePair]:
    """Convert / reuse NSCLC CT+SEG into CasePair NIfTI paths.

    Parameters
    ----------
    patient_re:
        Override patient-folder regex (default ``R01|AMC-*``). NSCLC-Radiomics
        passes ``LUNG1-*``.
    keep_tumor_segments_only:
        When True, keep only Neoplasm/GTV/tumor SEG frames (needed for
        NSCLC-Radiomics multi-organ SEG objects).
    """
    pat = patient_re or _PATIENT_RE
    root = _resolve_nsclc_dicom_root(
        Path(root).expanduser().resolve(), patient_re=pat
    )
    if root is None or not looks_like_nsclc_root(root, patient_re=pat):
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

    if max_cases is None:
        max_cases = _max_cases_env()

    prev_skips = _load_skip_log(cache)
    if prev_skips and verbose:
        log(
            f"[finetune:{log_tag}] Re-checking {len(prev_skips)} patient(s) skipped "
            "in a previous run.",
            enabled=True,
        )

    # Global SEG index (NBIA metadata.csv + folder-name heuristics). Only ~144/211
    # subjects have DICOM-SEG; AMC-* often have CT/PET only (AIM ≠ pixel mask).
    seg_index = build_seg_index(root, verbose=verbose, patient_re=pat, log_tag=log_tag)

    patients = sorted(
        p for p in root.iterdir() if p.is_dir() and pat.match(p.name)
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
                patient,
                cache=cache,
                verbose=verbose,
                force_retry=force_retry,
                seg_entries=seg_index.get(pid.upper(), []),
                log_tag=log_tag,
                keep_tumor_segments_only=keep_tumor_segments_only,
            )
        except Exception as exc:
            skipped += 1
            reason = _short_skip_reason(exc)
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            new_skip_log[pid] = reason
            log(f"[finetune:{log_tag}] skip {pid}: {reason}", enabled=verbose)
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
                f"[finetune:{log_tag}] progress {i}/{len(patients)}: "
                f"ok={len(cases)} (cache_hit={n_cache_hit}, newly_converted={n_new}), "
                f"skipped={skipped}",
                enabled=True,
            )

    _save_skip_log(cache, new_skip_log)
    if skip_reasons and verbose:
        summary = "; ".join(
            f"{n}× {msg}" for msg, n in sorted(skip_reasons.items(), key=lambda x: -x[1])
        )
        log(f"[finetune:{log_tag}] skip reasons: {summary}", enabled=True)
    log(
        f"[finetune:{log_tag}] Ready {len(cases)} labeled cases under {cache} "
        f"(attempted={len(patients)}, cache_hit={n_cache_hit}, "
        f"newly_converted={n_new}, skipped={skipped}). "
        "Source DICOM trees are read-only; only _finetune_cache/ is written.",
        enabled=verbose,
    )
    return cases


def _resolve_nsclc_dicom_root(
    root: Path, *, patient_re: re.Pattern[str] | None = None
) -> Path | None:
    pat = patient_re or _PATIENT_RE
    if looks_like_nsclc_root(root, patient_re=pat):
        # Prefer nested collection folder when present.
        for child in sorted(root.iterdir()) if root.is_dir() else []:
            if not child.is_dir():
                continue
            low = child.name.lower().replace(" ", "_").replace("-", "_")
            if (
                "nsclc" in low
                and "radiogenomic" in low
                and looks_like_nsclc_root(child, patient_re=pat)
            ):
                return child
            if (
                "nsclc" in low
                and "radiomics" in low
                and looks_like_nsclc_root(child, patient_re=pat)
            ):
                return child
        if any(p.is_dir() and pat.match(p.name) for p in root.iterdir()):
            return root
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and ("radiogenomic" in low or "radiomics" in low):
            hit = _resolve_nsclc_dicom_root(child, patient_re=pat)
            if hit is not None:
                return hit
    return root if looks_like_nsclc_root(root, patient_re=pat) else None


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
    return msg[:160]


def _ensure_patient_pair(
    patient: Path,
    *,
    cache: Path,
    verbose: bool,
    force_retry: bool = False,
    seg_entries: list[dict] | None = None,
    log_tag: str = "nsclc",
    keep_tumor_segments_only: bool = False,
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
            f"[finetune:{log_tag}] retry {patient.name}: was skipped previously; "
            "re-checking CT/SEG",
            enabled=verbose,
        )
    elif image_path.is_file() or label_path.is_file():
        _clear_patient_cache(out_dir)

    ct_dir, seg_path = _select_ct_and_seg(patient, seg_entries=seg_entries or [])
    if seg_path is None:
        raise FileNotFoundError(
            "no DICOM-SEG annotation for this patient "
            "(AIM semantic XML is not a pixel mask; only ~144/211 subjects have SEG)"
        )
    if ct_dir is None:
        raise FileNotFoundError("SEG present but could not pair to a CT series")

    volume, spacing, geometry = _load_ct_for_seg(ct_dir, seg_path)
    keep_segs = (
        _tumor_segment_numbers(seg_path) if keep_tumor_segments_only else None
    )
    mask = _rasterize_dicom_seg(
        seg_path, volume.shape, geometry, keep_segment_numbers=keep_segs
    )
    if not np.any(mask):
        raise RuntimeError(f"empty tumor mask from {seg_path.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti

    _save_nifti(image_path, volume.astype(np.float32), spacing_zyx=spacing)
    _save_nifti(label_path, mask.astype(np.uint8), spacing_zyx=spacing)
    log(
        f"[finetune:{log_tag}] convert {patient.name}: ct={ct_dir.name} "
        f"seg={seg_path.name} shape={volume.shape} tumor_voxels={int(mask.sum())}"
        + (f" segments={sorted(keep_segs)}" if keep_segs else ""),
        enabled=verbose,
    )
    return (
        CasePair(case_id=patient.name, image=image_path, label=label_path),
        "converted",
    )


def build_seg_index(
    root: Path,
    *,
    verbose: bool = True,
    patient_re: re.Pattern[str] | None = None,
    log_tag: str = "nsclc",
) -> dict[str, list[dict]]:
    """Map PATIENT_ID → [{series_uid, series_dir, source}, ...].

    Sources (in order):
    1. NBIA ``metadata.csv`` / similar (Modality=SEG) under root or parents
    2. Series folders whose names look like SEG / Segmentation
    """
    pat = patient_re or _PATIENT_RE
    index: dict[str, list[dict]] = {}
    if verbose:
        log(
            f"[finetune:{log_tag}] Building SEG index under {root} "
            "(metadata.csv + SEG folder names)…",
            enabled=True,
        )
    uid_map = _build_series_uid_path_map(root, patient_re=pat)
    csv_hits = 0
    for csv_path in _annotation_csv_candidates(root):
        n = _index_seg_from_metadata_csv(csv_path, uid_map, index)
        csv_hits += n
        if n and verbose:
            log(
                f"[finetune:{log_tag}] Indexed {n} SEG series from {csv_path}",
                enabled=True,
            )

    folder_hits = _index_seg_from_folder_names(root, index, patient_re=pat)
    if verbose:
        n_subj = len(index)
        n_seg = sum(len(v) for v in index.values())
        log(
            f"[finetune:{log_tag}] SEG index: {n_seg} series / {n_subj} subjects "
            f"(csv_rows={csv_hits}, folder_hits={folder_hits}). "
            "Subjects without SEG will be skipped.",
            enabled=True,
        )
        if n_subj == 0:
            log(
                f"[finetune:{log_tag}] WARNING: no SEG series found. Check that the "
                "NBIA download includes Modality=SEG and/or that metadata.csv "
                "sits next to the collection folder.",
                enabled=True,
            )
    return index


def _build_series_uid_path_map(
    root: Path, *, patient_re: re.Pattern[str] | None = None
) -> dict[str, Path]:
    """One-pass map of SeriesInstanceUID-ish folder names → series directory."""
    pat = patient_re or _PATIENT_RE
    out: dict[str, Path] = {}
    for patient in root.iterdir():
        if not patient.is_dir() or not pat.match(patient.name):
            continue
        for series in _iter_series_dirs(patient):
            # Exact folder name may be the UID.
            out.setdefault(series.name, series)
            for tok in re.findall(r"1(?:\.\d+){3,}", series.name):
                out.setdefault(tok, series)
    return out


def _annotation_csv_candidates(root: Path) -> list[Path]:
    """NBIA drops metadata next to or above the collection folder."""
    out: list[Path] = []
    seen: set[str] = set()
    search = [root, root.parent, root.parent.parent]
    for base in search:
        if not base.is_dir():
            continue
        for pat in (
            "metadata.csv",
            "Metadata.csv",
            "*metadata*.csv",
            "*seg*series*.csv",
            "*SEG*.csv",
        ):
            for p in base.glob(pat):
                if not p.is_file():
                    continue
                key = str(p.resolve())
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
    return out


def _index_seg_from_metadata_csv(
    csv_path: Path, uid_map: dict[str, Path], index: dict[str, list[dict]]
) -> int:
    import csv

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return 0
            fields = {h.lower().strip(): h for h in reader.fieldnames if h}
            subj_k = fields.get("subject id") or fields.get("subjectid")
            mod_k = fields.get("modality")
            uid_k = (
                fields.get("series uid")
                or fields.get("seriesuid")
                or fields.get("series instance uid")
            )
            if not (subj_k and mod_k and uid_k):
                return 0
            n = 0
            for row in reader:
                mod = str(row.get(mod_k, "") or "").strip().upper()
                if mod != "SEG":
                    continue
                sid = str(row.get(subj_k, "") or "").strip()
                uid = str(row.get(uid_k, "") or "").strip()
                if not sid or not uid:
                    continue
                series_dir = uid_map.get(uid)
                if series_dir is None:
                    # Partial UID match in folder names.
                    for k, p in uid_map.items():
                        if uid in k or k in uid:
                            series_dir = p
                            break
                entry = {
                    "series_uid": uid,
                    "series_dir": series_dir,
                    "source": f"csv:{csv_path.name}",
                }
                index.setdefault(sid.upper(), []).append(entry)
                n += 1
            return n
    except Exception:
        return 0


def _index_seg_from_folder_names(
    root: Path,
    index: dict[str, list[dict]],
    *,
    patient_re: re.Pattern[str] | None = None,
) -> int:
    pat = patient_re or _PATIENT_RE
    hits = 0
    for patient in root.iterdir():
        if not patient.is_dir() or not pat.match(patient.name):
            continue
        pid = patient.name.upper()
        for series in _iter_series_dirs(patient):
            if not _folder_looks_like_seg(series):
                continue
            # Avoid duplicates if CSV already listed this folder.
            existing = index.get(pid, [])
            if any(e.get("series_dir") == series for e in existing):
                continue
            uid = series.name  # best-effort; may contain Series UID
            index.setdefault(pid, []).append(
                {
                    "series_uid": uid,
                    "series_dir": series,
                    "source": "folder_name",
                }
            )
            hits += 1
    return hits


def _folder_looks_like_seg(series_dir: Path) -> bool:
    n = series_dir.name.lower()
    if "segmentation" in n:
        return True
    # Match SEG as a token, avoid false positives like "SEGMENT" already covered.
    return bool(re.search(r"(^|[^a-z0-9])seg([^a-z0-9]|$)", n))


def _folder_looks_like_ct(series_dir: Path) -> bool:
    n = series_dir.name.lower()
    if "pet" in n or "pt" == n or re.search(r"(^|[^a-z0-9])pt([^a-z0-9]|$)", n):
        return False
    if _folder_looks_like_seg(series_dir):
        return False
    return "ct" in n or "chest" in n or "thorax" in n or "lung" in n


def _find_series_dir_by_uid(
    search_root: Path,
    series_uid: str,
    *,
    patient_re: re.Pattern[str] | None = None,
) -> Path | None:
    if not search_root.is_dir() or not series_uid:
        return None
    pat = patient_re or _PATIENT_RE
    # Prefer patient-local series dirs (avoid full-tree rglob).
    # Match any known NSCLC patient id style when called on a patient folder.
    if (
        pat.match(search_root.name)
        or _PATIENT_RE.match(search_root.name)
        or re.match(r"^LUNG1-\d+$", search_root.name, re.I)
    ):
        for series in _iter_series_dirs(search_root):
            if series.name == series_uid or series_uid in series.name:
                return series
        return None
    # Limited depth walk from a collection root.
    for patient in search_root.iterdir():
        if not patient.is_dir() or not pat.match(patient.name):
            continue
        hit = _find_series_dir_by_uid(patient, series_uid, patient_re=pat)
        if hit is not None:
            return hit
    return None


def _select_ct_and_seg(
    patient: Path, *, seg_entries: list[dict]
) -> tuple[Path | None, Path | None]:
    series_dirs = _iter_series_dirs(patient)
    segs: list[tuple[Path, str]] = []  # (seg_file, referenced_ct_uid)

    # 1) Prefer pre-indexed SEG series (metadata.csv / folder name).
    for entry in seg_entries:
        series_dir = entry.get("series_dir")
        if series_dir is None:
            uid = str(entry.get("series_uid") or "")
            series_dir = _find_series_dir_by_uid(patient, uid)
        if series_dir is None or not Path(series_dir).is_dir():
            continue
        seg_file = _first_dicom_file(Path(series_dir))
        if seg_file is None:
            continue
        # Confirm modality when cheap; folder/csv already suggest SEG.
        mod, _, path = _peek_series(Path(series_dir), max_files=1)
        if mod and mod not in {"SEG", ""}:
            continue
        seg_file = path or seg_file
        ref = _referenced_ct_series_uid(seg_file) or ""
        segs.append((seg_file, ref))

    # 2) Fallback: scan patient series with folder heuristics, then DICOM peek.
    if not segs:
        for series in series_dirs:
            if _folder_looks_like_seg(series) or _count_dicom_fast(series) <= 3:
                mod, _uid, first = _peek_series(series, max_files=1)
                if mod == "SEG" and first is not None:
                    segs.append((first, _referenced_ct_series_uid(first) or ""))

    if not segs:
        return None, None

    # Map series UID → dir (folder-name / peek only when needed).
    by_uid: dict[str, Path] = {}
    ct_dirs: list[Path] = []
    for series in series_dirs:
        if _folder_looks_like_seg(series):
            continue
        ct_dirs.append(series)
        # UID from folder name when it looks like a DICOM UID.
        if re.search(r"1\.\d+\.\d+", series.name):
            m = re.findall(r"1(?:\.\d+)+", series.name)
            if m:
                by_uid[max(m, key=len)] = series

    for seg_path, ref_uid in segs:
        if ref_uid and ref_uid in by_uid:
            return by_uid[ref_uid], seg_path
        if ref_uid:
            hit = _find_series_dir_by_uid(patient, ref_uid)
            if hit is not None:
                return hit, seg_path
            # Resolve by peeking SeriesInstanceUID (folder name may not contain UID).
            for series in series_dirs:
                if _folder_looks_like_seg(series):
                    continue
                mod, uid, _ = _peek_series(series, max_files=1)
                if uid:
                    by_uid[uid] = series
                if uid == ref_uid and mod in {"CT", "DX", ""}:
                    return series, seg_path
            if ref_uid in by_uid:
                return by_uid[ref_uid], seg_path

    # Fallback: largest CT series (ignore PT / RTSTRUCT / SEG; no min-slice gate).
    seg_path = segs[0][0]
    scored: list[tuple[int, Path]] = []
    _non_ct = {"SEG", "PT", "PET", "RTSTRUCT", "RTDOSE", "RTPLAN", "MR", "NM"}
    for d in ct_dirs:
        mod, _, _ = _peek_series(d, max_files=1)
        if mod in _non_ct:
            continue
        if mod and mod not in {"CT", "DX", ""}:
            continue
        n = _count_dicom_fast(d)
        if n >= _MIN_CT_SLICES:
            scored.append((n, d))
    if not scored:
        for series in series_dirs:
            if _folder_looks_like_seg(series):
                continue
            mod, _, _ = _peek_series(series, max_files=1)
            if mod in _non_ct:
                continue
            if mod in {"CT", "DX", ""}:
                scored.append((_count_dicom_fast(series), series))
    if not scored:
        return None, seg_path
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1], seg_path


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
    return _count_dicom_fast(folder)


def _count_dicom_fast(folder: Path) -> int:
    """Count DICOM-like names without ``Path.is_file()`` (slow on NFS)."""
    try:
        n = 0
        with os.scandir(folder) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    continue
                if _is_dicom_name(Path(entry.name)):
                    n += 1
        return n
    except OSError:
        return 0


def _first_dicom_file(folder: Path) -> Path | None:
    try:
        names = sorted(
            entry.name
            for entry in os.scandir(folder)
            if entry.is_file(follow_symlinks=False) and _is_dicom_name(Path(entry.name))
        )
    except OSError:
        return None
    return folder / names[0] if names else None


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


def _peek_series(
    series_dir: Path, *, max_files: int = 3
) -> tuple[str, str, Path | None]:
    """Return (modality, series_uid, first_dicom_path)."""
    import pydicom

    first = _first_dicom_file(series_dir)
    if first is None:
        return "", "", None
    # Read at most max_files headers (SEG is usually a single object).
    try:
        names = sorted(
            entry.name
            for entry in os.scandir(series_dir)
            if entry.is_file(follow_symlinks=False) and _is_dicom_name(Path(entry.name))
        )[: max(1, int(max_files))]
    except OSError:
        names = [first.name]
    for name in names:
        path = series_dir / name
        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True,
                specific_tags=["Modality", "SeriesInstanceUID", "SOPClassUID"],
            )
        except Exception:
            continue
        mod = str(getattr(ds, "Modality", "") or "").upper()
        # Some exports leave Modality blank; Segmentation Storage SOP ⇒ SEG.
        if not mod:
            sop_class = str(getattr(ds, "SOPClassUID", "") or "")
            if "1.2.840.10008.5.1.4.1.1.66.4" in sop_class:
                mod = "SEG"
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        return mod, uid, path
    return "", "", first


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
    if not slices:
        raise ValueError(f"no readable CT slices in {series_dir}")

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
    if not ordered:
        raise ValueError(f"no stackable CT slices in {series_dir}")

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


_TUMOR_SEG_RE = re.compile(
    r"(neoplasm|gtv|g\.?t\.?v|tumor|tumour|gross\s*tumor|lesion|mass|cancer)",
    re.IGNORECASE,
)


def _tumor_segment_numbers(seg_path: Path) -> set[int] | None:
    """Return SEG segment numbers that look like primary tumor / GTV.

    NSCLC-Radiomics SEG objects also contain lung / cord / heart; those must
    be excluded for tumor-segmentation fine-tuning. Returns ``None`` when no
    tumor-like label is found (caller keeps all frames).
    """
    import pydicom

    try:
        seg = pydicom.dcmread(str(seg_path), stop_before_pixels=True, force=True)
    except Exception:
        return None
    keep: set[int] = set()
    for item in getattr(seg, "SegmentSequence", None) or []:
        try:
            num = int(getattr(item, "SegmentNumber", 0) or 0)
        except Exception:
            continue
        if num <= 0:
            continue
        label = " ".join(
            str(x)
            for x in (
                getattr(item, "SegmentLabel", "") or "",
                getattr(item, "SegmentDescription", "") or "",
            )
        )
        if _TUMOR_SEG_RE.search(label):
            keep.add(num)
    return keep or None


def _rasterize_dicom_seg(
    seg_path: Path,
    shape_zyx: tuple[int, ...],
    geometry: dict,
    *,
    keep_segment_numbers: set[int] | None = None,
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
        if keep_segment_numbers is not None:
            try:
                seg_num = int(
                    frame_group.SegmentIdentificationSequence[0].ReferencedSegmentNumber
                )
            except Exception:
                continue
            if seg_num not in keep_segment_numbers:
                continue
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
