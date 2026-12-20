"""Organ FOV cut for fine-tune (same crop as the live radiogenomics pipeline).

Live fetch crops to the disease organ when ``should_cut_to_organ`` fires, using
a TotalSegmentator organ mask and a 10 px margin. Fine-tune applies that crop
on the cached HU volume **before** model-specific resample / intensity, and
crops the GT label with the same bbox. Masks and decisions are cached beside
each case so TotalSegmentator is not re-run every epoch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agentic_radiogen.imaging.organ_cut import (
    DEFAULT_CUT_MARGIN_PX,
    DEFAULT_CUT_RATIO,
    crop_volume_to_organ,
    series_labeled_as_disease_site,
    should_cut_to_organ,
)
from agentic_radiogen.util.progress import log

_MASK_NAME = "organ_lung.nii.gz"
_CUT_JSON = "organ_cut.json"


@dataclass(frozen=True)
class OrganFovCut:
    should_cut: bool
    bbox: tuple[slice, slice, slice] | None
    reason: str
    air_fraction: float | None = None
    organ_seg_fraction: float | None = None
    disease_site_labeled: bool = False

    def crop_arrays(
        self, image: np.ndarray, label: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not self.should_cut or self.bbox is None:
            return image, label
        image_c = np.ascontiguousarray(np.asarray(image)[self.bbox])
        label_c = None if label is None else np.ascontiguousarray(np.asarray(label)[self.bbox])
        return image_c, label_c


def organ_keywords_for_dataset(dataset: str) -> tuple[str, ...]:
    """Fine-tune datasets in this repo are lung-cancer CT collections."""
    name = (dataset or "").strip().lower().replace("_", "-")
    if name in {"", "generic"}:
        return ("lung",)
    return ("lung",)


def organ_cut_cache_dir(image_path: Path, case_id: str) -> Path:
    """Per-case cache dir: same folder as ``image.nii.gz``, else ``_organ_cut/<id>``."""
    image_path = Path(image_path)
    if image_path.name.lower() in {"image.nii.gz", "image.nii"}:
        return image_path.parent
    return image_path.parent / "_organ_cut" / str(case_id)


def meta_texts_for_case(image_path: Path, case_id: str) -> list[str]:
    """Series / study folder names from the DICOM tree when the cache sits beside it."""
    texts = [str(case_id), Path(image_path).name]
    image = Path(image_path)
    parent = image.parent
    patient: Path | None = None
    if parent.parent.name.lower() == "_finetune_cache":
        cand = parent.parent.parent / str(case_id)
        if cand.is_dir():
            patient = cand
    elif (parent / str(case_id)).is_dir():
        patient = parent / str(case_id)
    if patient is None:
        return texts
    texts.append(patient.name)
    n = 0
    for p in patient.rglob("*"):
        if p.is_dir():
            texts.append(p.name)
            n += 1
            if n >= 60:
                break
    return texts


def totalsegmentator_available() -> bool:
    try:
        import totalsegmentator  # noqa: F401

        return True
    except ImportError:
        return False


def prepare_organ_fov_cache(
    cases: Sequence[Any],
    *,
    dataset: str,
    cut_ratio: float = DEFAULT_CUT_RATIO,
    enabled: bool = True,
    verbose: bool = True,
) -> dict[str, int]:
    """Run / reuse organ FOV decisions for all cases (main process, before train)."""
    stats = {"n": 0, "cut": 0, "keep": 0, "failed": 0}
    if not enabled:
        log("[finetune] organ FOV cut disabled (--no-organ-cut)", enabled=verbose)
        return stats
    if not totalsegmentator_available():
        raise RuntimeError(
            "Organ FOV cut requires TotalSegmentator in this Python env "
            "(pip install totalsegmentator). "
            "Or rerun with --no-organ-cut to train on the full cached FOV."
        )
    organs = organ_keywords_for_dataset(dataset)
    n_cases = len(list(cases)) if not hasattr(cases, "__len__") else len(cases)
    log(
        f"[finetune] organ FOV cut: organs={list(organs)} cut_ratio={float(cut_ratio):g} "
        f"margin={DEFAULT_CUT_MARGIN_PX}px (TotalSegmentator; cached per case)",
        enabled=verbose,
    )
    log(
        f"[finetune] organ FOV cut starting for {n_cases} case(s). "
        "First uncached case loads 5 TotalSegmentator models and can take several "
        "minutes; later cases reuse weights. Per-case lines print below "
        "(silence here means TS is still running that volume).",
        enabled=verbose,
    )
    import time

    t_all = time.perf_counter()
    for i, case in enumerate(cases, start=1):
        stats["n"] += 1
        case_id = getattr(case, "case_id", "?")
        cache = organ_cut_cache_dir(Path(case.image), str(case_id))
        json_path = cache / _CUT_JSON
        cached = json_path.is_file()
        log(
            f"[finetune] organ FOV {i}/{n_cases} {case_id}: "
            f"{'reuse cache' if cached else 'compute (load CT + TotalSegmentator)'}",
            enabled=verbose,
        )
        t0 = time.perf_counter()
        try:
            rec = ensure_organ_fov_cut(
                case,
                dataset=dataset,
                cut_ratio=cut_ratio,
                verbose=verbose and not cached,
            )
            dt = time.perf_counter() - t0
            if rec.should_cut:
                stats["cut"] += 1
            else:
                stats["keep"] += 1
            log(
                f"[finetune] organ FOV {i}/{n_cases} {case_id}: "
                f"{'CUT' if rec.should_cut else 'KEEP'} in {dt:.1f}s",
                enabled=verbose,
            )
        except Exception as exc:
            stats["failed"] += 1
            # Persist keep-full so DataLoader workers do not retry TotalSegmentator.
            try:
                cache = organ_cut_cache_dir(Path(case.image), case.case_id)
                cache.mkdir(parents=True, exist_ok=True)
                _write_cut_json(
                    cache / _CUT_JSON,
                    OrganFovCut(
                        should_cut=False,
                        bbox=None,
                        reason=f"cut failed ({type(exc).__name__}: {exc}); keep full FOV",
                    ),
                    cut_ratio=float(cut_ratio),
                )
            except Exception:
                pass
            log(
                f"[finetune] organ FOV cut failed for {getattr(case, 'case_id', '?')}: "
                f"{type(exc).__name__}: {exc} (keeping full FOV)",
                enabled=verbose,
            )
    log(
        f"[finetune] organ FOV cut cache: n={stats['n']} cut={stats['cut']} "
        f"keep_full={stats['keep']} failed={stats['failed']} "
        f"elapsed={time.perf_counter() - t_all:.1f}s",
        enabled=verbose,
    )
    return stats


def ensure_organ_fov_cut(
    case: Any,
    *,
    dataset: str = "nsclc",
    cut_ratio: float = DEFAULT_CUT_RATIO,
    verbose: bool = False,
    organ_mask: np.ndarray | None = None,
) -> OrganFovCut:
    """Load cached cut, or compute air/TS fractions and write ``organ_cut.json``."""
    image_path = Path(case.image)
    cache = organ_cut_cache_dir(image_path, case.case_id)
    cache.mkdir(parents=True, exist_ok=True)
    json_path = cache / _CUT_JSON
    cached = _read_cut_json(json_path)
    if cached is not None:
        return cached

    from agentic_radiogen.imaging.chest_qc import fraction_high_air_slices
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        _load_nifti_with_spacing,
    )

    if verbose:
        log(f"[finetune] organ FOV {case.case_id}: loading {image_path}", enabled=True)
    image, spacing = _load_nifti_with_spacing(image_path)
    if verbose:
        log(
            f"[finetune] organ FOV {case.case_id}: CT shape={tuple(image.shape)} "
            f"spacing={tuple(round(float(s), 3) for s in spacing)}",
            enabled=True,
        )
    air = float(fraction_high_air_slices(image))
    organs = organ_keywords_for_dataset(dataset)
    meta = meta_texts_for_case(image_path, case.case_id)
    labeled = series_labeled_as_disease_site(*meta, organ_keywords=organs)

    mask = organ_mask
    if mask is None:
        mask = _load_or_run_organ_mask(
            image, spacing, cache_dir=cache, organ_keywords=organs, verbose=verbose
        )
    organ_frac = float(np.count_nonzero(mask)) / float(max(int(np.prod(image.shape)), 1))
    decision = should_cut_to_organ(
        air_fraction=air,
        organ_seg_fraction=organ_frac,
        cut_ratio=float(cut_ratio),
        disease_site_labeled=labeled,
        organ_keywords=organs,
    )
    bbox = None
    should = bool(decision.should_cut)
    reason = decision.reason
    if should:
        try:
            cropped = crop_volume_to_organ(
                image, mask, margin_px=DEFAULT_CUT_MARGIN_PX
            )
            bbox = cropped.bbox
        except Exception as exc:
            should = False
            reason = f"{reason}; crop failed ({exc}); keep full FOV"
    rec = OrganFovCut(
        should_cut=should and bbox is not None,
        bbox=bbox if should else None,
        reason=reason,
        air_fraction=air,
        organ_seg_fraction=organ_frac,
        disease_site_labeled=labeled,
    )
    _write_cut_json(json_path, rec, cut_ratio=float(cut_ratio))
    if verbose:
        log(
            f"[finetune] organ FOV {case.case_id}: "
            f"{'CUT' if rec.should_cut else 'KEEP'} ({rec.reason})",
            enabled=True,
        )
    return rec


def apply_organ_fov_cut(
    case: Any,
    image: np.ndarray,
    label: np.ndarray | None,
    *,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, OrganFovCut | None]:
    """Apply a cached (or newly computed) organ crop to image + label."""
    if not enabled:
        return image, label, None
    try:
        rec = ensure_organ_fov_cut(case, verbose=False)
    except Exception as exc:
        rec = OrganFovCut(
            should_cut=False,
            bbox=None,
            reason=f"cut failed ({type(exc).__name__}: {exc}); keep full FOV",
        )
    image_c, label_c = rec.crop_arrays(image, label)
    return image_c, label_c, rec


def decide_and_cut_volume(
    image: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    *,
    dataset: str = "nsclc",
    cut_ratio: float = DEFAULT_CUT_RATIO,
    meta_texts: Sequence[str] | None = None,
    organ_mask: np.ndarray | None = None,
    enabled: bool = True,
) -> tuple[np.ndarray, OrganFovCut]:
    """Same cut decision as fine-tune, for ``--seg-ckpt`` / live volumes."""
    from agentic_radiogen.imaging.chest_qc import fraction_high_air_slices

    image = np.asarray(image, dtype=np.float32)
    if not enabled:
        return image, OrganFovCut(
            should_cut=False, bbox=None, reason="organ FOV cut disabled"
        )
    organs = organ_keywords_for_dataset(dataset)
    air = float(fraction_high_air_slices(image))
    labeled = series_labeled_as_disease_site(
        *(meta_texts or ()), organ_keywords=organs
    )
    mask = organ_mask
    if mask is None:
        from agentic_radiogen.imaging.segment import _totalsegmentator_mask

        mask = _totalsegmentator_mask(
            image,
            organ_keywords=organs,
            task="total",
            spacing_zyx=spacing_zyx,
        )
    mask_b = np.asarray(mask).astype(bool)
    organ_frac = float(np.count_nonzero(mask_b)) / float(max(int(np.prod(image.shape)), 1))
    decision = should_cut_to_organ(
        air_fraction=air,
        organ_seg_fraction=organ_frac,
        cut_ratio=float(cut_ratio),
        disease_site_labeled=labeled,
        organ_keywords=organs,
    )
    rec = OrganFovCut(
        should_cut=False,
        bbox=None,
        reason=decision.reason,
        air_fraction=air,
        organ_seg_fraction=organ_frac,
        disease_site_labeled=labeled,
    )
    if decision.should_cut and mask_b.any():
        try:
            cropped = crop_volume_to_organ(
                image, mask_b, margin_px=DEFAULT_CUT_MARGIN_PX
            )
            rec = OrganFovCut(
                should_cut=True,
                bbox=cropped.bbox,
                reason=decision.reason,
                air_fraction=air,
                organ_seg_fraction=organ_frac,
                disease_site_labeled=labeled,
            )
            return np.ascontiguousarray(cropped.volume), rec
        except Exception as exc:
            rec = OrganFovCut(
                should_cut=False,
                bbox=None,
                reason=f"{decision.reason}; crop failed ({exc})",
                air_fraction=air,
                organ_seg_fraction=organ_frac,
                disease_site_labeled=labeled,
            )
    return image, rec


def restore_pred_to_full_fov(
    pred: np.ndarray,
    rec: OrganFovCut | None,
    full_shape: tuple[int, int, int],
) -> np.ndarray:
    """Paste a cropped-grid prediction back onto the original FOV."""
    p = (np.asarray(pred) > 0).astype(np.uint8)
    if rec is None or not rec.should_cut or rec.bbox is None:
        if tuple(p.shape) == tuple(full_shape):
            return p
        return p
    canvas = np.zeros(tuple(int(v) for v in full_shape), dtype=np.uint8)
    zs, ys, xs = rec.bbox
    zz = min(p.shape[0], zs.stop - zs.start)
    yy = min(p.shape[1], ys.stop - ys.start)
    xx = min(p.shape[2], xs.stop - xs.start)
    canvas[zs.start : zs.start + zz, ys.start : ys.start + yy, xs.start : xs.start + xx] = (
        p[:zz, :yy, :xx]
    )
    return canvas


def _load_or_run_organ_mask(
    image: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    cache_dir: Path,
    organ_keywords: tuple[str, ...],
    verbose: bool,
) -> np.ndarray:
    mask_path = Path(cache_dir) / _MASK_NAME
    if mask_path.is_file():
        from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
            _load_nifti_with_spacing,
        )

        mask, _ = _load_nifti_with_spacing(mask_path)
        mask_b = np.asarray(mask) > 0.5
        if mask_b.shape == image.shape:
            return mask_b
    from agentic_radiogen.imaging.segment import _totalsegmentator_mask
    from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import _save_nifti

    import time

    log(
        f"[finetune] TotalSegmentator start (task=total, keep {list(organ_keywords)}) "
        f"shape={tuple(image.shape)} → {mask_path}",
        enabled=True,
    )
    t0 = time.perf_counter()
    mask = _totalsegmentator_mask(
        np.asarray(image, dtype=np.float32),
        organ_keywords=organ_keywords,
        task="total",
        spacing_zyx=spacing,
    )
    log(
        f"[finetune] TotalSegmentator done in {time.perf_counter() - t0:.1f}s "
        f"lung_voxels={int(np.count_nonzero(mask))}",
        enabled=True,
    )
    mask_b = np.asarray(mask).astype(bool)
    if mask_b.shape != image.shape:
        raise RuntimeError(
            f"organ mask shape {mask_b.shape} != image {image.shape}"
        )
    _save_nifti(mask_path, mask_b.astype(np.uint8), spacing_zyx=spacing)
    return mask_b


def _bbox_to_list(bbox: tuple[slice, slice, slice] | None) -> list[list[int]] | None:
    if bbox is None:
        return None
    return [[int(s.start), int(s.stop)] for s in bbox]


def _list_to_bbox(raw: Any) -> tuple[slice, slice, slice] | None:
    if not raw or len(raw) != 3:
        return None
    slices = []
    for pair in raw:
        a, b = int(pair[0]), int(pair[1])
        if b <= a:
            return None
        slices.append(slice(a, b))
    return (slices[0], slices[1], slices[2])


def _write_cut_json(path: Path, rec: OrganFovCut, *, cut_ratio: float) -> None:
    payload = {
        "should_cut": bool(rec.should_cut),
        "bbox": _bbox_to_list(rec.bbox),
        "reason": rec.reason,
        "air_fraction": rec.air_fraction,
        "organ_seg_fraction": rec.organ_seg_fraction,
        "disease_site_labeled": rec.disease_site_labeled,
        "cut_ratio": float(cut_ratio),
        "margin_px": DEFAULT_CUT_MARGIN_PX,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_cut_json(path: Path) -> OrganFovCut | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    return OrganFovCut(
        should_cut=bool(raw.get("should_cut")),
        bbox=_list_to_bbox(raw.get("bbox")),
        reason=str(raw.get("reason") or ""),
        air_fraction=raw.get("air_fraction"),
        organ_seg_fraction=raw.get("organ_seg_fraction"),
        disease_site_labeled=bool(raw.get("disease_site_labeled")),
    )
