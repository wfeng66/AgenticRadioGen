"""Crop CT volumes to the disease-site organ when FOV is too wide (--cut-ratio).

When the selected series has organ-fraction below ``--cut-ratio`` (default 0.35)
or its metadata is not labeled as a disease-site organ CT (e.g. ``chest`` for
lung cancer), crop around the expected organ from TotalSegmentator with a
pixel margin so boundary lesions are retained.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

DEFAULT_CUT_RATIO = 0.35
DEFAULT_CUT_MARGIN_PX = 10

# Wide FOV / staging PET-CT coverage is not a disease-site organ CT even when
# BodyPartExamined says LUNG (e.g. TCGA-J2-A4AD: "PET CT SKULL BASE TO MID THIGH").
_WIDE_FOV_RE = re.compile(
    r"(?:"
    r"\bwhole\s*body\b|"
    r"\bwb\b|"
    r"skull\s*base\s*to|"
    r"vertex\s*to|"
    r"eyes?\s*to\s*thigh|"
    r"base\s*of\s*skull|"
    r"mid\s*thigh|"
    r"head\s*to\s*(?:thigh|pelvis)|"
    r"neck\s*to\s*(?:thigh|pelvis)|"
    r"skull\s*to\s*thigh"
    r")",
    re.I,
)

# Metadata tokens that mark a series as already focused on the disease organ.
_SITE_ALIAS_BY_ORGAN: dict[str, tuple[str, ...]] = {
    "lung": ("lung", "chest", "thorax", "thoracic", "pulmonary", "luad", "lusc"),
    "liver": ("liver", "hepatic", "hcc"),
    "kidney": ("kidney", "renal", "rcc"),
    "pancreas": ("pancreas", "pancreatic", "pdac"),
    "breast": ("breast", "brca"),
    "brain": ("brain", "gbm", "glioma"),
    "prostate": ("prostate", "prad"),
    "colon": ("colon", "colorectal", "rectal"),
    "urinary_bladder": ("bladder", "urothelial", "urinary_bladder"),
    "stomach": ("stomach", "gastric"),
    "spleen": ("spleen",),
    "heart": ("heart", "cardiac"),
    "esophagus": ("esophagus", "oesophagus"),
    "thyroid": ("thyroid",),
}


@dataclass(frozen=True)
class OrganCutDecision:
    should_cut: bool
    reason: str
    air_fraction: float | None = None
    organ_seg_fraction: float | None = None
    disease_site_labeled: bool | None = None

    @property
    def organ_fraction(self) -> float | None:
        """Backward-compatible alias: prefer organ-seg fraction, else air fraction."""
        if self.organ_seg_fraction is not None:
            return self.organ_seg_fraction
        return self.air_fraction


@dataclass(frozen=True)
class OrganCropResult:
    volume: np.ndarray
    bbox: tuple[slice, slice, slice]
    margin_px: int
    organ_voxels: int
    shape_before: tuple[int, int, int]
    shape_after: tuple[int, int, int]


def disease_site_labels_for_organs(
    organ_keywords: Sequence[str],
) -> tuple[str, ...]:
    """Site / BodyPart tokens that indicate a disease-focused organ CT."""
    labels: list[str] = []
    seen: set[str] = set()
    for organ in organ_keywords:
        key = str(organ or "").strip().lower()
        if not key:
            continue
        for tok in (key, *_SITE_ALIAS_BY_ORGAN.get(key, ())):
            t = str(tok).strip().lower()
            if t and t not in seen:
                seen.add(t)
                labels.append(t)
    return tuple(labels)


def series_has_wide_fov_evidence(*meta_texts: str) -> bool:
    """True for whole-body / skull-to-thigh style coverage (not organ-focused CT)."""
    blob = " ".join(str(t or "") for t in meta_texts).lower().replace("_", " ")
    return bool(blob.strip() and _WIDE_FOV_RE.search(blob))


def series_labeled_as_disease_site(
    *meta_texts: str,
    organ_keywords: Sequence[str],
) -> bool:
    """True when series metadata names a focused disease-site organ CT.

    Wide FOV / whole-body study text (skull-base-to-thigh, WB, …) overrides
    organ tokens such as BodyPartExamined=LUNG.
    """
    labels = disease_site_labels_for_organs(organ_keywords)
    if not labels:
        return False
    blob = " ".join(str(t or "") for t in meta_texts).lower().replace("_", " ")
    if not blob.strip():
        return False
    if series_has_wide_fov_evidence(blob):
        return False
    return any(tok in blob for tok in labels)


def should_cut_to_organ(
    *,
    organ_fraction: float | None = None,
    cut_ratio: float = DEFAULT_CUT_RATIO,
    disease_site_labeled: bool,
    organ_keywords: Sequence[str] | None = None,
    air_fraction: float | None = None,
    organ_seg_fraction: float | None = None,
) -> OrganCutDecision:
    """Decide whether to crop to the disease organ before tumor segmentation.

    Cut when expected organs are known and any of:
    - fast air-fraction (chest QC) ``< cut_ratio``
    - TotalSegmentator organ-voxel fraction ``< cut_ratio`` (double-check;
      catches wide-FOV PET/CT where air-fraction stays high)
    - metadata is not labeled as a focused disease-site organ CT

    ``organ_fraction`` is kept as a legacy alias for ``air_fraction`` when
    ``air_fraction`` is omitted.
    """
    organs = tuple(
        str(k).strip().lower()
        for k in (organ_keywords or ())
        if str(k).strip()
    )
    air = air_fraction if air_fraction is not None else organ_fraction
    air = None if air is None else float(air)
    seg = None if organ_seg_fraction is None else float(organ_seg_fraction)
    if not organs:
        return OrganCutDecision(
            should_cut=False,
            reason="no disease-specific organ keywords; cut skipped",
            air_fraction=air,
            organ_seg_fraction=seg,
            disease_site_labeled=disease_site_labeled,
        )

    thr = float(cut_ratio)
    low_air = air is not None and air < thr
    low_seg = seg is not None and seg < thr
    unlabeled = not bool(disease_site_labeled)

    if not low_air and not low_seg and not unlabeled:
        bits: list[str] = []
        if air is not None:
            bits.append(f"air_fraction={air:.3f} >= cut_ratio={thr:g}")
        if seg is not None:
            bits.append(f"organ_seg_fraction={seg:.3f} >= cut_ratio={thr:g}")
        if not bits:
            bits.append(f"cut_ratio={thr:g}")
        reason = "keep full FOV (" + "; ".join(bits) + "; disease-site labeled)"
        return OrganCutDecision(
            should_cut=False,
            reason=reason,
            air_fraction=air,
            organ_seg_fraction=seg,
            disease_site_labeled=True,
        )

    parts: list[str] = []
    if low_air:
        parts.append(f"air_fraction={air:.3f} < cut_ratio={thr:g}")
    if low_seg:
        parts.append(
            f"organ_seg_fraction={seg:.3f} < cut_ratio={thr:g} "
            "(TotalSegmentator double-check)"
        )
    if unlabeled:
        parts.append(
            "series metadata not labeled as disease-site organ CT "
            f"(expected site tokens for {list(organs)})"
        )
    return OrganCutDecision(
        should_cut=True,
        reason="; ".join(parts),
        air_fraction=air,
        organ_seg_fraction=seg,
        disease_site_labeled=bool(disease_site_labeled),
    )


def bbox_with_margin(
    mask: np.ndarray,
    *,
    margin_px: int = DEFAULT_CUT_MARGIN_PX,
) -> tuple[slice, slice, slice] | None:
    """Axis-aligned bbox of ``mask`` expanded by ``margin_px``, clipped to shape."""
    m = np.asarray(mask).astype(bool)
    if m.ndim != 3 or not m.any():
        return None
    coords = np.argwhere(m)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    pad = max(0, int(margin_px))
    zz, yy, xx = m.shape
    z0 = max(0, int(z0) - pad)
    y0 = max(0, int(y0) - pad)
    x0 = max(0, int(x0) - pad)
    z1 = min(zz, int(z1) + pad)
    y1 = min(yy, int(y1) + pad)
    x1 = min(xx, int(x1) + pad)
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        return None
    return (slice(z0, z1), slice(y0, y1), slice(x0, x1))


def parse_organ_cut_bbox(
    text: str | None,
) -> tuple[slice, slice, slice] | None:
    """Parse ``organ_cut=z[a:b],y[c:d],x[e:f]`` from a segmentation-log status."""
    if not text:
        return None
    match = re.search(
        r"organ_cut=z\[(\d+):(\d+)\],y\[(\d+):(\d+)\],x\[(\d+):(\d+)\]",
        str(text),
    )
    if not match:
        return None
    z0, z1, y0, y1, x0, x1 = (int(g) for g in match.groups())
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        return None
    return (slice(z0, z1), slice(y0, y1), slice(x0, x1))


def crop_volume_to_organ(
    volume: np.ndarray,
    organ_mask: np.ndarray,
    *,
    margin_px: int = DEFAULT_CUT_MARGIN_PX,
) -> OrganCropResult:
    """Crop ``volume`` to the organ mask plus ``margin_px`` around the boundary."""
    vol = np.asarray(volume)
    mask = np.asarray(organ_mask)
    if vol.shape != mask.shape:
        raise ValueError(
            f"volume shape {vol.shape} != organ mask shape {mask.shape}"
        )
    bbox = bbox_with_margin(mask, margin_px=margin_px)
    if bbox is None:
        raise ValueError("organ mask empty; cannot crop to disease organ")
    cropped = np.ascontiguousarray(vol[bbox])
    return OrganCropResult(
        volume=cropped,
        bbox=bbox,
        margin_px=int(margin_px),
        organ_voxels=int(np.count_nonzero(mask)),
        shape_before=tuple(int(x) for x in vol.shape),
        shape_after=tuple(int(x) for x in cropped.shape),
    )
