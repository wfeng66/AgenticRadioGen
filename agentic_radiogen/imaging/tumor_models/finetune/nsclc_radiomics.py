"""NSCLC-Radiomics (TCIA) DICOM CT + DICOM-SEG → cached NIfTI pairs.

Expected tree (NBIA layout)::

    NSCLC-Radiomics/
      metadata.csv                 # Modality CT / SEG / RTSTRUCT
      LUNG1-001/
        <study>/
          <series>/*.dcm           # CT, RTSTRUCT, SEG
      LUNG1-002/
        ...

SEG objects include organs (lung, cord, …) plus ``Neoplasm, Primary`` / GTV.
Only tumor/GTV frames are rasterized into ``label.nii.gz``.
"""

from __future__ import annotations

import re
from pathlib import Path

from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair
from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiogenomics import (
    discover_nsclc_cases,
    looks_like_nsclc_root,
)

_PATIENT_RE = re.compile(r"^LUNG1-\d+$", re.IGNORECASE)


def looks_like_nsclc_radiomics_root(root: Path) -> bool:
    """True for an NSCLC-Radiomics ``LUNG1-*`` patient tree."""
    if not root.is_dir():
        return False
    if root.name.lower() == "_finetune_cache":
        return False
    if looks_like_nsclc_root(root, patient_re=_PATIENT_RE):
        return True
    for child in root.iterdir():
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and "radiomics" in low and "radiogenomic" not in low:
            return looks_like_nsclc_root(child, patient_re=_PATIENT_RE)
    return False


def discover_nsclc_radiomics_cases(
    root: Path,
    *,
    cache_dir: Path | None = None,
    max_cases: int | None = None,
    verbose: bool = True,
) -> list[CasePair]:
    """Convert / reuse NSCLC-Radiomics CT+SEG (tumor/GTV only) into CasePairs."""
    resolved = _resolve_radiomics_root(Path(root).expanduser().resolve())
    if resolved is None:
        return []
    return discover_nsclc_cases(
        resolved,
        cache_dir=cache_dir,
        max_cases=max_cases,
        verbose=verbose,
        patient_re=_PATIENT_RE,
        log_tag="nsclc-r",
        keep_tumor_segments_only=True,
    )


def _resolve_radiomics_root(root: Path) -> Path | None:
    if looks_like_nsclc_root(root, patient_re=_PATIENT_RE):
        if any(p.is_dir() and _PATIENT_RE.match(p.name) for p in root.iterdir()):
            return root
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace(" ", "_").replace("-", "_")
        if "nsclc" in low and "radiomics" in low and "radiogenomic" not in low:
            if looks_like_nsclc_root(child, patient_re=_PATIENT_RE):
                return child
    return root if looks_like_nsclc_radiomics_root(root) else None
