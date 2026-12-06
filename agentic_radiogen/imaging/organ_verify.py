"""Post-download organ FOV check before tumor segmentation.

Runs TotalSegmentator organ labels for the expected site (e.g. lung for lung
cancer). Series that do not contain enough organ voxels are rejected so the
catalog can try the next TCIA candidate. Successful runs keep the organ mask
so ``--cut-ratio`` cropping can reuse it without a second TS pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Absolute organ voxels required to accept a series (after TS organ mask).
_MIN_ORGAN_VOXELS = 1000


@dataclass
class OrganVerifyResult:
    ok: bool
    organ_keywords: tuple[str, ...]
    n_organ_voxels: int
    volume_voxels: int
    reason: str = ""
    mask: Any = field(default=None, repr=False)
    volume: Any = field(default=None, repr=False)
    spacing_zyx: tuple[float, float, float] | None = None

    @property
    def organ_fraction(self) -> float:
        """Share of volume voxels belonging to the expected organ."""
        if self.volume_voxels <= 0:
            return 0.0
        return float(self.n_organ_voxels) / float(self.volume_voxels)


def verify_expected_organ(
    series_dir: str | Path,
    *,
    organ_keywords: tuple[str, ...] | list[str],
    min_voxels: int = _MIN_ORGAN_VOXELS,
    keep_arrays: bool = False,
) -> OrganVerifyResult:
    """Return whether the DICOM series FOV includes the expected organ(s).

    When ``keep_arrays`` is True and segmentation succeeds, ``mask`` / ``volume``
    / ``spacing_zyx`` are attached for downstream organ cropping.
    """
    organs = tuple(str(k).strip().lower() for k in organ_keywords if str(k).strip())
    if not organs:
        return OrganVerifyResult(
            ok=True,
            organ_keywords=(),
            n_organ_voxels=0,
            volume_voxels=0,
            reason="no expected organ keywords; organ gate skipped",
        )
    from agentic_radiogen.imaging.dicom_io import load_dicom_series_with_spacing
    from agentic_radiogen.imaging.segment import _totalsegmentator_mask

    volume, spacing_zyx = load_dicom_series_with_spacing(series_dir)
    volume_voxels = int(np.prod(volume.shape))
    try:
        mask = _totalsegmentator_mask(
            volume,
            organ_keywords=organs,
            task="total",
            spacing_zyx=spacing_zyx,
        )
    except Exception as exc:
        return OrganVerifyResult(
            ok=False,
            organ_keywords=organs,
            n_organ_voxels=0,
            volume_voxels=volume_voxels,
            reason=f"organ segmentation failed: {exc}",
            volume=volume if keep_arrays else None,
            spacing_zyx=spacing_zyx if keep_arrays else None,
        )
    n_vox = int(np.count_nonzero(mask))
    if n_vox < int(min_voxels):
        return OrganVerifyResult(
            ok=False,
            organ_keywords=organs,
            n_organ_voxels=n_vox,
            volume_voxels=volume_voxels,
            reason=(
                f"expected organ {list(organs)} voxels={n_vox} < min={min_voxels} "
                "(series likely wrong body site)"
            ),
            mask=mask if keep_arrays else None,
            volume=volume if keep_arrays else None,
            spacing_zyx=spacing_zyx if keep_arrays else None,
        )
    return OrganVerifyResult(
        ok=True,
        organ_keywords=organs,
        n_organ_voxels=n_vox,
        volume_voxels=volume_voxels,
        reason=f"organ {list(organs)} voxels={n_vox}",
        mask=mask if keep_arrays else None,
        volume=volume if keep_arrays else None,
        spacing_zyx=spacing_zyx if keep_arrays else None,
    )
