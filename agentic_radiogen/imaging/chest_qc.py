"""Fast high-air slice fraction check for chest CT FOV (--organ-fraction).

Uses body-masked air (HU ≈ −1000…−400). ``--organ-fraction`` is the minimum
share of slices with substantial intrapulmonary air (default 0.3).

When several series pass the threshold, prefer the **highest air fraction**
(disease-site lung FOV), not the thickest ImageCount. ImageCount is only a
tie-break when fractions are similar, or when the top series is too thin.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

_HIGH_AIR_SLICE_THR = 0.30
DEFAULT_ORGAN_FRACTION = 0.3
# Treat air fractions within this gap as "similar" for ImageCount tie-breaks.
AIR_FRAC_SIMILAR_DELTA = 0.05
# Below this slice count, prefer another passer with enough volume when available.
MIN_PREFERRED_AIR_FRAC_SLICES = 6


@dataclass(frozen=True)
class AirFractionSeriesScore:
    """One downloaded series scored for ``--organ-fraction`` selection."""

    series_uid: str
    air_frac: float
    image_count: int
    series_dir: str | Path | None = None


def fraction_high_air_slices(
    volume: np.ndarray,
    *,
    air_body_threshold: float = _HIGH_AIR_SLICE_THR,
) -> float:
    """Share of slices where air/body ≥ ``air_body_threshold`` (downsampled)."""
    v = np.asarray(volume, dtype=np.float32)
    if v.ndim != 3 or min(v.shape) < 2:
        return 0.0
    z, y, x = v.shape
    ys, xs = max(1, y // 96), max(1, x // 96)
    d = v[:, ::ys, ::xs]
    body = d > -900
    air = body & (d >= -1000) & (d <= -400)
    n = 0
    hit = 0
    for zi in range(d.shape[0]):
        b = int(body[zi].sum())
        if b < 20:
            continue
        n += 1
        if float(air[zi].sum()) / float(b) >= float(air_body_threshold):
            hit += 1
    return float(hit) / float(max(1, n))


def series_organ_fraction(series_dir: str | Path) -> float:
    """High-air slice fraction for a DICOM series directory."""
    from agentic_radiogen.imaging.dicom_io import load_dicom_series_with_spacing

    vol, _spacing = load_dicom_series_with_spacing(series_dir)
    return fraction_high_air_slices(vol)


def series_meets_organ_fraction(
    series_dir: str | Path,
    *,
    organ_fraction: float = DEFAULT_ORGAN_FRACTION,
) -> tuple[bool, float]:
    """Return ``(ok, high_air_slice_frac)`` vs ``--organ-fraction``."""
    frac = series_organ_fraction(series_dir)
    return frac >= float(organ_fraction), float(frac)


def choose_series_by_air_fraction(
    candidates: Sequence[AirFractionSeriesScore],
    *,
    organ_fraction: float = DEFAULT_ORGAN_FRACTION,
    similar_delta: float = AIR_FRAC_SIMILAR_DELTA,
    min_preferred_slices: int = MIN_PREFERRED_AIR_FRAC_SLICES,
) -> AirFractionSeriesScore | None:
    """Pick the best series among those meeting ``organ_fraction``.

    Priority:
    1. Highest ``air_frac`` (disease-site / lung FOV signal).
    2. If the top series has fewer than ``min_preferred_slices``, prefer a
       thicker passer (near the top air frac when possible).
    3. If several passers have air frac within ``similar_delta`` of the best,
       prefer higher ``image_count``.
    """
    ranked = rank_series_by_air_fraction(
        candidates,
        organ_fraction=organ_fraction,
        similar_delta=similar_delta,
        min_preferred_slices=min_preferred_slices,
    )
    return ranked[0] if ranked else None


def rank_series_by_air_fraction(
    candidates: Sequence[AirFractionSeriesScore],
    *,
    organ_fraction: float = DEFAULT_ORGAN_FRACTION,
    similar_delta: float = AIR_FRAC_SIMILAR_DELTA,
    min_preferred_slices: int = MIN_PREFERRED_AIR_FRAC_SLICES,
) -> list[AirFractionSeriesScore]:
    """Order passers for fetch retries: air-frac first, then ImageCount ties."""
    ok = [
        c
        for c in candidates
        if float(c.air_frac) >= float(organ_fraction)
    ]
    if not ok:
        return []

    def by_air_then_count(c: AirFractionSeriesScore) -> tuple:
        return (-float(c.air_frac), -int(c.image_count or 0), c.series_uid)

    best = sorted(ok, key=by_air_then_count)[0]
    delta = float(similar_delta)
    min_slices = int(min_preferred_slices)

    if int(best.image_count or 0) < min_slices:
        thick = [c for c in ok if int(c.image_count or 0) >= min_slices]
        if thick:
            near = [
                c
                for c in thick
                if float(best.air_frac) - float(c.air_frac) <= delta
            ]
            pool = near if near else thick
            primary = sorted(pool, key=by_air_then_count)[0]
        else:
            primary = best
    else:
        similar = [
            c
            for c in ok
            if float(best.air_frac) - float(c.air_frac) <= delta
        ]
        if len(similar) > 1:
            primary = sorted(
                similar,
                key=lambda c: (
                    -int(c.image_count or 0),
                    -float(c.air_frac),
                    c.series_uid,
                ),
            )[0]
        else:
            primary = best

    rest = sorted(
        [c for c in ok if c.series_uid != primary.series_uid],
        key=by_air_then_count,
    )
    return [primary, *rest]


def volume_looks_like_chest_ct(
    volume: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float] | None = None,
    min_high_air_slice_fraction: float = DEFAULT_ORGAN_FRACTION,
) -> bool:
    """True when high-air slice fraction ≥ threshold (alias for organ-fraction)."""
    del spacing_zyx
    return fraction_high_air_slices(volume) >= float(min_high_air_slice_fraction)


def series_looks_like_chest_ct(
    series_dir: str | Path,
    *,
    min_high_air_slice_fraction: float = DEFAULT_ORGAN_FRACTION,
) -> tuple[bool, float]:
    """Alias of :func:`series_meets_organ_fraction`."""
    return series_meets_organ_fraction(
        series_dir, organ_fraction=min_high_air_slice_fraction
    )


def disease_requires_chest_ct(disease_query: str) -> bool:
    """True for lung/chest disease strings that should enforce chest CT content QC."""
    blob = (disease_query or "").lower()
    return any(
        tok in blob
        for tok in (
            "lung",
            "luad",
            "lusc",
            "nsclc",
            "sclc",
            "pulmonary",
            "chest",
            "thorax",
            "bronchus",
        )
    )
