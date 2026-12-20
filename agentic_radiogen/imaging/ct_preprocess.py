"""Shared CT preprocessing for the live agentic pipeline and fine-tune.

Live catalog models own most intensity/spacing transforms:

* **nnU-Net Task006**: resample to plans ``current_spacing``, then CT clip +
  global z-score from ``intensityproperties`` (same as nnU-Net CLI).
* **VISTA-3D bundle** (``configs/inference.json``): ``Spacingd(1.5 mm)``,
  ``CropForegroundd(margin=10)``, ``ScaleIntensityRanged`` HU→[0,1],
  ``Orientationd(RAS)``.
* **VoxTell**: crop nonzero + per-volume z-score (no resampling).
* **BiomedParse v2**: lung CT window W/L 1500/−160 → [0, 255].

Fine-tune and ``--seg-ckpt`` inference call the helpers below so train and
serve see the same voxel grid and intensity scale. Volumes are ``(Z,Y,X)``
with ``spacing_zyx`` in millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# From MONAI/vista3d configs/inference.json (bundle defaults).
VISTA_RESAMPLE_SPACING_ZYX: tuple[float, float, float] = (1.5, 1.5, 1.5)
VISTA_HU_MIN = -963.8247715525971
VISTA_HU_MAX = 1053.678477684517
VISTA_CROP_MARGIN = 10

# BiomedParse v2 README lung window (W/L) → uint8-scale [0, 255].
BIOMEDPARSE_LUNG_WINDOW = 1500.0
BIOMEDPARSE_LUNG_LEVEL = -160.0


@dataclass(frozen=True)
class CTPreprocessSpec:
    """Model-specific CT preprocess (shared by fine-tune + seg-ckpt)."""

    scheme: str  # "nnunet" | "vista3d" | "voxtell" | "biomedparse_v2" | "zscore"
    target_spacing_zyx: tuple[float, float, float] | None = None
    intensity: dict[str, float] | None = None  # nnU-Net CT stats
    crop_foreground: bool = False
    crop_margin: int = VISTA_CROP_MARGIN


@dataclass
class CTPreprocessResult:
    image: np.ndarray
    label: np.ndarray | None
    spacing_zyx: tuple[float, float, float]
    # For mapping predictions back to the original grid.
    original_shape_zyx: tuple[int, int, int]
    original_spacing_zyx: tuple[float, float, float]
    crop_slices: tuple[slice, slice, slice] | None = None
    scheme: str = "zscore"


def spec_from_finetune_meta(
    *,
    model_id: str,
    intensity: dict[str, float] | None = None,
    target_spacing_zyx: tuple[float, float, float] | None = None,
) -> CTPreprocessSpec:
    mid = (model_id or "").strip().lower().replace("-", "_")
    if mid in {"monai_vista3d", "vista3d", "vista_3d"}:
        return CTPreprocessSpec(
            scheme="vista3d",
            target_spacing_zyx=VISTA_RESAMPLE_SPACING_ZYX,
            intensity=None,
            crop_foreground=True,
            crop_margin=VISTA_CROP_MARGIN,
        )
    if "nnunet" in mid:
        return CTPreprocessSpec(
            scheme="nnunet",
            target_spacing_zyx=target_spacing_zyx,
            intensity=intensity,
            crop_foreground=False,
        )
    if mid in {"voxtell", "vox_tell", "voxtell_v1"}:
        # Official VoxTell: crop nonzero + per-volume z-score; no resampling.
        return CTPreprocessSpec(
            scheme="voxtell",
            target_spacing_zyx=None,
            intensity=None,
            crop_foreground=True,
            crop_margin=0,
        )
    if mid in {
        "biomedparse",
        "biomedparse_v2",
        "biomedparse2",
        "biomed_parse",
    }:
        return CTPreprocessSpec(
            scheme="biomedparse_v2",
            target_spacing_zyx=None,
            intensity=None,
            crop_foreground=False,
        )
    return CTPreprocessSpec(
        scheme="zscore",
        target_spacing_zyx=None,
        intensity=intensity,
        crop_foreground=False,
    )


def preprocess_ct_volume(
    image: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    spec: CTPreprocessSpec,
    *,
    label: np.ndarray | None = None,
) -> CTPreprocessResult:
    """Apply shared CT preprocess. Label (if any) is resampled/cropped with image."""
    image = np.asarray(image, dtype=np.float32)
    orig_shape = tuple(int(v) for v in image.shape)
    orig_spacing = tuple(float(v) for v in spacing_zyx)
    if label is not None:
        label = (np.asarray(label) > 0).astype(np.float32)
        if label.shape != image.shape:
            raise ValueError(
                f"image/label shape mismatch: {image.shape} vs {label.shape}"
            )

    crop_slices = None
    spacing = orig_spacing

    # 1) Resample to model spacing (nnU-Net plans / VISTA 1.5 mm).
    if spec.target_spacing_zyx is not None:
        image, label, spacing = resample_zyx(
            image,
            orig_spacing,
            spec.target_spacing_zyx,
            label=label,
        )

    # 2) Foreground crop (VISTA bundle CropForegroundd).
    if spec.crop_foreground:
        image, label, crop_slices = crop_foreground_zyx(
            image, label=label, margin=int(spec.crop_margin)
        )

    # 3) Intensity.
    if spec.scheme == "vista3d":
        image = scale_intensity_vista(image)
    elif spec.scheme == "nnunet":
        image = normalize_nnunet_ct(image, spec.intensity)
    elif spec.scheme == "biomedparse_v2":
        image = scale_intensity_biomedparse_lung(image)
    else:
        # nnU-Net fallback, VoxTell official z-score, and generic zscore.
        image = zscore_volume(image)

    return CTPreprocessResult(
        image=image.astype(np.float32, copy=False),
        label=label,
        spacing_zyx=tuple(float(v) for v in spacing),
        original_shape_zyx=orig_shape,  # type: ignore[arg-type]
        original_spacing_zyx=orig_spacing,  # type: ignore[arg-type]
        crop_slices=crop_slices,
        scheme=spec.scheme,
    )


def normalize_nnunet_ct(
    vol: np.ndarray, intensity: dict[str, float] | None
) -> np.ndarray:
    """Clip + global z-score (nnU-Net CT normalization_schemes)."""
    x = np.asarray(vol, dtype=np.float32)
    if intensity is None:
        return zscore_volume(x)
    low, high = float(intensity["p_low"]), float(intensity["p_high"])
    x = np.clip(x, low, high)
    mu, sd = float(intensity["mean"]), float(intensity["std"])
    if abs(sd) < 1e-6:
        return x - mu
    return (x - mu) / sd


def scale_intensity_vista(vol: np.ndarray) -> np.ndarray:
    """``ScaleIntensityRanged`` from VISTA ``inference.json`` → [0, 1]."""
    x = np.asarray(vol, dtype=np.float32)
    x = np.clip(x, VISTA_HU_MIN, VISTA_HU_MAX)
    return (x - VISTA_HU_MIN) / max(VISTA_HU_MAX - VISTA_HU_MIN, 1e-6)


def scale_intensity_biomedparse_lung(vol: np.ndarray) -> np.ndarray:
    """Lung CT window (W:1500, L:-160) → [0, 255], matching BiomedParse v2."""
    x = np.asarray(vol, dtype=np.float32)
    half = 0.5 * float(BIOMEDPARSE_LUNG_WINDOW)
    lo = float(BIOMEDPARSE_LUNG_LEVEL) - half
    hi = float(BIOMEDPARSE_LUNG_LEVEL) + half
    x = np.clip(x, lo, hi)
    return (x - lo) / max(hi - lo, 1e-6) * 255.0


def zscore_volume(vol: np.ndarray) -> np.ndarray:
    x = np.asarray(vol, dtype=np.float32)
    mu = float(x.mean())
    sd = float(x.std())
    if sd < 1e-6:
        return x - mu
    return (x - mu) / sd


def resample_zyx(
    image: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    target_spacing_zyx: tuple[float, float, float],
    *,
    label: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, float, float]]:
    """Trilinear image / nearest label resample to ``target_spacing_zyx``."""
    src = tuple(float(max(v, 1e-6)) for v in spacing_zyx)
    dst = tuple(float(max(v, 1e-6)) for v in target_spacing_zyx)
    if all(abs(a - b) < 1e-4 for a, b in zip(src, dst)):
        return (
            np.asarray(image, dtype=np.float32),
            None if label is None else np.asarray(label, dtype=np.float32),
            src,
        )

    shape = np.asarray(image.shape, dtype=float)
    new_shape = np.maximum(
        1, np.round(shape * (np.asarray(src) / np.asarray(dst)))
    ).astype(int)
    image_r = _zoom_zyx(image, new_shape, order=1)
    label_r = None
    if label is not None:
        label_r = (_zoom_zyx(label.astype(np.float32), new_shape, order=0) > 0.5).astype(
            np.float32
        )
    return image_r, label_r, dst


def crop_foreground_zyx(
    image: np.ndarray,
    *,
    label: np.ndarray | None = None,
    margin: int = VISTA_CROP_MARGIN,
    hu_threshold: float = -1000.0,
) -> tuple[np.ndarray, np.ndarray | None, tuple[slice, slice, slice]]:
    """Axis-aligned body crop (VISTA ``CropForegroundd`` analogue)."""
    # Before intensity scale, HU body ≈ above air; after scale, use >0.01.
    finite = np.asarray(image, dtype=np.float32)
    if float(np.nanmax(finite)) > 2.0:  # still HU-ish
        fg = finite > float(hu_threshold)
    else:
        fg = finite > 0.01
    if not fg.any():
        full = tuple(slice(0, s) for s in finite.shape)
        return finite, label, full  # type: ignore[return-value]

    coords = np.argwhere(fg)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    m = max(0, int(margin))
    z0 = max(0, int(z0) - m)
    y0 = max(0, int(y0) - m)
    x0 = max(0, int(x0) - m)
    z1 = min(finite.shape[0], int(z1) + m)
    y1 = min(finite.shape[1], int(y1) + m)
    x1 = min(finite.shape[2], int(x1) + m)
    slices = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    img_c = finite[slices]
    lab_c = label[slices] if label is not None else None
    return img_c, lab_c, slices


def pred_to_original_grid(
    pred: np.ndarray,
    result: CTPreprocessResult,
) -> np.ndarray:
    """Map a model-space binary mask back to the original volume grid."""
    p = (np.asarray(pred) > 0).astype(np.uint8)
    # Undo crop into resampled-full canvas if needed.
    if result.crop_slices is not None:
        # Infer resampled-full shape from spacing ratio when possible.
        oz, oy, ox = result.original_shape_zyx
        sz, sy, sx = result.original_spacing_zyx
        tz, ty, tx = result.spacing_zyx
        full_shape = (
            max(int(round(oz * sz / max(tz, 1e-6))), p.shape[0]),
            max(int(round(oy * sy / max(ty, 1e-6))), p.shape[1]),
            max(int(round(ox * sx / max(tx, 1e-6))), p.shape[2]),
        )
        # Prefer exact canvas from crop extents when larger than pred.
        zs, ys, xs = result.crop_slices
        canvas_shape = (
            max(full_shape[0], int(zs.stop)),
            max(full_shape[1], int(ys.stop)),
            max(full_shape[2], int(xs.stop)),
        )
        canvas = np.zeros(canvas_shape, dtype=np.uint8)
        # Clip pred into the crop window size.
        zz = min(p.shape[0], zs.stop - zs.start)
        yy = min(p.shape[1], ys.stop - ys.start)
        xx = min(p.shape[2], xs.stop - xs.start)
        canvas[
            zs.start : zs.start + zz,
            ys.start : ys.start + yy,
            xs.start : xs.start + xx,
        ] = p[:zz, :yy, :xx]
        p = canvas

    if p.shape != result.original_shape_zyx:
        p = (
            _zoom_zyx(p.astype(np.float32), result.original_shape_zyx, order=0) > 0.5
        ).astype(np.uint8)
    return p


def target_spacing_from_nnunet_plans(plans: dict[str, Any]) -> tuple[float, float, float] | None:
    """``current_spacing`` of the highest plans stage (3d_fullres), as zyx mm."""
    stage_plans = plans.get("plans_per_stage") or {}
    if not stage_plans:
        return None
    stage = max(stage_plans.keys())
    cfg = stage_plans[stage] or {}
    cur = cfg.get("current_spacing")
    if cur is None:
        return None
    vals = [float(v) for v in list(cur)]
    if len(vals) != 3:
        return None
    # nnU-Net stores spacing in transposed axis order; Task006 uses identity
    # transpose_forward → already (z, y, x).
    return (vals[0], vals[1], vals[2])


def _zoom_zyx(
    vol: np.ndarray, new_shape: tuple[int, int, int] | np.ndarray, *, order: int
) -> np.ndarray:
    try:
        from scipy.ndimage import zoom
    except ImportError as exc:
        raise RuntimeError(
            "scipy is required for CT resampling (pip install scipy)"
        ) from exc
    vol = np.asarray(vol, dtype=np.float32)
    new_shape = tuple(int(max(1, v)) for v in new_shape)
    if tuple(vol.shape) == new_shape:
        return vol
    factors = [ns / float(os) for ns, os in zip(new_shape, vol.shape)]
    return zoom(vol, factors, order=int(order), mode="nearest").astype(np.float32)
