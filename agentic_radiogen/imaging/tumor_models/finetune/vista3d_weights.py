"""Load native MONAI VISTA-3D for the shared fine-tune loop.

VISTA-3D is a class-prompted foundation model (``vista3d132``). Soft-loading its
weights into a generic MONAI ``UNet`` is invalid, so this helper rebuilds the
native network and wraps it to emit 2-class logits compatible with the existing
DiceCE / argmax training and eval path.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agentic_radiogen.util.progress import log

# Default lung-tumor class in docs/labels.json (override via env).
_DEFAULT_LUNG_TUMOR = 23
_VISTA_PATCH = (128, 128, 128)


def vista3d_class_id() -> int:
    env = (os.environ.get("AGENTIC_RADIOGEN_VISTA3D_LABEL") or "").strip()
    if env:
        try:
            return int(env.split(",")[0].strip())
        except ValueError:
            pass
    return int(_DEFAULT_LUNG_TUMOR)


def load_vista3d_for_finetune(
    ckpt_path: Path,
    *,
    device,
    verbose: bool = True,
    class_id: int | None = None,
    load_weights: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Build ``vista3d132``, load catalog / FT weights, wrap for binary DiceCE.

    Returns ``(model, meta)`` where ``meta`` includes ``patch_size`` (z,y,x).
    """
    try:
        from monai.networks.nets import vista3d132
    except ImportError as exc:
        raise RuntimeError(
            "MONAI with VISTA-3D support is required for --model vista3d. "
            "Install: pip install 'monai[nibabel]'"
        ) from exc

    ckpt_path = Path(ckpt_path).expanduser().resolve()
    class_index = int(class_id if class_id is not None else vista3d_class_id())

    # Agentic fine-tune dumps store the wrapper ``vista.*`` state_dict.
    if _is_agentic_vista_ckpt(ckpt_path) or not load_weights:
        model = _Vista3dBinarySeg(vista3d132(in_channels=1), class_id=class_index)
        if load_weights:
            _load_state_into_module(
                model, ckpt_path, map_location=device, verbose=verbose
            )
        model = model.to(device)
    else:
        inner = vista3d132(in_channels=1)
        if load_weights:
            _load_state_into_module(
                inner, ckpt_path, map_location="cpu", verbose=verbose
            )
        model = _Vista3dBinarySeg(inner, class_id=class_index).to(device)

    from agentic_radiogen.imaging.ct_preprocess import (
        VISTA_HU_MAX,
        VISTA_HU_MIN,
        VISTA_RESAMPLE_SPACING_ZYX,
    )

    meta = {
        "patch_size": _VISTA_PATCH,
        "class_id": class_index,
        "architecture": "vista3d132",
        "target_spacing_zyx": VISTA_RESAMPLE_SPACING_ZYX,
        "vista_hu_range": (VISTA_HU_MIN, VISTA_HU_MAX),
        "intensity": None,
    }
    log(
        f"[finetune] VISTA-3D native network loaded "
        f"(class_id={class_index}, patch_size={_VISTA_PATCH}) from {ckpt_path}",
        enabled=verbose,
    )
    return model, meta


def _Vista3dBinarySeg(vista: Any, *, class_id: int) -> Any:
    """Factory: avoids importing torch.nn at module import time."""
    import torch
    import torch.nn as nn

    class Vista3dBinarySeg(nn.Module):
        """VISTA class-prompt forward → 2-channel logits (bg, fg) for DiceCE."""

        def __init__(self) -> None:
            super().__init__()
            self.vista = vista
            self.class_id = int(class_id)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 5:
                raise ValueError(f"Expected x (B,1,Z,Y,X); got {tuple(x.shape)}")
            outputs: list[torch.Tensor] = []
            for i in range(int(x.shape[0])):
                class_vector = torch.tensor(
                    [[self.class_id]], device=x.device, dtype=torch.long
                )
                # Auto (class-prompt) only — recommended drop_point_prob=1 finetune.
                logits = self.vista(x[i : i + 1], class_vector=class_vector)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                if logits.ndim != 5:
                    raise RuntimeError(
                        f"Unexpected VISTA-3D logits shape {tuple(logits.shape)}"
                    )
                # [n_obj, 1, Z, Y, X] or [1, n_obj, Z, Y, X]
                if logits.shape[0] == 1 and logits.shape[1] >= 1:
                    fg = logits[:, :1]
                else:
                    fg = logits[:1]
                outputs.append(torch.cat([-fg, fg], dim=1))
            return torch.cat(outputs, dim=0)

    return Vista3dBinarySeg()


def _is_agentic_vista_ckpt(path: Path) -> bool:
    try:
        import torch

        try:
            blob = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(str(path), map_location="cpu")
    except Exception:
        return False
    if not isinstance(blob, dict):
        return False
    if str(blob.get("model") or "") in {
        "monai_vista3d",
        "vista3d",
        "vista_3d",
        "vista-3d",
    }:
        return True
    sd = blob.get("state_dict") or blob
    return isinstance(sd, dict) and any(str(k).startswith("vista.") for k in sd)


def _load_state_into_module(
    module: Any,
    ckpt_path: Path,
    *,
    map_location,
    verbose: bool,
) -> None:
    import torch

    try:
        blob = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt_path), map_location=map_location)
    if isinstance(blob, dict):
        if "state_dict" in blob and isinstance(blob["state_dict"], dict):
            blob = blob["state_dict"]
        else:
            for key in ("model", "network", "model_state_dict"):
                if key in blob and isinstance(blob[key], dict):
                    # Skip if "model" is our string metadata field.
                    sample = next(iter(blob[key].values()), None)
                    if hasattr(sample, "shape"):
                        blob = blob[key]
                        break
    if not isinstance(blob, dict):
        raise RuntimeError(f"Cannot interpret VISTA-3D checkpoint: {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
        for k, v in blob.items()
        if hasattr(v, "shape")
    }
    model_sd = module.state_dict()
    has_vista_dst = any(k.startswith("vista.") for k in model_sd)
    has_vista_src = any(k.startswith("vista.") for k in cleaned)
    if has_vista_dst and not has_vista_src:
        cleaned = {f"vista.{k}": v for k, v in cleaned.items()}
    elif (not has_vista_dst) and has_vista_src:
        cleaned = {
            k[len("vista.") :]: v for k, v in cleaned.items() if k.startswith("vista.")
        }

    matched = {
        k: v
        for k, v in cleaned.items()
        if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape)
    }
    missing, unexpected = module.load_state_dict(cleaned, strict=False)
    frac = float(len(matched)) / float(max(len(model_sd), 1))
    log(
        f"[finetune] Loaded VISTA-3D weights from {ckpt_path}: "
        f"shape_matched={len(matched)}/{len(model_sd)} ({frac:.1%}) "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if frac < 0.5:
        raise RuntimeError(
            f"VISTA-3D weight overlap <50% for {ckpt_path} "
            f"({len(matched)}/{len(model_sd)}). Check the checkpoint path."
        )
