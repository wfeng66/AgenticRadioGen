"""Run segmentation from an AgenticRadioGen fine-tune checkpoint (``--seg-ckpt``).

Fine-tune ``--out-ckpt`` files store ``state_dict`` plus metadata
(``model``, ``backend``, ``pretrained``). Inference rebuilds the catalog
architecture (plans next to ``pretrained``) and loads the fine-tuned weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentic_radiogen.util.progress import log


def resolve_local_path(path: Path | str) -> Path:
    """Map WSL ``/mnt/<drive>/...`` paths to Windows when needed."""
    raw = str(path).replace("\\", "/")
    p = Path(path).expanduser()
    if p.exists():
        return p.resolve()
    if raw.startswith("/mnt/") and len(raw) > 7 and raw[5].isalpha() and raw[6] == "/":
        drive = raw[5].upper()
        mapped = Path(f"{drive}:/") / raw[7:]
        if mapped.exists():
            return mapped.resolve()
    return p


def load_checkpoint_blob(ckpt_path: Path) -> dict[str, Any]:
    import torch

    path = resolve_local_path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"--seg-ckpt not found: {path}")
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(path), map_location="cpu")
    if not isinstance(blob, dict):
        raise ValueError(f"--seg-ckpt is not a dict checkpoint: {path}")
    return blob


def is_agentic_finetune_blob(blob: dict[str, Any]) -> bool:
    return (
        isinstance(blob.get("state_dict"), dict)
        and blob.get("backend") is not None
        and blob.get("pretrained") is not None
    )


def resolve_arch_checkpoint(
    blob: dict[str, Any],
    *,
    force_model_id: str | None = None,
) -> tuple[Path, str, str]:
    """Return ``(arch_ckpt, model_id, backend)`` used to rebuild the network."""
    model_id = str(
        force_model_id or blob.get("model") or ""
    ).strip() or "nnunet_msd_lung"
    backend = str(blob.get("backend") or "").strip().lower()
    if not backend:
        backend = "nnunet" if "nnunet" in model_id.lower() else "monai"

    pretrained_raw = blob.get("pretrained")
    candidates: list[Path] = []
    if pretrained_raw:
        candidates.append(resolve_local_path(str(pretrained_raw)))

    # Fall back to catalog pristine / fold checkpoint for this model.
    try:
        from agentic_radiogen.imaging.tumor_models.finetune.base import FineTuneConfig
        from agentic_radiogen.imaging.tumor_models.finetune.resolve import (
            resolve_catalog_pretrained,
        )

        cfg = FineTuneConfig(
            model=model_id,
            dataset="unused",
            data_path=Path("."),
            out_ckpt=Path("outputs") / "finetune" / "_seg_ckpt_probe.pt",
            allow_download=True,
            dry_run=True,
        )
        candidates.append(resolve_catalog_pretrained(cfg, verbose=False))
    except Exception:
        pass

    for cand in candidates:
        if cand is not None and Path(cand).is_file():
            return Path(cand), model_id, backend
    raise FileNotFoundError(
        f"Cannot resolve architecture checkpoint for --seg-ckpt "
        f"(model={model_id!r}). Set --seg-model and ensure catalog weights "
        f"exist under data_cache/seg_models/."
    )


def extract_state_dict(blob: dict[str, Any]) -> dict[str, Any]:
    if isinstance(blob.get("state_dict"), dict):
        src = blob["state_dict"]
    else:
        src = blob
        for key in ("model_state_dict", "network", "model"):
            if key in blob and isinstance(blob[key], dict):
                # Prefer nested weight dicts; skip string metadata "model".
                sample = next(iter(blob[key].values()), None)
                if hasattr(sample, "shape"):
                    src = blob[key]
                    break
    cleaned: dict[str, Any] = {}
    for k, v in src.items():
        nk = k[len("module.") :] if isinstance(k, str) and k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def run_seg_checkpoint_mask(
    volume: np.ndarray,
    ckpt_path: Path | str,
    *,
    spacing_zyx: tuple[float, float, float] | None = None,
    force_model_id: str | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, str, str]:
    """Return ``(mask, backend_label, model_id)`` from a fine-tuned checkpoint."""
    del spacing_zyx  # reserved for future resampling; volumes are already zyx
    path = resolve_local_path(ckpt_path)
    blob = load_checkpoint_blob(path)

    if is_agentic_finetune_blob(blob):
        arch_ckpt, model_id, backend = resolve_arch_checkpoint(
            blob, force_model_id=force_model_id
        )
        state = extract_state_dict(blob)
    else:
        # Native nnU-Net / raw state_dict: architecture + weights from this file.
        model_id = (force_model_id or "nnunet_msd_lung").strip() or "nnunet_msd_lung"
        backend = "nnunet" if "nnunet" in model_id.lower() else "monai"
        arch_ckpt = path
        state = extract_state_dict(blob)

    log(
        f"[seg-ckpt] Loading fine-tuned weights from {path.name} "
        f"(model={model_id}, backend={backend}, arch={arch_ckpt.name})",
        enabled=verbose,
    )

    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    if backend in {"nnunet", "nnunetv1", "nnunet-v1"}:
        mask = _predict_nnunet(
            volume,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
        )
    elif backend in {"monai", "monai_vista3d", "monai_bundle"}:
        mask = _predict_monai_unet(
            volume,
            arch_ckpt=arch_ckpt,
            state=state,
            device=torch_device,
            verbose=verbose,
        )
    else:
        raise ValueError(
            f"Unsupported fine-tune backend '{backend}' in --seg-ckpt. "
            "Supported: nnunet, monai."
        )

    label = f"finetune:{path.name}"
    return np.asarray(mask, dtype=bool), label, model_id


def _predict_nnunet(
    volume: np.ndarray,
    *,
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
) -> np.ndarray:
    from agentic_radiogen.imaging.tumor_models.finetune.nnunet_weights import (
        load_nnunet_v1_network,
        normalize_ct_volume,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    import torch

    model, meta = load_nnunet_v1_network(arch_ckpt, device=device, verbose=verbose)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    n_loaded = n_model - len(missing)
    log(
        f"[seg-ckpt] Applied fine-tuned state_dict "
        f"loaded={n_loaded}/{n_model} missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if n_loaded / max(n_model, 1) < 0.5:
        raise RuntimeError(
            f"Fine-tuned weight overlap too low ({n_loaded}/{n_model}); "
            "check --seg-ckpt matches --seg-model / architecture."
        )

    model.eval()
    patch_size = tuple(meta.get("patch_size") or (80, 192, 160))
    intensity = meta.get("intensity")
    image = normalize_ct_volume(np.asarray(volume, dtype=np.float32), intensity)
    x = torch.from_numpy(image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=patch_size, overlap=0.5
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(bool)
    return pred


def _predict_monai_unet(
    volume: np.ndarray,
    *,
    arch_ckpt: Path,
    state: dict[str, Any],
    device,
    verbose: bool,
) -> np.ndarray:
    del arch_ckpt
    import torch
    from monai.networks.nets import UNet

    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        sliding_window_inference,
    )

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    n_loaded = n_model - len(missing)
    log(
        f"[seg-ckpt] MONAI UNet fine-tuned load "
        f"loaded={n_loaded}/{n_model} missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    model.eval()
    image = np.asarray(volume, dtype=np.float32)
    mu = float(image.mean())
    sd = float(image.std())
    if sd > 1e-6:
        image = (image - mu) / sd
    else:
        image = image - mu
    x = torch.from_numpy(image[None, None]).float().to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            model, x, patch_size=(96, 96, 96), overlap=0.5
        )
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        pred = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(bool)
    return pred
