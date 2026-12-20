"""LoRA adapters for segmentation fine-tune (Conv3d / Conv2d / Linear).

``--lora R`` freezes the pretrained backbone and trains low-rank updates only.
LoRA ``B`` is zero-initialized so the wrapped net matches the catalog model
until adapters are trained.
"""

from __future__ import annotations

from typing import Any

_LORA_MARK = "lora_"


def apply_lora(model: Any, rank: int, *, alpha: float | None = None) -> Any:
    """Wrap Conv/Linear layers with LoRA of rank ``rank``; freeze base weights."""
    import torch.nn as nn

    global LoRAConv3d, LoRAConv2d, LoRALinear
    LoRAConv3d, LoRAConv2d, LoRALinear = _make_lora_modules()

    r = int(rank)
    if r < 1:
        raise ValueError(f"LoRA rank must be >= 1; got {rank}")
    scale_alpha = float(alpha) if alpha is not None else float(r)
    _wrap_children(model, r=r, alpha=scale_alpha, parent_cls=(nn.Conv3d, nn.Conv2d, nn.Linear))
    _move_lora_with_backbone(model)
    mark_only_lora_trainable(model)
    return model


def mark_only_lora_trainable(model: Any) -> tuple[int, int]:
    """Freeze all params except LoRA A/B. Returns ``(n_trainable, n_total)``."""
    n_train = 0
    n_total = 0
    for name, p in model.named_parameters():
        n_total += 1
        train = _LORA_MARK in name
        p.requires_grad = bool(train)
        if train:
            n_train += 1
    return n_train, n_total


def is_lora_checkpoint(blob: Any) -> bool:
    if not isinstance(blob, dict):
        return False
    if int(blob.get("lora_rank") or 0) > 0:
        return True
    sd = blob.get("state_dict") if isinstance(blob.get("state_dict"), dict) else blob
    if not isinstance(sd, dict):
        return False
    return any(_LORA_MARK in str(k) for k in sd)


def lora_rank_from_checkpoint(blob: Any) -> int:
    if isinstance(blob, dict) and int(blob.get("lora_rank") or 0) > 0:
        return int(blob["lora_rank"])
    sd = None
    if isinstance(blob, dict):
        sd = blob.get("state_dict") if isinstance(blob.get("state_dict"), dict) else blob
    return infer_lora_rank(sd) if isinstance(sd, dict) else 0


def infer_lora_rank(state: dict[str, Any] | None) -> int:
    if not isinstance(state, dict):
        return 0
    for key, val in state.items():
        if str(key).endswith("lora_a.weight") and hasattr(val, "shape") and len(val.shape) >= 1:
            return int(val.shape[0])
    return 0


def apply_lora_if_needed(model: Any, state_or_blob: Any, *, rank: int | None = None) -> Any:
    r = int(rank or 0) or lora_rank_from_checkpoint(
        state_or_blob if isinstance(state_or_blob, dict) else {"state_dict": state_or_blob}
    )
    if r < 1 and isinstance(state_or_blob, dict):
        r = infer_lora_rank(state_or_blob)
    if r < 1:
        return model
    if count_lora_modules(model) == 0:
        apply_lora(model, r)
    else:
        mark_only_lora_trainable(model)
    return model


def count_lora_modules(model: Any) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ in {"LoRAConv3d", "LoRAConv2d", "LoRALinear"}:
            n += 1
    return n


def lora_rank_from_model(model: Any) -> int:
    for name, p in model.named_parameters():
        if str(name).endswith("lora_a.weight") and hasattr(p, "shape") and len(p.shape) >= 1:
            return int(p.shape[0])
    return 0


def zero_lora_delta(model: Any) -> int:
    """Zero LoRA B so a wrapped net matches the frozen backbone."""
    n = 0
    for name, p in model.named_parameters():
        if str(name).endswith("lora_b.weight"):
            p.data.zero_()
            n += 1
    return n


def _module_device_dtype(module: Any) -> tuple[Any, Any] | None:
    for p in module.parameters(recurse=False):
        return p.device, p.dtype
    for p in module.parameters():
        return p.device, p.dtype
    return None


def _place_like(dst: Any, src: Any) -> Any:
    info = _module_device_dtype(src)
    if info is None:
        return dst
    device, dtype = info
    return dst.to(device=device, dtype=dtype)


def _move_lora_with_backbone(model: Any) -> None:
    """New LoRA tensors default to CPU; follow the already-placed backbone."""
    info = None
    for name, p in model.named_parameters():
        if _LORA_MARK not in name:
            info = (p.device, p.dtype)
            break
    if info is None:
        return
    device, dtype = info
    model.to(device=device, dtype=dtype)


def remap_unwrapped_keys(cleaned: dict[str, Any], model_sd: dict[str, Any]) -> dict[str, Any]:
    """Map catalog ``foo.weight`` onto LoRA inner ``foo.conv.weight`` / ``foo.linear.weight``."""
    remapped: dict[str, Any] = {}
    for key, val in cleaned.items():
        if key in model_sd:
            remapped[key] = val
            continue
        parts = str(key).rsplit(".", 1)
        mapped = None
        if len(parts) == 2:
            parent, leaf = parts
            for mid in ("conv", "linear"):
                alt = f"{parent}.{mid}.{leaf}"
                if alt in model_sd:
                    mapped = alt
                    break
        remapped[mapped or key] = val
    return remapped


def _wrap_children(module: Any, *, r: int, alpha: float, parent_cls: tuple) -> None:
    import torch.nn as nn

    for name, child in list(module.named_children()):
        if isinstance(child, parent_cls) and not type(child).__name__.startswith("LoRA"):
            wrapped = _wrap_leaf(child, r=r, alpha=alpha)
            if wrapped is not None:
                setattr(module, name, wrapped)
                continue
        _wrap_children(child, r=r, alpha=alpha, parent_cls=parent_cls)


def _wrap_leaf(layer: Any, *, r: int, alpha: float) -> Any | None:
    import torch.nn as nn

    if isinstance(layer, nn.Conv3d):
        if int(layer.groups) != 1:
            return None
        return LoRAConv3d(layer, r=r, alpha=alpha)  # type: ignore[name-defined]
    if isinstance(layer, nn.Conv2d):
        if int(layer.groups) != 1:
            return None
        return LoRAConv2d(layer, r=r, alpha=alpha)  # type: ignore[name-defined]
    if isinstance(layer, nn.Linear):
        return LoRALinear(layer, r=r, alpha=alpha)  # type: ignore[name-defined]
    return None


def _make_lora_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRAConv3d(nn.Module):
        def __init__(self, conv: nn.Conv3d, *, r: int, alpha: float) -> None:
            super().__init__()
            self.conv = conv
            self.r = int(r)
            self.scaling = float(alpha) / float(r)
            self.lora_a = nn.Conv3d(
                conv.in_channels,
                r,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                bias=False,
            )
            self.lora_b = nn.Conv3d(r, conv.out_channels, kernel_size=1, bias=False)
            self.lora_a = _place_like(self.lora_a, conv)
            self.lora_b = _place_like(self.lora_b, conv)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
            nn.init.zeros_(self.lora_b.weight)
            for p in self.conv.parameters():
                p.requires_grad = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) + self.scaling * self.lora_b(self.lora_a(x))

    class LoRAConv2d(nn.Module):
        def __init__(self, conv: nn.Conv2d, *, r: int, alpha: float) -> None:
            super().__init__()
            self.conv = conv
            self.r = int(r)
            self.scaling = float(alpha) / float(r)
            self.lora_a = nn.Conv2d(
                conv.in_channels,
                r,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                bias=False,
            )
            self.lora_b = nn.Conv2d(r, conv.out_channels, kernel_size=1, bias=False)
            self.lora_a = _place_like(self.lora_a, conv)
            self.lora_b = _place_like(self.lora_b, conv)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
            nn.init.zeros_(self.lora_b.weight)
            for p in self.conv.parameters():
                p.requires_grad = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) + self.scaling * self.lora_b(self.lora_a(x))

    class LoRALinear(nn.Module):
        def __init__(self, linear: nn.Linear, *, r: int, alpha: float) -> None:
            super().__init__()
            self.linear = linear
            self.r = int(r)
            self.scaling = float(alpha) / float(r)
            self.lora_a = nn.Linear(linear.in_features, r, bias=False)
            self.lora_b = nn.Linear(r, linear.out_features, bias=False)
            self.lora_a = _place_like(self.lora_a, linear)
            self.lora_b = _place_like(self.lora_b, linear)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
            nn.init.zeros_(self.lora_b.weight)
            for p in self.linear.parameters():
                p.requires_grad = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) + self.scaling * self.lora_b(self.lora_a(x))

    # Silence unused import if F is unused.
    del F
    return LoRAConv3d, LoRAConv2d, LoRALinear
