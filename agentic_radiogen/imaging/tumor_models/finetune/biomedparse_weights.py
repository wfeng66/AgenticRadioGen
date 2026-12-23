"""Load native BiomedParse v2 for the shared fine-tune loop.

BiomedParse v2 is a text-prompted slice-wise 3D segmentor. Soft-loading its
weights into a generic UNet is invalid, so this helper rebuilds the Hydra
model and wraps it to emit 2-class 3D logits for DiceCE / argmax.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from agentic_radiogen.util.progress import log

# Official 3D inference resizes in-plane slices to 512. Keep a short z patch
# so the shared 3D train loop stays within typical GPU memory.
_BIOMEDPARSE_PATCH = (16, 512, 512)
_SLICE_BATCH = 4
# After the encoder unfreezes, FocalNet stores 512x512 activations. One slice
# per train step plus activation checkpointing keeps that graph inside ~48 GB.
_TRAIN_SLICE_BATCH = 1


def load_biomedparse_for_finetune(
    ckpt_path: Path,
    *,
    device,
    verbose: bool = True,
    prompt: str | None = None,
    load_weights: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Build BiomedParse v2, load catalog / FT weights, wrap for binary DiceCE."""
    from agentic_radiogen.imaging.tumor_models.biomedparse_v2 import (
        biomedparse_prompt,
        ensure_biomedparse_runtime,
        ensure_biomedparse_v2,
        import_biomedparse_pixel_decoder,
    )

    ckpt_path = Path(ckpt_path).expanduser().resolve()
    text = (prompt or biomedparse_prompt()).strip() or "lung tumor"
    ensure_biomedparse_runtime(verbose=verbose, allow_install=True)
    code_root, catalog_ckpt = ensure_biomedparse_v2(
        verbose=verbose, allow_download=True
    )
    _ensure_repo_on_path(code_root)
    import_biomedparse_pixel_decoder(code_root)

    inner = _build_biomedparse_model(code_root)
    agentic = _is_agentic_biomedparse_ckpt(ckpt_path)
    if load_weights and not agentic:
        src = ckpt_path if ckpt_path.is_file() else catalog_ckpt
        inner.load_pretrained(_catalog_ckpt_for_load(src, catalog_ckpt))
    model = _BiomedParseBinarySeg(inner, prompt=text)
    if load_weights and agentic:
        _load_state_into_module(model, ckpt_path, map_location=device, verbose=verbose)
    model = model.to(device)

    meta = {
        "patch_size": _BIOMEDPARSE_PATCH,
        "prompt": text,
        "architecture": "BiomedParseModel",
        "target_spacing_zyx": None,
        "intensity": None,
        "code_root": str(code_root),
    }
    log(
        f"[finetune] BiomedParse v2 native network loaded "
        f"(prompt={text!r}, patch_size={_BIOMEDPARSE_PATCH}) from {ckpt_path}",
        enabled=verbose,
    )
    return model, meta


def _catalog_ckpt_for_load(path: Path, fallback: Path) -> Path:
    path = Path(path)
    if path.name.endswith(".pristine"):
        # load_pretrained uses suffix to choose safetensors vs torch; strip it.
        stripped = path.with_name(path.name[: -len(".pristine")])
        if stripped.is_file():
            return stripped
        # Fall back to the pristine bytes via a temp-less path: copy not needed
        # if we pass the original catalog file.
        if fallback.is_file():
            return fallback
    return path if path.is_file() else fallback


def _ensure_repo_on_path(code_root: Path) -> None:
    from agentic_radiogen.imaging.tumor_models.biomedparse_v2 import (
        prepare_biomedparse_imports,
    )

    prepare_biomedparse_imports(code_root)


def _build_biomedparse_model(code_root: Path):
    try:
        import hydra
        from hydra import compose
        from hydra.core.global_hydra import GlobalHydra
    except ImportError as exc:
        raise RuntimeError(
            "BiomedParse v2 requires hydra-core, fvcore, timm, transformers. "
            "Install: pip install hydra-core fvcore timm transformers safetensors"
        ) from exc

    config_dir = str((Path(code_root) / "configs" / "model").resolve())
    GlobalHydra.instance().clear()
    hydra.initialize_config_dir(config_dir=config_dir, version_base=None)
    cfg = compose(config_name="biomedparse_3D")
    model = hydra.utils.instantiate(cfg, _convert_="object")
    GlobalHydra.instance().clear()
    return model


def _BiomedParseBinarySeg(network: Any, *, prompt: str) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BiomedParseBinarySeg(nn.Module):
        """Slice-wise BiomedParse → 2-channel 3D logits (bg, fg) for DiceCE."""

        def __init__(self) -> None:
            super().__init__()
            self.biomedparse = network
            self.prompt = str(prompt)
            self.slice_batch_size = int(_SLICE_BATCH)
            self.train_slice_batch_size = int(_TRAIN_SLICE_BATCH)
            self._batch_prompts: list[str] | None = None
            self._mem_logged = False

        def set_prompt(self, prompt: str) -> None:
            self.set_prompts([prompt])

        def set_prompts(self, prompts) -> None:
            self._batch_prompts = [str(p).strip() or self.prompt for p in prompts]

        def precompute_prompts(self, prompts) -> None:
            del prompts

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 5:
                raise ValueError(f"Expected x (B,1,Z,Y,X); got {tuple(x.shape)}")
            train_encoder = bool(
                self.training
                and torch.is_grad_enabled()
                and _backbone_requires_grad(self.biomedparse)
            )
            _set_backbone_activation_checkpoint(self.biomedparse, train_encoder)
            if train_encoder and not self._mem_logged:
                log(
                    "[finetune] BiomedParse encoder training uses slice batch "
                    f"{self.train_slice_batch_size} and activation checkpointing",
                    enabled=True,
                )
                self._mem_logged = True
            outs: list[torch.Tensor] = []
            for i in range(int(x.shape[0])):
                prompt = self.prompt
                if self._batch_prompts:
                    prompt = self._batch_prompts[min(i, len(self._batch_prompts) - 1)]
                fg = self._forward_volume(x[i, 0], prompt=prompt)
                outs.append(torch.cat([-fg, fg], dim=0).unsqueeze(0))
            return torch.cat(outs, dim=0)

        def _slice_step(self) -> int:
            if self.training and torch.is_grad_enabled() and _backbone_requires_grad(
                self.biomedparse
            ):
                return max(1, int(self.train_slice_batch_size))
            return max(1, int(self.slice_batch_size))

        def _predict_chunk(
            self,
            sl: torch.Tensor,
            grounding_tokens: torch.Tensor,
            class_emb: torch.Tensor,
            prompt_features: dict[str, Any],
        ) -> torch.Tensor:
            net = self.biomedparse
            sl = (sl - net.pixel_mean.mean()) / net.pixel_std.mean()
            feats = dict(prompt_features)
            feats["grounding_tokens"] = grounding_tokens
            feats["class_emb"] = class_emb
            embedding = net.backbone(sl)
            outputs = net.sem_seg_head.forward(
                image_features=embedding, prompt_features=feats
            )
            pred = outputs["pred_gmasks"]
            edge_q = int(getattr(net, "edge_queries", 0) or 0)
            if edge_q > 0:
                pred = pred[:, :-edge_q]
            if bool(getattr(net, "convolute_outputs", False)):
                sl_rep = sl.repeat_interleave(
                    feats["num_prompts"][: int(sl.shape[0])].to(sl.device), dim=0
                )
                pred = net.convolution_procedure(sl_rep, pred)
            else:
                pred = pred.mean(dim=1, keepdim=True)
            return pred

        def _forward_volume(self, vol: torch.Tensor, *, prompt: str | None = None) -> torch.Tensor:
            # vol: (Z,Y,X) intensities in BiomedParse [0, 255] scale.
            z, y, x = (int(v) for v in vol.shape)
            image = vol.unsqueeze(0)  # 1, Z, Y, X  (channel, D, H, W)
            image1 = torch.cat((image[:, 1:2], image[:, :-1]), dim=1)
            image2 = torch.cat((image[:, 1:], image[:, -2:-1]), dim=1)
            rgb = torch.cat((image, image1, image2), dim=0).transpose(0, 1)  # D,3,H,W
            if rgb.shape[-2:] != (512, 512):
                rgb = F.interpolate(
                    rgb, size=(512, 512), mode="bilinear", align_corners=False
                )

            net = self.biomedparse
            # Prompts are conditioning. Keep the language encoder out of the
            # segmentation graph so unfrozen FocalNet activations fit in memory.
            with torch.no_grad():
                prompt_features = net.sem_seg_head.encode_prompts(
                    text=[prompt or self.prompt], eval=not self.training
                )
            prompt_features = _detach_prompt_features(prompt_features)
            n_slices = int(rgb.shape[0])
            p = int(prompt_features["num_prompts"][0])
            base_tokens = prompt_features["grounding_tokens"]
            base_class = prompt_features["class_emb"]
            slice_step = self._slice_step()
            use_ckpt = bool(
                self.training
                and torch.is_grad_enabled()
                and _backbone_requires_grad(net)
            )
            masks: list[torch.Tensor] = []
            start = 0
            while start < n_slices:
                end = min(start + slice_step, n_slices)
                sl = rgb[start:end]
                bs = end - start
                grounding = base_tokens.repeat(1, bs, 1)
                class_emb = base_class.repeat(bs, 1)
                if bs < slice_step:
                    n_tok = bs * p
                    grounding = grounding[:, :n_tok]
                    class_emb = class_emb[:n_tok]
                if use_ckpt:
                    pred = torch.utils.checkpoint.checkpoint(
                        self._predict_chunk,
                        sl,
                        grounding,
                        class_emb,
                        prompt_features,
                        use_reentrant=False,
                    )
                else:
                    pred = self._predict_chunk(
                        sl, grounding, class_emb, prompt_features
                    )
                masks.append(pred)
                start += slice_step

            pred_gmasks = torch.cat(masks, dim=0)  # D, 1, h, w
            pred_gmasks = pred_gmasks.view(n_slices, p, pred_gmasks.shape[-2], pred_gmasks.shape[-1])
            fg = pred_gmasks[:, 0]  # D, h, w
            fg = F.interpolate(
                fg.unsqueeze(0).unsqueeze(0),
                size=(z, y, x),
                mode="trilinear",
                align_corners=False,
            )[0]
            return fg

    return BiomedParseBinarySeg()


def _backbone_requires_grad(net: Any) -> bool:
    backbone = getattr(net, "backbone", None)
    if backbone is None:
        return False
    return any(p.requires_grad for p in backbone.parameters())


def _set_backbone_activation_checkpoint(net: Any, enabled: bool) -> int:
    """Turn FocalNet block checkpointing on only while the encoder trains."""
    backbone = getattr(net, "backbone", None)
    if backbone is None:
        return 0
    n = 0
    for mod in backbone.modules():
        if hasattr(mod, "use_checkpoint"):
            mod.use_checkpoint = bool(enabled)
            n += 1
    return n


def _detach_prompt_features(features: Any) -> Any:
    if isinstance(features, dict):
        return {k: _detach_prompt_features(v) for k, v in features.items()}
    if isinstance(features, (list, tuple)):
        seq = [_detach_prompt_features(v) for v in features]
        return type(features)(seq)
    detach = getattr(features, "detach", None)
    if callable(detach):
        return detach()
    return features


def _is_agentic_biomedparse_ckpt(path: Path) -> bool:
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
        "biomedparse",
        "biomedparse_v2",
        "biomedparse-v2",
        "biomed_parse",
    }:
        return True
    sd = blob.get("state_dict") or blob
    return isinstance(sd, dict) and any(
        str(k).startswith("biomedparse.") for k in sd
    )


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
    if isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        blob = blob["state_dict"]
    if not isinstance(blob, dict):
        raise RuntimeError(
            f"Cannot interpret BiomedParse fine-tune checkpoint: {ckpt_path}"
        )
    cleaned = {
        (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
        for k, v in blob.items()
        if hasattr(v, "shape")
    }
    missing, unexpected = module.load_state_dict(cleaned, strict=False)
    n_model = len(module.state_dict())
    n_matched = n_model - len(missing)
    frac = float(n_matched) / float(max(n_model, 1))
    log(
        f"[finetune] Loaded BiomedParse FT weights from {ckpt_path}: "
        f"matched≈{n_matched}/{n_model} ({frac:.1%}) "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if frac < 0.5:
        raise RuntimeError(
            f"BiomedParse FT weight overlap <50% for {ckpt_path} "
            f"({n_matched}/{n_model})."
        )
