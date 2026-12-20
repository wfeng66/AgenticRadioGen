"""Load native VoxTell for the shared fine-tune loop.

VoxTell is a free-text 3D segmentor. Soft-loading its weights into a generic
UNet is invalid, so this helper rebuilds ``VoxTellModel`` and wraps it to emit
2-class logits for DiceCE / argmax.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_radiogen.util.progress import log

_VOXTELL_PATCH = (192, 192, 192)


def load_voxtell_for_finetune(
    ckpt_path: Path,
    *,
    device,
    verbose: bool = True,
    prompt: str | None = None,
    load_weights: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Build VoxTell, load catalog / FT weights, wrap for binary DiceCE."""
    from agentic_radiogen.imaging.tumor_models.voxtell import (
        ensure_voxtell_runtime,
        model_dir_from_checkpoint,
        voxtell_prompt,
    )

    ensure_voxtell_runtime(verbose=verbose, allow_install=True)
    ckpt_path = Path(ckpt_path).expanduser().resolve()
    text = (prompt or voxtell_prompt()).strip() or "lung tumor"
    model_dir = model_dir_from_checkpoint(ckpt_path)

    network = _build_voxtell_network(model_dir)
    embedding = _prompt_embedding(text, device=device, verbose=verbose)
    agentic = _is_agentic_voxtell_ckpt(ckpt_path)
    if load_weights and not agentic:
        _load_catalog_weights(network, ckpt_path, verbose=verbose)
    model = _VoxTellBinarySeg(network, text_embedding=embedding)
    if load_weights and agentic:
        _load_state_into_module(model, ckpt_path, map_location=device, verbose=verbose)
    model = model.to(device)

    meta = {
        "patch_size": _VOXTELL_PATCH,
        "prompt": text,
        "architecture": "VoxTellModel",
        "target_spacing_zyx": None,
        "intensity": None,
        "model_dir": str(model_dir),
    }
    log(
        f"[finetune] VoxTell native network loaded "
        f"(prompt={text!r}, patch_size={_VOXTELL_PATCH}) from {ckpt_path}",
        enabled=verbose,
    )
    return model, meta


def _build_voxtell_network(model_dir: Path):
    import pydoc

    import torch
    from voxtell.model.voxtell_model import VoxTellModel

    plans_path = Path(model_dir) / "plans.json"
    if not plans_path.is_file():
        raise FileNotFoundError(f"VoxTell plans.json missing: {plans_path}")
    import json

    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    cfg = plans["configurations"]["3d_fullres"]
    arch_kwargs = dict(cfg["architecture"]["arch_kwargs"])
    for key in cfg["architecture"].get("_kw_requires_import") or []:
        if arch_kwargs.get(key) is not None:
            arch_kwargs[key] = pydoc.locate(arch_kwargs[key])
    network = VoxTellModel(
        input_channels=1,
        **arch_kwargs,
        decoder_layer=4,
        text_embedding_dim=2560,
        num_maskformer_stages=5,
        num_heads=32,
        query_dim=2048,
        project_to_decoder_hidden_dim=2048,
        deep_supervision=False,
    )
    network.eval()
    del torch
    return network


def _load_catalog_weights(network, ckpt_path: Path, *, verbose: bool) -> None:
    import torch

    path = Path(ckpt_path)
    # Pristine copies keep the catalog filename plus .pristine.
    load_path = path
    if path.name.endswith(".pristine"):
        load_path = path
    try:
        blob = torch.load(str(load_path), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(load_path), map_location="cpu")
    weights = blob
    if isinstance(blob, dict):
        if isinstance(blob.get("network_weights"), dict):
            weights = blob["network_weights"]
        elif isinstance(blob.get("state_dict"), dict):
            weights = blob["state_dict"]
    if not isinstance(weights, dict):
        raise RuntimeError(f"Cannot interpret VoxTell checkpoint: {ckpt_path}")
    cleaned = {
        (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
        for k, v in weights.items()
        if hasattr(v, "shape")
    }
    # Catalog keys are unprefixed; wrapper keys start with voxtell.
    if any(k.startswith("voxtell.") for k in cleaned):
        cleaned = {
            k[len("voxtell.") :]: v
            for k, v in cleaned.items()
            if k.startswith("voxtell.")
        }
    missing, unexpected = network.load_state_dict(cleaned, strict=False)
    n_model = len(network.state_dict())
    n_matched = n_model - len(missing)
    frac = float(n_matched) / float(max(n_model, 1))
    log(
        f"[finetune] Loaded VoxTell catalog weights from {ckpt_path}: "
        f"matched≈{n_matched}/{n_model} ({frac:.1%}) "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if frac < 0.5:
        raise RuntimeError(
            f"VoxTell weight overlap <50% for {ckpt_path} "
            f"({n_matched}/{n_model}). Check the checkpoint path."
        )


def _prompt_embedding(prompt: str, *, device, verbose: bool):
    import numpy as np
    import torch

    from agentic_radiogen.imaging.tumor_models.voxtell import (
        ensure_voxtell_embeddings,
    )

    key = prompt.strip().lower()
    bank_path = ensure_voxtell_embeddings(verbose=verbose, allow_download=True)
    vec = None
    if bank_path is not None:
        with np.load(str(bank_path), allow_pickle=False) as data:
            labels = [str(x).lower() for x in data["labels"]]
            embeddings = data["embeddings"]
        lookup = {lab: embeddings[i] for i, lab in enumerate(labels)}
        for cand in (key, "lung tumor", "lung cancer", "lung lesion", "lung nodule"):
            if cand in lookup:
                vec = np.asarray(lookup[cand], dtype=np.float32)
                if cand != key:
                    log(
                        f"[finetune] VoxTell prompt {prompt!r} missing from bank; "
                        f"using {cand!r}",
                        enabled=verbose,
                    )
                break
    if vec is None:
        vec = _embed_with_qwen(key, device=device, verbose=verbose)
    tensor = torch.from_numpy(np.asarray(vec, dtype=np.float32)).view(1, 1, -1)
    return tensor


def _embed_with_qwen(prompt: str, *, device, verbose: bool):
    log(
        "[finetune] VoxTell prompt not in the embedding bank; "
        "loading Qwen3-Embedding-4B (large download / VRAM)…",
        enabled=verbose,
    )
    from voxtell.inference.predictor import VoxTellPredictor

    predictor = VoxTellPredictor(
        device=device,
        use_precomputed_embeddings=False,
    )
    emb = predictor.embed_text_prompts([prompt])
    return emb.detach().float().cpu().numpy().reshape(-1)


def _VoxTellBinarySeg(network: Any, *, text_embedding) -> Any:
    import torch
    import torch.nn as nn

    class VoxTellBinarySeg(nn.Module):
        """Text-prompt VoxTell → 2-channel logits (bg, fg) for DiceCE."""

        def __init__(self) -> None:
            super().__init__()
            self.voxtell = network
            self.register_buffer("text_embedding", text_embedding.float())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 5:
                raise ValueError(f"Expected x (B,1,Z,Y,X); got {tuple(x.shape)}")
            emb = self.text_embedding
            if emb.shape[0] != x.shape[0]:
                emb = emb[:1].expand(x.shape[0], -1, -1)
            logits = self.voxtell(x, emb.to(device=x.device, dtype=x.dtype))
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            if logits.ndim != 5:
                raise RuntimeError(
                    f"Unexpected VoxTell logits shape {tuple(logits.shape)}"
                )
            fg = logits[:, :1]
            return torch.cat([-fg, fg], dim=1)

    return VoxTellBinarySeg()


def _is_agentic_voxtell_ckpt(path: Path) -> bool:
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
    if str(blob.get("model") or "") in {"voxtell", "voxtell_v1", "vox_tell"}:
        return True
    sd = blob.get("state_dict") or blob
    return isinstance(sd, dict) and any(str(k).startswith("voxtell.") for k in sd)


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
        raise RuntimeError(f"Cannot interpret VoxTell fine-tune checkpoint: {ckpt_path}")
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
        f"[finetune] Loaded VoxTell FT weights from {ckpt_path}: "
        f"matched≈{n_matched}/{n_model} ({frac:.1%}) "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        enabled=verbose,
    )
    if frac < 0.5:
        raise RuntimeError(
            f"VoxTell FT weight overlap <50% for {ckpt_path} "
            f"({n_matched}/{n_model})."
        )
