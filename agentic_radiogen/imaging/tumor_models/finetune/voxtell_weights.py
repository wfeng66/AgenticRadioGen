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
    alias_prompts = {
        "lung tumor",
        "lung cancer",
        "lung lesion",
        "lung nodule",
    }
    embedding = _prompt_embedding(
        text,
        device=device,
        verbose=verbose,
        allow_fallback=text.strip().lower() in alias_prompts,
    )
    agentic = _is_agentic_voxtell_ckpt(ckpt_path)
    if load_weights and not agentic:
        _load_catalog_weights(network, ckpt_path, verbose=verbose)
    model = _VoxTellBinarySeg(
        network, text_embedding=embedding, device=device, verbose=verbose
    )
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


_QWEN_PREDICTOR = None
_DISK_EMBED_CACHE: dict[str, Any] | None = None


def _prompt_embedding(
    prompt: str,
    *,
    device,
    verbose: bool,
    allow_fallback: bool = True,
):
    import numpy as np
    import torch

    from agentic_radiogen.imaging.tumor_models.voxtell import (
        ensure_voxtell_embeddings,
    )

    key = prompt.strip().lower()
    vec = _disk_embedding(key)
    bank_path = None if vec is not None else ensure_voxtell_embeddings(
        verbose=verbose, allow_download=True
    )
    if vec is None and bank_path is not None:
        with np.load(str(bank_path), allow_pickle=False) as data:
            labels = [str(x).lower() for x in data["labels"]]
            embeddings = data["embeddings"]
        lookup = {lab: embeddings[i] for i, lab in enumerate(labels)}
        candidates = (key,)
        if allow_fallback:
            candidates = (
                key,
                "lung tumor",
                "lung cancer",
                "lung lesion",
                "lung nodule",
            )
        for cand in candidates:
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
        _store_disk_embedding(key, vec)
    tensor = torch.from_numpy(np.asarray(vec, dtype=np.float32)).view(1, 1, -1)
    return tensor


def _embed_with_qwen(prompt: str, *, device, verbose: bool):
    global _QWEN_PREDICTOR
    log(
        "[finetune] VoxTell prompt not in the embedding bank; "
        "loading Qwen3-Embedding-4B (large download / VRAM)…",
        enabled=verbose,
    )
    from voxtell.inference.predictor import VoxTellPredictor

    if _QWEN_PREDICTOR is None:
        _QWEN_PREDICTOR = VoxTellPredictor(
            device=device,
            use_precomputed_embeddings=False,
        )
    emb = _QWEN_PREDICTOR.embed_text_prompts([prompt])
    return emb.detach().float().cpu().numpy().reshape(-1)


def release_voxtell_text_encoder() -> None:
    """Drop the Qwen encoder after unique prompts have been cached."""
    global _QWEN_PREDICTOR
    _QWEN_PREDICTOR = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _embed_cache_path() -> Path:
    from agentic_radiogen.imaging.tumor_models.voxtell import cache_root

    return cache_root() / "prompt_embed_cache.npz"


def _disk_embedding(key: str):
    import numpy as np

    global _DISK_EMBED_CACHE
    if _DISK_EMBED_CACHE is None:
        _DISK_EMBED_CACHE = {}
        path = _embed_cache_path()
        if path.is_file():
            try:
                with np.load(str(path), allow_pickle=False) as data:
                    labels = [str(x) for x in data["labels"]]
                    embeddings = data["embeddings"]
                _DISK_EMBED_CACHE = {
                    lab: np.asarray(embeddings[i], dtype=np.float32)
                    for i, lab in enumerate(labels)
                }
            except Exception:
                _DISK_EMBED_CACHE = {}
    return _DISK_EMBED_CACHE.get(key)


def _store_disk_embedding(key: str, vec) -> None:
    import numpy as np

    global _DISK_EMBED_CACHE
    if _DISK_EMBED_CACHE is None:
        _disk_embedding(key)
    assert _DISK_EMBED_CACHE is not None
    _DISK_EMBED_CACHE[key] = np.asarray(vec, dtype=np.float32).reshape(-1)
    path = _embed_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(list(_DISK_EMBED_CACHE.keys()))
    embeddings = np.stack(
        [np.asarray(_DISK_EMBED_CACHE[lab], dtype=np.float32) for lab in labels],
        axis=0,
    )
    np.savez(str(path), labels=labels, embeddings=embeddings)


def _VoxTellBinarySeg(
    network: Any,
    *,
    text_embedding,
    device=None,
    verbose: bool = True,
    embed_fn=None,
) -> Any:
    import torch
    import torch.nn as nn

    class VoxTellBinarySeg(nn.Module):
        """Text-prompt VoxTell → 2-channel logits (bg, fg) for DiceCE."""

        def __init__(self) -> None:
            super().__init__()
            self.voxtell = network
            self.register_buffer("text_embedding", text_embedding.float())
            self._embed_device = device
            self._verbose = bool(verbose)
            self._embed_fn = embed_fn
            self._embed_cache: dict[str, torch.Tensor] = {}
            self._active_embedding: torch.Tensor | None = None

        def set_prompt(self, prompt: str) -> None:
            self.set_prompts([prompt])

        def set_prompts(self, prompts) -> None:
            texts = [str(p).strip() or "lung tumor" for p in prompts]
            stacked = [self._embedding_for(text) for text in texts]
            self._active_embedding = torch.cat(stacked, dim=0)

        def precompute_prompts(self, prompts) -> None:
            for prompt in prompts:
                self._embedding_for(str(prompt).strip() or "lung tumor")
            release_voxtell_text_encoder()

        def _embedding_for(self, prompt: str) -> torch.Tensor:
            key = prompt.strip().lower()
            cached = self._embed_cache.get(key)
            if cached is not None:
                return cached
            if self._embed_fn is not None:
                tensor = self._embed_fn(prompt)
            else:
                device = self._embed_device
                if device is None:
                    device = self.text_embedding.device
                tensor = _prompt_embedding(
                    prompt,
                    device=device,
                    verbose=self._verbose,
                    allow_fallback=False,
                )
            tensor = tensor.detach().float().view(1, 1, -1)
            self._embed_cache[key] = tensor
            return tensor

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 5:
                raise ValueError(f"Expected x (B,1,Z,Y,X); got {tuple(x.shape)}")
            emb = (
                self._active_embedding
                if self._active_embedding is not None
                else self.text_embedding
            )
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
