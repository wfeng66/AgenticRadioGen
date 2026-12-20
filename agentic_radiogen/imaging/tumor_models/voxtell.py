"""DKFZ VoxTell (CVPR 2026) catalog download and cache helpers.

Weights: Hugging Face ``mrokuss/VoxTell`` / ``voxtell_v1.1``.
Code: ``pip install voxtell``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from agentic_radiogen.util.progress import log

_DEFAULT_CACHE = Path.cwd() / "data_cache" / "seg_models" / "voxtell"
_HF_REPO = "mrokuss/VoxTell"
_MODEL_NAME = "voxtell_v1.1"
_CKPT_REL = Path("fold_0") / "checkpoint_final.pth"


def cache_root() -> Path:
    env = (os.environ.get("AGENTIC_RADIOGEN_VOXTELL_CACHE") or "").strip()
    if env:
        return Path(env).expanduser()
    return _DEFAULT_CACHE


def voxtell_prompt() -> str:
    env = (os.environ.get("AGENTIC_RADIOGEN_VOXTELL_PROMPT") or "").strip()
    return env or "lung tumor"


def voxtell_model_dir() -> Path | None:
    env = (os.environ.get("AGENTIC_RADIOGEN_VOXTELL_MODEL") or "").strip()
    env = env or (os.environ.get("VOXTELL_MODEL") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    root = cache_root()
    candidates.extend([root / _MODEL_NAME, root])
    for cand in candidates:
        if _model_ready(cand):
            return cand
    return None


def voxtell_checkpoint_path(model_dir: Path | None = None) -> Path | None:
    root = model_dir or voxtell_model_dir()
    if root is None:
        return None
    ckpt = Path(root) / _CKPT_REL
    return ckpt if ckpt.is_file() else None


def model_dir_from_checkpoint(ckpt_path: Path) -> Path:
    """``.../voxtell_v1.1/fold_0/checkpoint_final.pth[.pristine]`` → model dir."""
    path = Path(ckpt_path).expanduser().resolve()
    parent = path.parent
    if parent.name.startswith("fold_"):
        return parent.parent
    if (parent / "plans.json").is_file():
        return parent
    found = voxtell_model_dir()
    if found is not None:
        return found
    raise FileNotFoundError(
        f"Cannot resolve VoxTell model dir from checkpoint {path}. "
        "Expected fold_0/checkpoint_final.pth next to plans.json."
    )


def ensure_voxtell_runtime(*, verbose: bool = True, allow_install: bool = True) -> None:
    try:
        import voxtell  # noqa: F401

        return
    except ImportError:
        pass
    if not allow_install:
        raise RuntimeError(
            "VoxTell is not installed. Setup: pip install voxtell"
        )
    log("[seg-model] Installing voxtell (first use)…", enabled=verbose)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "voxtell"],
    )
    try:
        import voxtell  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import voxtell after pip install. Try: pip install voxtell"
        ) from exc


def ensure_voxtell(*, verbose: bool = True, allow_download: bool = True) -> Path:
    """Return local ``voxtell_v1.1`` directory (plans.json + fold_0 checkpoint)."""
    ensure_voxtell_runtime(verbose=verbose, allow_install=allow_download)
    existing = voxtell_model_dir()
    if existing is not None:
        log(f"[seg-model] Reusing VoxTell weights → {existing}", enabled=verbose)
        return existing
    if not allow_download:
        raise FileNotFoundError(
            "VoxTell weights missing and download disabled. "
            f"Download {_HF_REPO}/{_MODEL_NAME} or set "
            "AGENTIC_RADIOGEN_VOXTELL_MODEL=/path/to/voxtell_v1.1"
        )
    dest = cache_root()
    dest.mkdir(parents=True, exist_ok=True)
    log(
        f"[seg-model] Downloading VoxTell {_MODEL_NAME} from HuggingFace {_HF_REPO}…",
        enabled=verbose,
    )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download VoxTell "
            "(pip install huggingface_hub)"
        ) from exc
    snapshot_download(
        repo_id=_HF_REPO,
        allow_patterns=[f"{_MODEL_NAME}/*", f"embeddings/{_MODEL_NAME}/*"],
        local_dir=str(dest),
    )
    model_dir = dest / _MODEL_NAME
    if not _model_ready(model_dir):
        raise FileNotFoundError(
            f"Downloaded {_HF_REPO} but VoxTell files are incomplete under {model_dir}"
        )
    log(f"[seg-model] Installed VoxTell → {model_dir}", enabled=verbose)
    return model_dir


def embedding_bank_path() -> Path | None:
    root = cache_root()
    for cand in (
        root / "embeddings" / _MODEL_NAME / "text_embeddings.npz",
        root / _MODEL_NAME / "embeddings" / "text_embeddings.npz",
    ):
        if cand.is_file():
            return cand
    return None


def ensure_voxtell_embeddings(
    *, verbose: bool = True, allow_download: bool = True
) -> Path | None:
    hit = embedding_bank_path()
    if hit is not None:
        return hit
    if not allow_download:
        return None
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    dest = cache_root()
    dest.mkdir(parents=True, exist_ok=True)
    log(
        "[seg-model] Downloading VoxTell precomputed text embeddings…",
        enabled=verbose,
    )
    path = Path(
        hf_hub_download(
            repo_id=_HF_REPO,
            filename=f"embeddings/{_MODEL_NAME}/text_embeddings.npz",
            local_dir=str(dest),
        )
    )
    return path if path.is_file() else embedding_bank_path()


def _model_ready(path: Path) -> bool:
    path = Path(path)
    return (path / "plans.json").is_file() and (path / _CKPT_REL).is_file()
