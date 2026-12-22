"""Microsoft BiomedParse v2 (Nature Methods 2025 / CVPR 2025) cache helpers.

Weights: Hugging Face ``microsoft/BiomedParse`` / ``biomedparse_v2.ckpt``.
Code: GitHub ``microsoft/BiomedParse`` branch ``v2`` (Hydra configs + ``src/``).
"""

from __future__ import annotations

import os
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from agentic_radiogen.util.progress import log

_DEFAULT_CACHE = Path.cwd() / "data_cache" / "seg_models" / "biomedparse_v2"
_HF_REPO = "microsoft/BiomedParse"
_CKPT_NAME = "biomedparse_v2.ckpt"
_CODE_ZIP_URLS = (
    "https://github.com/microsoft/BiomedParse/archive/refs/heads/v2.zip",
    "https://codeload.github.com/microsoft/BiomedParse/zip/refs/heads/v2",
)
# GitHub strips a leading "v" from archive folder names, so branch v2
# extracts as BiomedParse-2 rather than BiomedParse-v2.
_CODE_DIR_NAMES = ("BiomedParse-2", "BiomedParse-v2", "BiomedParse")
_MIN_CKPT_BYTES = 1_000_000
_DOWNLOAD_TIMEOUT_S = 600


def cache_root() -> Path:
    env = (os.environ.get("AGENTIC_RADIOGEN_BIOMEDPARSE_CACHE") or "").strip()
    if env:
        return Path(env).expanduser()
    return _DEFAULT_CACHE


def biomedparse_prompt() -> str:
    env = (os.environ.get("AGENTIC_RADIOGEN_BIOMEDPARSE_PROMPT") or "").strip()
    return env or "lung tumor"


def biomedparse_code_root() -> Path | None:
    env = (os.environ.get("AGENTIC_RADIOGEN_BIOMEDPARSE_ROOT") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    candidates.extend(_code_candidates(cache_root()))
    for cand in candidates:
        if _code_ready(cand):
            return cand
    return None


def biomedparse_checkpoint_path() -> Path | None:
    env = (os.environ.get("AGENTIC_RADIOGEN_BIOMEDPARSE_CKPT") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    root = cache_root()
    candidates.extend(
        [
            root / _CKPT_NAME,
            root / "BiomedParse" / _CKPT_NAME,
        ]
    )
    code = biomedparse_code_root()
    if code is not None:
        candidates.append(code / _CKPT_NAME)
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size >= _MIN_CKPT_BYTES:
            return cand
    return None


def ensure_biomedparse_v2(
    *, verbose: bool = True, allow_download: bool = True
) -> tuple[Path, Path]:
    """Return ``(code_root, checkpoint_path)``."""
    code = biomedparse_code_root()
    ckpt = biomedparse_checkpoint_path()
    if code is not None and ckpt is not None:
        log(
            f"[seg-model] Reusing BiomedParse v2 code={code} ckpt={ckpt}",
            enabled=verbose,
        )
        return code, ckpt
    if not allow_download:
        raise FileNotFoundError(
            "BiomedParse v2 code/weights missing and download disabled. "
            "Clone https://github.com/microsoft/BiomedParse --branch v2 and "
            "download biomedparse_v2.ckpt, or set "
            "AGENTIC_RADIOGEN_BIOMEDPARSE_ROOT and "
            "AGENTIC_RADIOGEN_BIOMEDPARSE_CKPT."
        )
    dest = cache_root()
    dest.mkdir(parents=True, exist_ok=True)
    if code is None:
        code = _download_code(dest, verbose=verbose)
    if ckpt is None:
        ckpt = _download_ckpt(dest, verbose=verbose)
    return code, ckpt


def _code_ready(path: Path) -> bool:
    path = Path(path)
    return (path / "src" / "model" / "biomedparse_3D.py").is_file() and (
        path / "configs" / "model" / "biomedparse_3D.yaml"
    ).is_file()


def _code_candidates(root: Path) -> list[Path]:
    """Known archive folder names first, then any extracted child directory."""
    root = Path(root)
    ordered: list[Path] = [root / name for name in _CODE_DIR_NAMES]
    ordered.append(root)
    seen = {p.resolve() if p.exists() else p for p in ordered}
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            key = child.resolve()
            if key in seen:
                continue
            ordered.append(child)
            seen.add(key)
    return ordered


def _find_code_root(dest: Path) -> Path | None:
    for cand in _code_candidates(dest):
        if _code_ready(cand):
            return cand
    return None


def _download_code(dest: Path, *, verbose: bool) -> Path:
    existing = _find_code_root(dest)
    if existing is not None:
        log(f"[seg-model] Reusing BiomedParse v2 code → {existing}", enabled=verbose)
        return existing
    log(
        "[seg-model] Downloading BiomedParse v2 source "
        "(github.com/microsoft/BiomedParse branch v2)…",
        enabled=verbose,
    )
    payload = _download_code_zip()
    try:
        zf = zipfile.ZipFile(BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise FileNotFoundError(
            "BiomedParse v2 source download was not a zip archive "
            f"({len(payload)} bytes)."
        ) from exc
    with zf:
        zf.extractall(dest)
    found = _find_code_root(dest)
    if found is not None:
        log(f"[seg-model] Installed BiomedParse v2 code → {found}", enabled=verbose)
        return found
    extracted = sorted(p.name for p in dest.iterdir()) if dest.is_dir() else []
    raise FileNotFoundError(
        f"BiomedParse v2 source extracted under {dest} but src/model is missing. "
        f"Extracted entries: {extracted}"
    )


def _download_code_zip() -> bytes:
    from urllib.request import Request

    last_error: Exception | None = None
    for url in _CODE_ZIP_URLS:
        try:
            req = Request(url, headers={"User-Agent": "agentic-radiogen/0.1"})
            with urlopen(req, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
                payload = resp.read()
            if payload[:2] == b"PK":
                return payload
            last_error = FileNotFoundError(
                f"BiomedParse v2 source download from {url} was not a zip "
                f"({len(payload)} bytes)."
            )
        except Exception as exc:  # noqa: BLE001 — try the next GitHub URL
            last_error = exc
    raise FileNotFoundError(
        "Failed to download BiomedParse v2 source from GitHub "
        f"({last_error})"
    ) from last_error


def _download_ckpt(dest: Path, *, verbose: bool) -> Path:
    log(
        f"[seg-model] Downloading BiomedParse v2 checkpoint from HuggingFace {_HF_REPO}…",
        enabled=verbose,
    )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download BiomedParse v2 "
            "(pip install huggingface_hub)"
        ) from exc
    path = Path(
        hf_hub_download(
            repo_id=_HF_REPO,
            filename=_CKPT_NAME,
            local_dir=str(dest),
        )
    )
    if not path.is_file() or path.stat().st_size < _MIN_CKPT_BYTES:
        raise FileNotFoundError(
            f"BiomedParse checkpoint download looks incomplete: {path}"
        )
    log(f"[seg-model] Installed BiomedParse v2 weights → {path}", enabled=verbose)
    return path
