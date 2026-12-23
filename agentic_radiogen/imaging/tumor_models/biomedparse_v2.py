"""Microsoft BiomedParse v2 (Nature Methods 2025 / CVPR 2025) cache helpers.

Weights: Hugging Face ``microsoft/BiomedParse`` / ``biomedparse_v2.ckpt``.
Code: GitHub ``microsoft/BiomedParse`` branch ``v2`` (Hydra configs + ``src/``).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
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
# BiomedParse v2 dropped Detectron2 on 2026-09-09. Older cached trees still
# import detectron2 from transformer_encoder_fpn.py, which Hydra reports as
# "transformer_encoder_fpn is not importable".
# Official BiomedParse v2 inference pin. Transformers 5.x disables torch<2.6
# and then raises "PyTorch is not installed" from the tokenizer.
_BIOMEDPARSE_TRANSFORMERS = "transformers==4.40.0"
_RUNTIME_PACKAGES = (
    ("hydra", "hydra-core"),
    ("fvcore", "fvcore"),
    ("timm", "timm"),
    ("transformers", _BIOMEDPARSE_TRANSFORMERS),
    ("safetensors", "safetensors"),
)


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
    cached = _hf_cached_checkpoint()
    if cached is not None:
        candidates.append(cached)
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


def _legacy_code_present(path: Path) -> bool:
    path = Path(path)
    return (path / "src" / "model" / "biomedparse_3D.py").is_file() and (
        path / "configs" / "model" / "biomedparse_3D.yaml"
    ).is_file()


def _code_ready(path: Path) -> bool:
    """True for current v2 source that no longer depends on Detectron2."""
    path = Path(path)
    if not _legacy_code_present(path):
        return False
    d2_compat = path / "src" / "model" / "d2_compat.py"
    pixel = path / "src" / "model" / "pixel_decoder" / "transformer_encoder_fpn.py"
    if not d2_compat.is_file() or not pixel.is_file():
        return False
    try:
        text = pixel.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "detectron2" not in text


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


def _find_legacy_code_root(dest: Path) -> Path | None:
    for cand in _code_candidates(dest):
        if _legacy_code_present(cand) and not _code_ready(cand):
            return cand
    return None


def _remove_stale_code(dest: Path, *, verbose: bool) -> None:
    stale = _find_legacy_code_root(dest)
    if stale is None:
        return
    log(
        f"[seg-model] Replacing stale BiomedParse v2 source at {stale} "
        "(pre-Detectron2-removal tree cannot import transformer_encoder_fpn)",
        enabled=verbose,
    )
    dest_resolved = Path(dest).resolve()
    stale_resolved = stale.resolve()
    if stale_resolved == dest_resolved:
        for child in list(stale.iterdir()):
            if child.name == _CKPT_NAME:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        return
    shutil.rmtree(stale)


def ensure_biomedparse_runtime(*, verbose: bool = True, allow_install: bool = True) -> None:
    missing = [
        pip_name
        for mod_name, pip_name in _RUNTIME_PACKAGES
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        if not allow_install:
            raise RuntimeError(
                "BiomedParse v2 requires "
                + ", ".join(missing)
                + ". Install: pip install "
                + " ".join(missing)
            )
        log(
            "[seg-model] Installing BiomedParse v2 runtime packages: "
            + " ".join(missing),
            enabled=verbose,
        )
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        still_missing = [
            pip_name
            for mod_name, pip_name in _RUNTIME_PACKAGES
            if importlib.util.find_spec(mod_name) is None
        ]
        if still_missing:
            raise RuntimeError(
                "BiomedParse v2 runtime packages still missing after install: "
                + ", ".join(still_missing)
            )
    _ensure_transformers_sees_torch(verbose=verbose, allow_install=allow_install)


def _torch_version() -> str:
    try:
        import torch

        return str(torch.__version__)
    except Exception as exc:  # noqa: BLE001 — report the import failure
        return f"unavailable ({exc})"


def _transformers_version() -> str:
    try:
        return importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def transformers_disables_installed_torch() -> bool:
    """True when torch imports but this transformers build refuses to use it."""
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    try:
        from transformers.utils import is_torch_available
    except Exception:
        return False
    return not bool(is_torch_available())


def _transformers_torch_mismatch() -> bool:
    """Detect Transformers 5.x + torch<2.6 before importing transformers."""
    tf_ver = _transformers_version()
    torch_ver = _torch_version()
    if tf_ver == "missing" or torch_ver.startswith("unavailable"):
        return False
    try:
        from packaging.version import Version

        tf_major = Version(tf_ver.split("+")[0]).major
        torch_base = Version(torch_ver.split("+")[0])
    except Exception:
        return transformers_disables_installed_torch()
    return tf_major >= 5 and torch_base < Version("2.6.0")


def _ensure_transformers_sees_torch(*, verbose: bool, allow_install: bool) -> None:
    already_imported = "transformers" in sys.modules
    if not _transformers_torch_mismatch() and not (
        already_imported and transformers_disables_installed_torch()
    ):
        return
    detail = (
        f"transformers {_transformers_version()} reports PyTorch unavailable, "
        f"but torch {_torch_version()} is installed. Transformers 5.x disables "
        "torch<2.6 and BiomedParse then fails in the tokenizer with "
        "'PyTorch is not installed'. "
        f"Install {_BIOMEDPARSE_TRANSFORMERS} and rerun."
    )
    if not allow_install:
        raise RuntimeError(detail)
    log(
        "[seg-model] "
        + detail
        + f" Installing {_BIOMEDPARSE_TRANSFORMERS}…",
        enabled=verbose,
    )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", _BIOMEDPARSE_TRANSFORMERS]
    )
    if already_imported:
        raise RuntimeError(
            detail + " Transformers was already imported in this process; rerun."
        )
    if _transformers_torch_mismatch() or transformers_disables_installed_torch():
        raise RuntimeError(detail)


def prepare_biomedparse_imports(code_root: Path) -> None:
    """Put the v2 tree first on sys.path and drop a conflicting ``src`` package."""
    root = str(Path(code_root).resolve())
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    loaded = sys.modules.get("src")
    loaded_file = str(getattr(loaded, "__file__", "") or "")
    loaded_path = str(getattr(loaded, "__path__", [""])[0] if loaded is not None else "")
    origin = loaded_file or loaded_path
    if loaded is not None and origin and not Path(origin).resolve().is_relative_to(
        Path(root)
    ):
        for name in [key for key in sys.modules if key == "src" or key.startswith("src.")]:
            del sys.modules[name]


def import_biomedparse_pixel_decoder(code_root: Path):
    """Import the Hydra pixel-decoder target and raise the real error if it fails."""
    prepare_biomedparse_imports(code_root)
    try:
        return importlib.import_module(
            "src.model.pixel_decoder.transformer_encoder_fpn"
        )
    except Exception as exc:
        pixel = (
            Path(code_root)
            / "src"
            / "model"
            / "pixel_decoder"
            / "transformer_encoder_fpn.py"
        )
        hint = ""
        if pixel.is_file() and "detectron2" in pixel.read_text(
            encoding="utf-8", errors="replace"
        ):
            hint = (
                " Cached source still imports detectron2. Delete "
                f"{code_root} and rerun so the current v2 tree can download."
            )
        elif importlib.util.find_spec("fvcore") is None:
            hint = " Install fvcore: pip install fvcore"
        raise RuntimeError(
            "BiomedParse v2 could not import "
            "src.model.pixel_decoder.transformer_encoder_fpn "
            f"from {code_root}: {type(exc).__name__}: {exc}.{hint}"
        ) from exc


def _download_code(dest: Path, *, verbose: bool) -> Path:
    existing = _find_code_root(dest)
    if existing is not None:
        log(f"[seg-model] Reusing BiomedParse v2 code → {existing}", enabled=verbose)
        return existing
    _remove_stale_code(dest, verbose=verbose)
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


def _hf_token() -> str | None:
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HUGGINGFACE_TOKEN",
    ):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:
        token = None
    token = (token or "").strip()
    return token or None


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            roots.append(Path(raw).expanduser())
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    out: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        key = root.resolve() if root.exists() else root
        if key in seen:
            continue
        seen.add(key)
        out.append(root)
    return out


def _hf_cached_checkpoint() -> Path | None:
    rel = Path("models--microsoft--BiomedParse") / "snapshots"
    for hub in _hf_cache_roots():
        snap = hub / rel
        if not snap.is_dir():
            continue
        hits = sorted(snap.glob(f"*/{_CKPT_NAME}"))
        for path in hits:
            if path.is_file() and path.stat().st_size >= _MIN_CKPT_BYTES:
                return path
    return None


def _gated_ckpt_error() -> FileNotFoundError:
    token_state = "found" if _hf_token() else "missing"
    return FileNotFoundError(
        "BiomedParse v2 weights are gated on Hugging Face "
        f"(token {token_state}). "
        "Open https://huggingface.co/microsoft/BiomedParse , accept the "
        "license / request access, then authenticate this machine with "
        "HF_TOKEN or `hf auth login`. "
        "Alternatively set AGENTIC_RADIOGEN_BIOMEDPARSE_CKPT to a local "
        f"{_CKPT_NAME}."
    )


def _is_gated_hf_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "gatedrepo" in name
        or "gated repo" in text
        or "gatedrepoerror" in text
        or "401" in text
        or "403" in text
        or "restricted" in text
        or "authorized list" in text
    )


def _download_ckpt(dest: Path, *, verbose: bool) -> Path:
    cached = _hf_cached_checkpoint()
    if cached is not None:
        log(f"[seg-model] Reusing Hugging Face cache checkpoint → {cached}", enabled=verbose)
        return cached
    token = _hf_token()
    log(
        f"[seg-model] Downloading BiomedParse v2 checkpoint from HuggingFace {_HF_REPO} "
        f"(token={'yes' if token else 'no'})…",
        enabled=verbose,
    )
    if not token:
        raise _gated_ckpt_error()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download BiomedParse v2 "
            "(pip install huggingface_hub)"
        ) from exc
    try:
        path = Path(
            hf_hub_download(
                repo_id=_HF_REPO,
                filename=_CKPT_NAME,
                local_dir=str(dest),
                token=token,
            )
        )
    except Exception as exc:
        if _is_gated_hf_error(exc):
            raise _gated_ckpt_error() from exc
        raise
    if not path.is_file() or path.stat().st_size < _MIN_CKPT_BYTES:
        raise FileNotFoundError(
            f"BiomedParse checkpoint download looks incomplete: {path}"
        )
    log(f"[seg-model] Installed BiomedParse v2 weights → {path}", enabled=verbose)
    return path
