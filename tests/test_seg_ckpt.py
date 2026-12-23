"""Tests for ``--seg-ckpt`` fine-tuned checkpoint inference wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentic_radiogen.agents.segmentation import SegmentationAgent, SegmentationResult
from agentic_radiogen.imaging.tumor_models.finetune_infer import (
    extract_state_dict,
    is_agentic_finetune_blob,
    load_checkpoint_blob,
    resolve_arch_checkpoint,
    resolve_local_path,
)
from agentic_radiogen.imaging.tumor_models.store import ModelStore


def setup_function() -> None:
    SegmentationAgent._failed_model_ids.clear()


def test_resolve_local_path_wsl_to_windows(tmp_path: Path) -> None:
    target = tmp_path / "weights.pt"
    target.write_bytes(b"x")
    # Simulate unresolved WSL path that does not exist as-is.
    fake = Path("/mnt/z/does/not/exist.pt")
    assert resolve_local_path(fake) == fake
    assert resolve_local_path(target) == target.resolve()


def test_agentic_blob_helpers(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "best.pt"
    state = {"conv.weight": torch.zeros(1, 1)}
    blob = {
        "model": "nnunet_msd_lung",
        "backend": "nnunet",
        "pretrained": str(tmp_path / "catalog.model"),
        "state_dict": state,
        "epoch": 3,
    }
    torch.save(blob, ckpt)
    loaded = load_checkpoint_blob(ckpt)
    assert is_agentic_finetune_blob(loaded)
    assert "conv.weight" in extract_state_dict(loaded)


def test_resolve_arch_checkpoint_falls_back_to_catalog(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    # Prefer an existing project catalog path when present.
    from agentic_radiogen.imaging.tumor_models.finetune.resolve import (
        resolve_catalog_pretrained,
    )
    from agentic_radiogen.imaging.tumor_models.finetune.base import FineTuneConfig

    try:
        catalog = resolve_catalog_pretrained(
            FineTuneConfig(
                model="nnunet_msd_lung",
                dataset="x",
                data_path=tmp_path,
                out_ckpt=tmp_path / "out.pt",
                allow_download=False,
                dry_run=True,
            ),
            verbose=False,
        )
    except FileNotFoundError:
        pytest.skip("nnunet_msd_lung catalog weights not installed")

    blob = {
        "model": "nnunet_msd_lung",
        "backend": "nnunet",
        "pretrained": "/mnt/g/missing/does_not_exist.model",
        "state_dict": {"a": torch.zeros(1)},
    }
    arch, model_id, backend = resolve_arch_checkpoint(blob)
    assert model_id == "nnunet_msd_lung"
    assert backend == "nnunet"
    assert arch == catalog


def test_force_seg_ckpt_skips_ranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vol = np.zeros((8, 16, 16), dtype=np.float32)
    vol[:, 4:12, 4:12] = 40.0
    agent = SegmentationAgent(
        store=ModelStore(root=tmp_path / "seg", verbose=False),
        verbose=False,
        use_llm=False,
        allow_download=False,
    )
    called_try = []

    def _fake_try(*args, **kwargs):
        called_try.append(True)
        raise AssertionError("_try_spec should not run when --seg-ckpt is set")

    agent._try_spec = _fake_try  # type: ignore[method-assign]

    def _fake_run(volume, ckpt, *, spacing_zyx=None, force_model_id=None, verbose=True, **_kwargs):
        mask = np.zeros_like(volume, dtype=bool)
        mask[2:6, 6:12, 6:12] = True
        return mask, "finetune:best.pt", "nnunet_msd_lung"

    monkeypatch.setattr(
        "agentic_radiogen.imaging.tumor_models.finetune_infer.run_seg_checkpoint_mask",
        _fake_run,
    )
    # Also patch the import site used inside segment().
    import agentic_radiogen.agents.segmentation as seg_mod

    monkeypatch.setattr(
        seg_mod,
        "run_seg_checkpoint_mask",
        _fake_run,
        raising=False,
    )

    # segment() imports run_seg_checkpoint_mask inside the method.
    import agentic_radiogen.imaging.tumor_models.finetune_infer as infer_mod

    monkeypatch.setattr(infer_mod, "run_seg_checkpoint_mask", _fake_run)

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"placeholder")
    result = agent.segment(
        vol,
        disease="unknown",
        modality="CT",
        force_seg_ckpt=ckpt,
    )
    assert isinstance(result, SegmentationResult)
    assert result.model_id == "nnunet_msd_lung"
    assert result.backend.startswith("finetune:")
    assert called_try == []
    assert result.mask.any()


def test_cli_defines_seg_ckpt() -> None:
    import agentic_radiogen.__main__ as main_mod

    src = Path(main_mod.__file__).read_text(encoding="utf-8")
    assert '"--seg-ckpt"' in src
    assert "force_seg_ckpt" in src
