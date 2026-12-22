"""Lightweight wrapper tests for VoxTell / BiomedParse fine-tune adapters."""

from __future__ import annotations

import pytest


def test_voxtell_binary_wrapper_emits_two_class_logits() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.voxtell_weights import (
        _VoxTellBinarySeg,
    )

    class DummyVoxTell(nn.Module):
        def forward(self, img, text_embedding=None):
            b, _, z, y, x = img.shape
            return img.new_zeros((b, 1, z, y, x))

    model = _VoxTellBinarySeg(
        DummyVoxTell(), text_embedding=torch.zeros(1, 1, 8)
    )
    x = torch.randn(2, 1, 4, 4, 4)
    y = model(x)
    assert tuple(y.shape) == (2, 2, 4, 4, 4)


def test_biomedparse_binary_wrapper_emits_two_class_logits() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
        _BiomedParseBinarySeg,
    )

    class DummyHead(nn.Module):
        def encode_prompts(self, text, eval=True):
            del text, eval
            return {
                "num_prompts": torch.tensor([1]),
                "grounding_tokens": torch.zeros(2, 1, 4),
                "class_emb": torch.zeros(1, 4),
            }

        def forward(self, image_features, prompt_features):
            del prompt_features
            b = int(image_features.shape[0])
            h, w = int(image_features.shape[-2]), int(image_features.shape[-1])
            return {"pred_gmasks": image_features.new_zeros((b, 3, h, w))}

    class DummyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sem_seg_head = DummyHead()
            self.backbone = nn.Identity()
            self.pixel_mean = torch.zeros(1, 3, 1, 1)
            self.pixel_std = torch.ones(1, 3, 1, 1)
            self.edge_queries = 0
            self.convolute_outputs = False

    model = _BiomedParseBinarySeg(DummyNet(), prompt="lung tumor")
    model.slice_batch_size = 2
    x = torch.rand(1, 1, 3, 8, 8) * 255.0
    y = model(x)
    assert tuple(y.shape) == (1, 2, 3, 8, 8)


def _write_fake_biomedparse_code(root) -> None:
    (root / "src" / "model").mkdir(parents=True)
    (root / "src" / "model" / "biomedparse_3D.py").write_text("# stub\n", encoding="utf-8")
    (root / "configs" / "model").mkdir(parents=True)
    (root / "configs" / "model" / "biomedparse_3D.yaml").write_text(
        "_target_: stub\n", encoding="utf-8"
    )


def test_biomedparse_code_root_finds_github_v2_archive_folder(
    tmp_path, monkeypatch
) -> None:
    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    cache = tmp_path / "biomedparse_v2"
    code = cache / "BiomedParse-2"
    _write_fake_biomedparse_code(code)
    monkeypatch.setenv("AGENTIC_RADIOGEN_BIOMEDPARSE_CACHE", str(cache))
    monkeypatch.delenv("AGENTIC_RADIOGEN_BIOMEDPARSE_ROOT", raising=False)

    assert biomedparse_v2.biomedparse_code_root() == code


def test_biomedparse_download_accepts_github_stripped_v_folder(
    tmp_path, monkeypatch
) -> None:
    import io
    import zipfile

    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BiomedParse-2/src/model/biomedparse_3D.py", "# stub\n")
        zf.writestr("BiomedParse-2/configs/model/biomedparse_3D.yaml", "_target_: stub\n")
    payload = buf.getvalue()

    monkeypatch.setattr(biomedparse_v2, "_download_code_zip", lambda: payload)
    found = biomedparse_v2._download_code(tmp_path, verbose=False)
    assert found == tmp_path / "BiomedParse-2"
    assert biomedparse_v2._code_ready(found)


def test_voxtell_model_dir_from_fold_checkpoint(tmp_path) -> None:
    from agentic_radiogen.imaging.tumor_models.voxtell import (
        model_dir_from_checkpoint,
    )

    model_dir = tmp_path / "voxtell_v1.1"
    fold = model_dir / "fold_0"
    fold.mkdir(parents=True)
    (model_dir / "plans.json").write_text("{}", encoding="utf-8")
    ckpt = fold / "checkpoint_final.pth.pristine"
    ckpt.write_bytes(b"x")
    assert model_dir_from_checkpoint(ckpt) == model_dir.resolve()
