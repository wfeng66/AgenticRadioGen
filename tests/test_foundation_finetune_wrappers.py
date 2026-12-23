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


def test_biomedparse_unfrozen_encoder_checkpoints_one_slice() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
        _BiomedParseBinarySeg,
    )

    calls: list[int] = []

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
            feat = image_features.mean(dim=1, keepdim=True)
            return {"pred_gmasks": feat.expand(b, 3, h, w)}

    class DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=1)
            self.use_checkpoint = False

        def forward(self, x):
            calls.append(int(x.shape[0]))
            return self.conv(x)

    class DummyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sem_seg_head = DummyHead()
            self.backbone = DummyBackbone()
            self.pixel_mean = torch.zeros(1, 3, 1, 1)
            self.pixel_std = torch.ones(1, 3, 1, 1)
            self.edge_queries = 0
            self.convolute_outputs = False

    net = DummyNet()
    model = _BiomedParseBinarySeg(net, prompt="lung tumor")
    model.slice_batch_size = 2
    model.train_slice_batch_size = 1
    x = torch.rand(1, 1, 3, 8, 8) * 255.0

    for p in net.backbone.parameters():
        p.requires_grad = False
    model.train()
    model(x)
    assert calls == [2, 1]
    assert net.backbone.use_checkpoint is False

    for p in net.backbone.parameters():
        p.requires_grad = True
    calls.clear()
    model.train()
    y = model(x)
    assert calls == [1, 1, 1]
    assert net.backbone.use_checkpoint is True
    y[:, 1].sum().backward()
    assert net.backbone.conv.weight.grad is not None

    calls.clear()
    model.eval()
    with torch.no_grad():
        model(x)
    assert calls == [2, 1]
    assert net.backbone.use_checkpoint is False


def _write_fake_biomedparse_code(root) -> None:
    (root / "src" / "model" / "pixel_decoder").mkdir(parents=True)
    (root / "src" / "model" / "biomedparse_3D.py").write_text("# stub\n", encoding="utf-8")
    (root / "src" / "model" / "d2_compat.py").write_text("# stub\n", encoding="utf-8")
    (root / "src" / "model" / "pixel_decoder" / "transformer_encoder_fpn.py").write_text(
        "# stub\n", encoding="utf-8"
    )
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


def test_biomedparse_checkpoint_finds_hf_hub_cache(tmp_path, monkeypatch) -> None:
    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    cache = tmp_path / "project_cache"
    cache.mkdir()
    hub = tmp_path / "hf_hub"
    ckpt = (
        hub
        / "models--microsoft--BiomedParse"
        / "snapshots"
        / "abc123"
        / "biomedparse_v2.ckpt"
    )
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x" * 1_000_001)
    monkeypatch.setenv("AGENTIC_RADIOGEN_BIOMEDPARSE_CACHE", str(cache))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    monkeypatch.delenv("AGENTIC_RADIOGEN_BIOMEDPARSE_CKPT", raising=False)

    assert biomedparse_v2.biomedparse_checkpoint_path() == ckpt


def test_biomedparse_runtime_repins_transformers_when_torch_is_hidden(
    monkeypatch,
) -> None:
    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    calls: list[list[str]] = []
    state = {"disabled": True}

    monkeypatch.setattr(
        biomedparse_v2.importlib.util,
        "find_spec",
        lambda name: object(),
    )
    monkeypatch.setattr(
        biomedparse_v2,
        "transformers_disables_installed_torch",
        lambda: state["disabled"],
    )
    monkeypatch.setattr(
        biomedparse_v2,
        "_transformers_torch_mismatch",
        lambda: state["disabled"],
    )
    monkeypatch.setattr(biomedparse_v2, "_transformers_version", lambda: "5.2.0")
    monkeypatch.setattr(biomedparse_v2, "_torch_version", lambda: "2.4.1+cu124")

    def _fake_pip(cmd):
        calls.append(list(cmd))
        state["disabled"] = False
        return 0

    monkeypatch.setattr(biomedparse_v2.subprocess, "check_call", _fake_pip)
    monkeypatch.delitem(biomedparse_v2.sys.modules, "transformers", raising=False)

    biomedparse_v2.ensure_biomedparse_runtime(verbose=False, allow_install=True)
    assert calls
    assert "transformers==4.40.0" in calls[0]


def test_biomedparse_gated_download_requires_token(tmp_path, monkeypatch) -> None:
    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    monkeypatch.setattr(biomedparse_v2, "_hf_token", lambda: None)
    monkeypatch.setattr(biomedparse_v2, "_hf_cached_checkpoint", lambda: None)
    with pytest.raises(FileNotFoundError, match="gated on Hugging Face"):
        biomedparse_v2._download_ckpt(tmp_path, verbose=False)


def test_biomedparse_download_accepts_github_stripped_v_folder(
    tmp_path, monkeypatch
) -> None:
    import io
    import zipfile

    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BiomedParse-2/src/model/biomedparse_3D.py", "# stub\n")
        zf.writestr("BiomedParse-2/src/model/d2_compat.py", "# stub\n")
        zf.writestr(
            "BiomedParse-2/src/model/pixel_decoder/transformer_encoder_fpn.py",
            "# stub\n",
        )
        zf.writestr("BiomedParse-2/configs/model/biomedparse_3D.yaml", "_target_: stub\n")
    payload = buf.getvalue()

    monkeypatch.setattr(biomedparse_v2, "_download_code_zip", lambda: payload)
    found = biomedparse_v2._download_code(tmp_path, verbose=False)
    assert found == tmp_path / "BiomedParse-2"
    assert biomedparse_v2._code_ready(found)


def test_biomedparse_stale_detectron2_tree_is_not_ready(tmp_path) -> None:
    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    stale = tmp_path / "BiomedParse-2"
    (stale / "src" / "model" / "pixel_decoder").mkdir(parents=True)
    (stale / "src" / "model" / "biomedparse_3D.py").write_text("# stub\n", encoding="utf-8")
    (stale / "src" / "model" / "pixel_decoder" / "transformer_encoder_fpn.py").write_text(
        "from detectron2.layers import Conv2d\n", encoding="utf-8"
    )
    (stale / "configs" / "model").mkdir(parents=True)
    (stale / "configs" / "model" / "biomedparse_3D.yaml").write_text(
        "_target_: stub\n", encoding="utf-8"
    )
    assert biomedparse_v2._legacy_code_present(stale)
    assert not biomedparse_v2._code_ready(stale)


def test_biomedparse_download_replaces_stale_detectron2_tree(
    tmp_path, monkeypatch
) -> None:
    import io
    import zipfile

    from agentic_radiogen.imaging.tumor_models import biomedparse_v2

    stale = tmp_path / "BiomedParse-2"
    (stale / "src" / "model" / "pixel_decoder").mkdir(parents=True)
    (stale / "src" / "model" / "biomedparse_3D.py").write_text("# old\n", encoding="utf-8")
    (stale / "src" / "model" / "pixel_decoder" / "transformer_encoder_fpn.py").write_text(
        "from detectron2.layers import Conv2d\n", encoding="utf-8"
    )
    (stale / "configs" / "model").mkdir(parents=True)
    (stale / "configs" / "model" / "biomedparse_3D.yaml").write_text(
        "_target_: stub\n", encoding="utf-8"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BiomedParse-2/src/model/biomedparse_3D.py", "# stub\n")
        zf.writestr("BiomedParse-2/src/model/d2_compat.py", "# stub\n")
        zf.writestr(
            "BiomedParse-2/src/model/pixel_decoder/transformer_encoder_fpn.py",
            "from ..d2_compat import Conv2d\n",
        )
        zf.writestr("BiomedParse-2/configs/model/biomedparse_3D.yaml", "_target_: stub\n")
    monkeypatch.setattr(biomedparse_v2, "_download_code_zip", lambda: buf.getvalue())

    found = biomedparse_v2._download_code(tmp_path, verbose=False)
    assert found == tmp_path / "BiomedParse-2"
    assert biomedparse_v2._code_ready(found)
    text = (
        found / "src" / "model" / "pixel_decoder" / "transformer_encoder_fpn.py"
    ).read_text(encoding="utf-8")
    assert "detectron2" not in text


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
