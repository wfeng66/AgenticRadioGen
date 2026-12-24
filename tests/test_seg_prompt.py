"""Shared LUAD/LUSC/NSCLC segmentation prompts and per-case forward wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_radiogen.data.seg_prompt_collect import (
    SegPromptFacts,
    collect_seg_prompt_facts,
    compose_seg_prompt,
)


def _write_csv(path: Path, header: str, row: str) -> None:
    path.write_text(header + "\n" + row + "\n", encoding="utf-8")


def test_compose_uses_shared_fields_only() -> None:
    facts = SegPromptFacts(
        case_id="R01-001",
        cohort="nsclc-radiogenomics",
        histology="adenocarcinoma",
        t_stage="T2",
        lobe="right upper lobe",
        laterality="right",
        source="test",
    )
    prompt = compose_seg_prompt(facts)
    assert prompt == "CT: right upper lobe lung adenocarcinoma, T2"
    assert "cm" not in prompt
    assert "peripheral" not in prompt
    assert "EGFR" not in prompt


def test_compose_falls_back_without_fields() -> None:
    assert compose_seg_prompt(SegPromptFacts(case_id="X", cohort="unknown")) == (
        "CT: lung tumor"
    )


def test_radiogenomics_csv_maps_lobe_histology_and_t(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "r01.csv"
    _write_csv(
        csv_path,
        "Case ID,Histology ,Pathological T stage,Tumor Location (choice=RUL),"
        "Tumor Location (choice=RML),Tumor Location (choice=RLL),"
        "Tumor Location (choice=LUL),Tumor Location (choice=LLL),"
        "Tumor Location (choice=L Lingula)",
        "R01-007,Adenocarcinoma,T2a,Checked,Unchecked,Unchecked,Unchecked,Unchecked,Unchecked",
    )
    monkeypatch.setenv("AGENTIC_RADIOGEN_SEG_PROMPT_CACHE", str(tmp_path / "cache"))
    facts = collect_seg_prompt_facts(
        "R01-007",
        allow_download=False,
        radiogenomics_csv=csv_path,
    )
    assert facts.histology == "adenocarcinoma"
    assert facts.t_stage == "T2"
    assert facts.lobe == "right upper lobe"
    assert compose_seg_prompt(facts) == "CT: right upper lobe lung adenocarcinoma, T2"


def test_lung1_csv_omits_lobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "lung1.csv"
    _write_csv(
        csv_path,
        "PatientID,Histology,clinical.T.Stage",
        "LUNG1-012,squamous cell carcinoma,3",
    )
    monkeypatch.setenv("AGENTIC_RADIOGEN_SEG_PROMPT_CACHE", str(tmp_path / "cache"))
    facts = collect_seg_prompt_facts(
        "LUNG1-012",
        allow_download=False,
        radiomics_csv=csv_path,
    )
    assert facts.histology == "squamous cell carcinoma"
    assert facts.t_stage == "T3"
    assert facts.lobe == ""
    assert compose_seg_prompt(facts) == "CT: lung squamous cell carcinoma, T3"


def test_voxtell_set_prompts_uses_per_sample_embeddings() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.voxtell_weights import (
        _VoxTellBinarySeg,
    )

    seen: list[tuple[int, ...]] = []

    class DummyVoxTell(nn.Module):
        def forward(self, img, text_embedding=None):
            seen.append(tuple(int(v) for v in text_embedding.shape))
            b, _, z, y, x = img.shape
            # Mix a tiny prompt signal into logits so the two samples differ.
            scale = text_embedding[:, :, :1].reshape(b, 1, 1, 1, 1)
            return img[:, :1] + scale

    def _embed(prompt: str):
        value = 1.0 if "adenocarcinoma" in prompt else 2.0
        return torch.full((1, 1, 4), value)

    model = _VoxTellBinarySeg(
        DummyVoxTell(),
        text_embedding=torch.zeros(1, 1, 4),
        embed_fn=_embed,
    )
    model.set_prompts(
        [
            "CT: right upper lobe lung adenocarcinoma, T2",
            "CT: lung squamous cell carcinoma, T3",
        ]
    )
    x = torch.randn(2, 1, 4, 4, 4, requires_grad=True)
    y = model(x)
    assert tuple(y.shape) == (2, 2, 4, 4, 4)
    assert seen[-1] == (2, 1, 4)
    y[:, 1].sum().backward()
    assert x.grad is not None
    assert float(x.grad.abs().sum()) > 0.0


def test_biomedparse_set_prompts_encodes_each_sample() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.biomedparse_weights import (
        _BiomedParseBinarySeg,
    )

    encoded: list[str] = []

    class DummyHead(nn.Module):
        def encode_prompts(self, text, eval=True):
            del eval
            encoded.extend(list(text))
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
    model.set_prompts(
        [
            "CT: lung adenocarcinoma, T2",
            "CT: lung squamous cell carcinoma, T1",
        ]
    )
    x = torch.rand(2, 1, 3, 8, 8) * 255.0
    x.requires_grad_(True)
    y = model(x)
    assert tuple(y.shape) == (2, 2, 3, 8, 8)
    assert encoded == [
        "CT: lung adenocarcinoma, T2",
        "CT: lung squamous cell carcinoma, T1",
    ]
    y[:, 1].sum().backward()
    assert x.grad is not None


def test_train_one_epoch_keeps_image_gradient() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import train_one_epoch

    class PromptNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))
            self.seen: list[str] = []

        def set_prompts(self, prompts) -> None:
            self.seen = [str(p) for p in prompts]

        def forward(self, x):
            fg = x[:, :1] * self.scale
            return torch.cat([-fg, fg], dim=1)

    class _Loader:
        def __iter__(self):
            image = torch.rand(2, 1, 4, 4, 4)
            label = torch.zeros(2, 1, 4, 4, 4)
            label[:, :, 1:3, 1:3, 1:3] = 1.0
            yield {
                "image": image,
                "label": label,
                "prompt": [
                    "CT: lung adenocarcinoma, T2",
                    "CT: lung squamous cell carcinoma, T1",
                ],
            }

    model = PromptNet()
    loss_fn = nn.BCEWithLogitsLoss()

    def _dice_ce(logits, target):
        fg = logits[:, 1:2]
        return loss_fn(fg, target)

    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    metrics = train_one_epoch(model, _Loader(), _dice_ce, optim, torch.device("cpu"))
    assert model.seen == [
        "CT: lung adenocarcinoma, T2",
        "CT: lung squamous cell carcinoma, T1",
    ]
    assert metrics["loss"] > 0.0
    assert model.scale.grad is not None


def test_no_prompt_skips_per_case_prompt_collection(tmp_path: Path, monkeypatch) -> None:
    from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair
    from agentic_radiogen.imaging.tumor_models.finetune.torch_loop import (
        _case_prompts_for_model,
    )

    class PromptModel:
        def set_prompts(self, prompts) -> None:
            del prompts

    called = {"n": 0}

    def _boom(*_args, **_kwargs):
        called["n"] += 1
        raise AssertionError("SegPromptAgent should not run with --no-prompt")

    monkeypatch.setattr(
        "agentic_radiogen.agents.seg_prompt.SegPromptAgent",
        _boom,
    )
    case = CasePair(
        case_id="R01-001",
        image=tmp_path / "image.nii.gz",
        label=tmp_path / "label.nii.gz",
    )
    prompts = _case_prompts_for_model(
        PromptModel(),
        [case],
        allow_download=False,
        work_dir=tmp_path,
        enabled=False,
    )
    assert prompts is None
    assert called["n"] == 0
    assert not (tmp_path / "seg_prompts.json").exists()
