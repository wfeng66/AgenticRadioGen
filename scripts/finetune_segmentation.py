#!/usr/bin/env python3
"""Fine-tune a tumor segmentation model on a labeled dataset.

Examples
--------
# LIDC-IDRI DICOM tree (XML pulled from sibling manifest-*/LIDC-IDRI):
python scripts/finetune_segmentation.py \\
  --model nnunet --dataset ntcia \\
  --data-path /mnt/i/Data/LungCancer/LIDC-IDRI/lidc_idri \\
  --out-ckpt outputs/finetune/nnunet_ntcia/best.pt \\
  --mode tune-only --epoch 50

# Hold out 20% for evaluation; baseline + per-epoch metrics; best ckpt:
python scripts/finetune_segmentation.py \\
  --model nnunet --dataset ntcia \\
  --data-path /mnt/i/Data/LungCancer/LIDC-IDRI/lidc_idri \\
  --out-ckpt outputs/finetune/nnunet_ntcia/best.pt \\
  --mode evl --epoch 50

# LoRA fine-tune (rank 4) instead of updating every weight:
python scripts/finetune_segmentation.py \\
  --model nnunet --dataset ntcia \\
  --data-path /mnt/i/Data/LungCancer/LIDC-IDRI/lidc_idri \\
  --out-ckpt outputs/finetune/nnunet_ntcia_lora4/best.pt \\
  --mode evl --epoch 50 --lora 4

# Foundation models (auto-download weights on first use):
#   --model voxtell          DKFZ VoxTell (CVPR 2026); pip install voxtell
#   --model biomedparse_v2   Microsoft BiomedParse v2
#     Weights are gated: accept https://huggingface.co/microsoft/BiomedParse
#     then export HF_TOKEN (or hf auth login). Or set
#     AGENTIC_RADIOGEN_BIOMEDPARSE_CKPT to a local biomedparse_v2.ckpt.
#     Current v2 source needs hydra-core fvcore timm transformers==4.40.0 safetensors.
#     Transformers 5.x disables torch<2.6 and the tokenizer then claims PyTorch is missing.
#     A cached pre-2026-09 tree that still imports detectron2 is refreshed automatically.
# Optional default prompts: AGENTIC_RADIOGEN_VOXTELL_PROMPT / AGENTIC_RADIOGEN_BIOMEDPARSE_PROMPT
# VoxTell / BiomedParse also take per-case prompts from shared NSCLC / LUAD / LUSC
# fields (histology, T-stage, lobe/laterality when present). Fallback: "CT: lung tumor".
# Pass --no-prompt to skip per-case prompts and fine-tune with that original default.
# Custom VoxTell prompts need Qwen3-Embedding-4B the first time they are encoded.

# ``--model nnunet`` auto-downloads Task006_Lung (Zenodo #4003545) into
# data_cache/seg_models/nnunet_msd_lung/ on first use if weights are missing.

Dataset layouts under ``--data-path``
-------------------------------------
- LIDC-IDRI: ``LIDC-IDRI-*/<study>/<series>/*.dcm`` (+ XML in-tree or
  sibling ``manifest-*/LIDC-IDRI``). NIfTI cache: ``<root>/_finetune_cache/``.
- NSCLC-Radiogenomics (``--dataset nsclc``): ``R01-*/<study>/<series>/*.dcm``
  with DICOM-SEG tumor masks. Point at the Version-4 root or the nested
  ``NSCLC Radiogenomics`` folder. NIfTI cache: ``<root>/_finetune_cache/``.
- NSCLC-Radiomics (``--dataset nsclc-r``): ``LUNG1-*/<study>/<series>/*.dcm``
  with DICOM-SEG; only Neoplasm/GTV segments are kept.
- Lung-PET-CT-Dx (``--dataset lung-pet-ct-dx``): ``Lung_Dx-*/...`` CT only
  (PET ignored) + separate TCIA PASCAL VOC XML Annotation Box Files.
- Combined (``--dataset all``): NSCLC-Radiogenomics + NSCLC-Radiomics +
  Lung-PET-CT-Dx under a parent ``--data-path`` (e.g. ``.../LungCancer``).
  **Excludes LIDC-IDRI.**
- ``imagesTr/`` + ``labelsTr/`` (nnU-Net raw)
- ``images/`` + ``labels/`` (matched stems)
- ``<case_id>/{image,label}.nii.gz`` (per-case folders)

Optional: ``AGENTIC_RADIOGEN_LIDC_MAX_CASES=N`` /
``AGENTIC_RADIOGEN_NSCLC_MAX_CASES=N`` limits how many patients are converted
on first run (useful for smoke tests).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_radiogen.imaging.tumor_models.finetune import (
    FineTuneConfig,
    list_datasets,
    list_finetune_models,
    run_finetune,
)


def build_parser() -> argparse.ArgumentParser:
    models = ", ".join(list_finetune_models())
    datasets = ", ".join(sorted(list_datasets()))
    p = argparse.ArgumentParser(
        description=(
            "Fine-tune a tumor segmentation model. "
            f"Models: {models}. Datasets: {datasets}."
        )
    )
    p.add_argument(
        "--model",
        default=None,
        help=(
            "Model to fine-tune (e.g. nnunet, nnunet_msd_lung, vista3d / "
            "vista-3d / monai_vista3d, voxtell, biomedparse_v2, "
            "monai_swin_unetr_ssl). Catalog pretrained weights are resolved "
            "automatically: nnunet → Task006_Lung (Zenodo #4003545); "
            "vista3d → HuggingFace MONAI/vista3d; voxtell → mrokuss/VoxTell "
            "voxtell_v1.1 (pip install voxtell); biomedparse_v2 → "
            "microsoft/BiomedParse biomedparse_v2.ckpt. Same datasets / "
            "--mode / --no-tune / freeze / augm / --lora logic for all models. "
            "Use --in-ckpt only to continue a prior fine-tune (baseline still "
            "uses the catalog download). Pass --no-download to disable fetches."
        ),
    )
    p.add_argument(
        "--dataset",
        default="ntcia",
        help="Dataset name / layout alias (default: ntcia). "
        f"Known: {datasets}.",
    )
    p.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Root folder of the labeled dataset (NIfTI pairs).",
    )
    p.add_argument(
        "--out-ckpt",
        type=Path,
        default=None,
        help="Where to write the fine-tuned checkpoint "
        "(best eval-Dice in --mode evl; last epoch in tune-only).",
    )
    p.add_argument(
        "--in-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional prior fine-tune checkpoint to CONTINUE training from. "
            "Baseline metrics always use the immutable catalog download "
            "(data_cache/.../*.pristine), never this file. "
            "When omitted, fine-tune also starts from the catalog weights."
        ),
    )
    p.add_argument(
        "--mode",
        default="tune-only",
        choices=["tune-only", "evl", "eval"],
        help=(
            "tune-only: train on all data. "
            "evl/eval: hold out 20%% for evaluation; print baseline metrics "
            "before fine-tune and train/eval metrics each epoch; save best ckpt. "
            "The train/eval case IDs are written to <work-dir>/split.json and "
            "reused on later runs (override with --split-log)."
        ),
    )
    p.add_argument(
        "--no-tune",
        action="store_true",
        help=(
            "Skip fine-tuning. Force the evl holdout split, load catalog "
            "(or --in-ckpt) weights, and evaluate all metrics on the eval set "
            "only. Writes prediction masks under <work-dir>/pred_masks/."
        ),
    )
    p.add_argument(
        "--split-log",
        type=Path,
        default=None,
        help=(
            "JSON file recording train/eval case IDs for --mode evl "
            "(default: <work-dir>/split.json). Reused when present so splits "
            "stay fixed across runs."
        ),
    )
    p.add_argument(
        "--epoch",
        "--epochs",
        dest="epoch",
        type=int,
        default=50,
        help="Number of fine-tune epochs (default: 50).",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch / history directory "
        "(default: outputs/finetune/<model>_<dataset>_<mode>).",
    )
    p.add_argument("--fold", type=int, default=0, help="Reserved (default 0).")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (nnU-Net backend auto-lowers 1e-4 → 1e-5 unless overridden).",
    )
    p.add_argument(
        "--freeze",
        type=int,
        default=10,
        metavar="N",
        help=(
            "Freeze encoder/backbone for the first N epochs, then unfreeze "
            "(default: 10). Pass 0 to train all weights from epoch 1."
        ),
    )
    p.add_argument(
        "--augm",
        action="store_true",
        help=(
            "Enable train-time augmentations: axis flips, 90° in-plane rotations, "
            "mild intensity jitter (off unless this flag is set). Eval unaugmented."
        ),
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="Eval holdout fraction when --mode evl (default: 0.2).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument(
        "--device",
        default="cuda",
        help="Torch device (default: cuda).",
    )
    p.add_argument(
        "--lora",
        type=int,
        default=None,
        metavar="R",
        help=(
            "LoRA fine-tune with rank R (e.g. --lora 4). Freezes pretrained "
            "Conv/Linear weights and trains low-rank adapters only. "
            "Omit for ordinary full fine-tune."
        ),
    )
    p.add_argument(
        "--cut-ratio",
        type=float,
        default=0.35,
        help=(
            "Organ FOV cut threshold (default: 0.35), same as the live pipeline. "
            "Crops to the TotalSegmentator disease organ (+10 px) when air / "
            "organ-voxel fraction is below this, or series metadata is not a "
            "focused disease-site CT. Applied before model-specific preprocess."
        ),
    )
    p.add_argument(
        "--no-organ-cut",
        action="store_true",
        help="Disable organ FOV crop; feed the full cached CT FOV to the model.",
    )
    p.add_argument(
        "--no-prompt",
        action="store_true",
        help=(
            "Turn per-case text prompts off. VoxTell and BiomedParse then "
            "fine-tune with the original default prompt "
            "('lung tumor', or AGENTIC_RADIOGEN_VOXTELL_PROMPT / "
            "AGENTIC_RADIOGEN_BIOMEDPARSE_PROMPT). Models without text "
            "prompts are unchanged."
        ),
    )
    p.add_argument(
        "--no-download",
        action="store_true",
        help=(
            "Do not auto-download pretrained weights if missing. "
            "By default, nnunet/nnunet_msd_lung fetches Task006_Lung from "
            "Zenodo #4003545 when the cache is empty."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover cases + resolve checkpoint; skip actual training.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="Print known models/datasets and exit.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        print(
            json.dumps(
                {"models": list_finetune_models(), "datasets": list_datasets()},
                indent=2,
            )
        )
        return 0

    missing = [
        name
        for name, val in (
            ("--model", args.model),
            ("--data-path", args.data_path),
            ("--out-ckpt", args.out_ckpt),
        )
        if val is None
    ]
    if missing:
        parser.error("the following arguments are required: " + ", ".join(missing))

    mode = "evl" if args.mode == "eval" else args.mode
    if args.no_tune and mode == "tune-only":
        mode = "evl"

    cfg = FineTuneConfig(
        model=args.model,
        dataset=args.dataset,
        data_path=args.data_path,
        out_ckpt=args.out_ckpt,
        in_ckpt=args.in_ckpt,
        work_dir=args.work_dir,
        mode=mode,
        epochs=args.epoch,
        fold=args.fold,
        batch_size=args.batch_size,
        lr=args.lr,
        val_frac=args.val_frac,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
        allow_download=not args.no_download,
        dry_run=args.dry_run,
        freeze_epochs=max(0, int(args.freeze)),
        augm=bool(args.augm),
        no_tune=bool(args.no_tune),
        split_log=args.split_log,
        organ_cut=not bool(args.no_organ_cut),
        cut_ratio=float(args.cut_ratio),
        lora_rank=(int(args.lora) if args.lora is not None else None),
        no_prompt=bool(args.no_prompt),
    )
    if cfg.lora_rank is not None and int(cfg.lora_rank) < 1:
        parser.error("--lora rank must be an integer >= 1")
    result = run_finetune(cfg)
    payload = {
        "out_ckpt": str(result.out_ckpt),
        "work_dir": str(result.work_dir),
        "mode": result.mode,
        "n_train": result.n_train,
        "n_eval": result.n_val,
        "model": result.model,
        "dataset": result.dataset,
        "notes": result.notes,
        "baseline_metrics": result.baseline_metrics,
        "best_metrics": result.best_metrics,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
