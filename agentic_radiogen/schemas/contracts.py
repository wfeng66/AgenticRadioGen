from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ResearchQuestion(BaseModel):
    text: str
    disease: str
    genes: list[str] = Field(default_factory=list)
    endpoints: list[str] = Field(default_factory=list)
    modality: str | None = None


class DataRequest(BaseModel):
    """Minimal, question-scoped fetch plan. Never a full-archive dump."""

    question_id: str
    disease: str
    tcga_project: str
    tcia_collection: str
    modality: str
    genes: list[str]
    clinical_fields: list[str] = Field(default_factory=list)
    immune_signatures: list[str] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    max_patients: int = 24
    organ_fraction: float = 0.3
    cut_ratio: float = 0.35
    max_genes: int | None = None
    min_altered: int = 4
    estimated_patient_count: int | None = None
    # Optional CLI overrides: restrict cohort and/or force a segmentation backend.
    patient_ids: list[str] = Field(default_factory=list)
    force_seg_model: str | None = None
    force_seg_ckpt: str | None = None


class ImageSeriesRef(BaseModel):
    patient_id: str
    series_uid: str
    modality: str
    disease: str | None = None
    local_path: str | None = None
    precomputed_features: dict[str, float] = Field(default_factory=dict)
    volume_summary: dict[str, float] = Field(default_factory=dict)


class ImageBundle(BaseModel):
    patient_ids: list[str]
    series: list[ImageSeriesRef]
    metadata: dict[str, Any] = Field(default_factory=dict)


class OmicsBundle(BaseModel):
    patient_ids: list[str]
    expression: dict[str, dict[str, float]] = Field(default_factory=dict)
    mutations: dict[str, dict[str, int]] = Field(default_factory=dict)
    clinical: dict[str, dict[str, Any]] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RadiomicMatrix(BaseModel):
    patient_ids: list[str]
    feature_names: list[str]
    features: dict[str, dict[str, float]]


class GenomicMatrix(BaseModel):
    patient_ids: list[str]
    feature_names: list[str]
    features: dict[str, dict[str, float]]


class Association(BaseModel):
    imaging_feature: str
    genomic_feature: str
    effect_size: float
    p_value: float
    q_value: float
    n: int


class ModelMetrics(BaseModel):
    # Holdout (test) metrics
    auprc: float | None = None
    c_index: float | None = None
    f1: float | None = None
    precision: float | None = None
    recall: float | None = None
    accuracy: float | None = None
    # Training-set metrics (same definitions as test)
    train_auprc: float | None = None
    train_f1: float | None = None
    train_precision: float | None = None
    train_recall: float | None = None
    train_accuracy: float | None = None
    n_train: int = 0
    n_test: int = 0
    target: str | None = None
    model: str | None = None


class ModelDiagnostics(BaseModel):
    patient_split_disjoint: bool = True
    collinear_pairs: list[tuple[str, str, float]] = Field(default_factory=list)
    multiple_testing_method: str = "fdr_bh"
    caveats: list[str] = Field(default_factory=list)


class ModelResult(BaseModel):
    associations: list[Association] = Field(default_factory=list)
    metrics: list[ModelMetrics] = Field(default_factory=list)
    diagnostics: ModelDiagnostics = Field(default_factory=ModelDiagnostics)
    promoted_findings: list[str] = Field(default_factory=list)
    # Per test-patient rows: id, features, y_true, y_pred, proba (per gene target).
    test_split_log: list[dict[str, Any]] = Field(default_factory=list)


class LiteratureSupport(BaseModel):
    finding: str
    papers: list[str] = Field(default_factory=list)
    supported: bool = False
    contradiction: str | None = None


class MappedRelatedPair(BaseModel):
    """Association linked to a literature claim via specialist soft-mapping."""

    finding: str
    imaging_feature: str
    genomic_feature: str
    literature_gene: str
    literature_radiomic_terms: list[str] = Field(default_factory=list)
    radiomic_reason: str = ""
    gene_reason: str = ""
    radiomic_score: float = 0.0
    gene_score: float = 0.0
    effect_size: float = 0.0
    q_value: float = 1.0
    papers: list[str] = Field(default_factory=list)
    aggregate_key: str = ""


class PairAggregate(BaseModel):
    """Literature claim with all cohort associations mapped under it."""

    literature_gene: str
    literature_radiomic_terms: list[str] = Field(default_factory=list)
    paper: str = ""
    supports_claim: bool = True
    n_mapped: int = 0
    best_abs_r: float = 0.0
    mapped_findings: list[str] = Field(default_factory=list)
    radiomic_map_summary: str = ""
    gene_map_summary: str = ""


class LiteratureContext(BaseModel):
    supports: list[LiteratureSupport] = Field(default_factory=list)
    unverified: list[str] = Field(default_factory=list)
    proposed_refinements: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    # Prior radiomic–gene claims used for annotation (from PubMed+LLM or static corpus).
    prior_pairs: list[dict] = Field(default_factory=list)
    search_query: str | None = None
    literature_source: str | None = None
    # Soft maps from ImagingRadiomicsAgent + GenomicsAgent when direct support is empty.
    mapped_related: list[MappedRelatedPair] = Field(default_factory=list)
    pair_aggregates: list[PairAggregate] = Field(default_factory=list)


class LoopAction(str, Enum):
    FETCH_DIFFERENT_SUBSET = "fetch_different_subset"
    CHANGE_FEATURES = "change_features"
    STOP = "stop"


class RefinementDirective(BaseModel):
    action: LoopAction
    reason: str
    new_data_request: DataRequest | None = None
    human_review_required: bool = True
    auto_promoted: list[str] = Field(default_factory=list)


class MatchPreview(BaseModel):
    n_paired: int
    n_available: int | None = None
    patient_ids: list[str]
    disease: str
    modality: str
    genes: list[str]
    download_required: bool = True
