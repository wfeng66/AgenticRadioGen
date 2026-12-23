"""Collect segmentation-prompt fields shared by LUAD, LUSC, and NSCLC tables.

Shared fields only:
- histology
- T stage (pathologic on TCGA / Radiogenomics; clinical on Lung1)
- lobe / laterality when that cohort records it

Fields that exist on only one side (gross cm, central/peripheral, pleural, %GG)
are ignored so NSCLC training and LUAD/LUSC inference see the same prompt schema.
"""

from __future__ import annotations

import csv
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentic_radiogen.data.http_json import get_bytes
from agentic_radiogen.util.progress import log

_RADIOGENOMICS_CSV_URL = (
    "https://www.cancerimagingarchive.net/wp-content/uploads/"
    "NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv"
)
_RADIOMICS_CSV_URL = (
    "https://www.cancerimagingarchive.net/wp-content/uploads/"
    "NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv"
)
_CACHE_DIR = Path.cwd() / "data_cache" / "seg_prompts"

_R01_RE = re.compile(r"^(R01|AMC)-", re.IGNORECASE)
_LUNG1_RE = re.compile(r"^LUNG1-", re.IGNORECASE)
_TCGA_RE = re.compile(r"^TCGA-", re.IGNORECASE)

_LOBE_FROM_TOKEN = {
    "rul": "right upper lobe",
    "rml": "right middle lobe",
    "rll": "right lower lobe",
    "lul": "left upper lobe",
    "lll": "left lower lobe",
    "l lingula": "left upper lobe",
    "lingula": "left upper lobe",
    "r-upper": "right upper lobe",
    "r-middle": "right middle lobe",
    "r-lower": "right lower lobe",
    "l-upper": "left upper lobe",
    "l-lower": "left lower lobe",
    "right upper": "right upper lobe",
    "right middle": "right middle lobe",
    "right lower": "right lower lobe",
    "left upper": "left upper lobe",
    "left lower": "left lower lobe",
}


@dataclass(frozen=True)
class SegPromptFacts:
    case_id: str
    cohort: str
    histology: str = ""
    t_stage: str = ""
    lobe: str = ""
    laterality: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in asdict(self).items()}


def prompt_cache_dir() -> Path:
    env = (os.environ.get("AGENTIC_RADIOGEN_SEG_PROMPT_CACHE") or "").strip()
    return Path(env).expanduser() if env else _CACHE_DIR


def collect_seg_prompt_facts(
    case_id: str,
    *,
    disease: str | None = None,
    allow_download: bool = True,
    radiogenomics_csv: Path | None = None,
    radiomics_csv: Path | None = None,
) -> SegPromptFacts:
    """Return shared facts for one case. Missing values stay empty."""
    cid = str(case_id or "").strip()
    if not cid:
        return SegPromptFacts(case_id="", cohort="unknown")
    cached = _read_fact_cache(cid)
    if cached is not None:
        return cached
    facts = SegPromptFacts(case_id=cid, cohort="unknown")
    try:
        if _R01_RE.match(cid):
            facts = _from_radiogenomics(
                cid,
                csv_path=radiogenomics_csv,
                allow_download=allow_download,
            )
        elif _LUNG1_RE.match(cid):
            facts = _from_radiomics(
                cid,
                csv_path=radiomics_csv,
                allow_download=allow_download,
            )
        elif _TCGA_RE.match(cid):
            facts = _from_tcga(cid, allow_download=allow_download)
    except Exception as exc:
        log(f"[seg-prompt] {cid}: clinical lookup failed ({exc})", enabled=True)
        facts = SegPromptFacts(case_id=cid, cohort=_cohort_of(cid), source="error")
    facts = _fill_histology_from_disease(facts, disease)
    if facts.source not in {"error", "csv-missing", "download-off"}:
        _write_fact_cache(facts)
    return facts


def compose_seg_prompt(facts: SegPromptFacts) -> str:
    """Short CT prompt from shared fields. Falls back to ``lung tumor``."""
    bits: list[str] = []
    if facts.lobe:
        bits.append(facts.lobe)
    elif facts.laterality in {"left", "right"}:
        bits.append(f"{facts.laterality} lung")
    if facts.histology:
        bits.append(f"lung {facts.histology}")
    else:
        bits.append("lung tumor")
    text = "CT: " + " ".join(bits)
    if facts.t_stage:
        text += f", {facts.t_stage}"
    return text


def prompt_for_case(
    case_id: str,
    *,
    disease: str | None = None,
    allow_download: bool = True,
) -> str:
    return compose_seg_prompt(
        collect_seg_prompt_facts(
            case_id, disease=disease, allow_download=allow_download
        )
    )


def prompts_for_cases(
    case_ids: list[str],
    *,
    disease: str | None = None,
    allow_download: bool = True,
) -> dict[str, str]:
    return {
        cid: prompt_for_case(cid, disease=disease, allow_download=allow_download)
        for cid in case_ids
    }


def _cohort_of(case_id: str) -> str:
    if _R01_RE.match(case_id):
        return "nsclc-radiogenomics"
    if _LUNG1_RE.match(case_id):
        return "nsclc-radiomics"
    if _TCGA_RE.match(case_id):
        return "tcga"
    return "unknown"


def _fill_histology_from_disease(
    facts: SegPromptFacts, disease: str | None
) -> SegPromptFacts:
    if facts.histology:
        return facts
    hist = _normalize_histology(disease or "")
    if not hist:
        token = (disease or "").lower()
        if "luad" in token or "adenocarcinoma" in token:
            hist = "adenocarcinoma"
        elif "lusc" in token or "squamous" in token:
            hist = "squamous cell carcinoma"
    if not hist:
        return facts
    return SegPromptFacts(
        case_id=facts.case_id,
        cohort=facts.cohort,
        histology=hist,
        t_stage=facts.t_stage,
        lobe=facts.lobe,
        laterality=facts.laterality,
        source=(facts.source + "+disease").strip("+"),
    )


def _from_radiogenomics(
    case_id: str,
    *,
    csv_path: Path | None,
    allow_download: bool,
) -> SegPromptFacts:
    path = csv_path or _ensure_csv(
        "nsclc_radiogenomics_clinical.csv",
        _RADIOGENOMICS_CSV_URL,
        env_name="AGENTIC_RADIOGEN_NSCLC_CLINICAL_CSV",
        allow_download=allow_download,
    )
    row = _row_by_id(path, case_id, id_keys=("Case ID", "case_id", "PatientID"))
    if row is None:
        return SegPromptFacts(
            case_id=case_id, cohort="nsclc-radiogenomics", source="csv-missing"
        )
    lobe = ""
    loc_map = {
        "Tumor Location (choice=RUL)": "right upper lobe",
        "Tumor Location (choice=RML)": "right middle lobe",
        "Tumor Location (choice=RLL)": "right lower lobe",
        "Tumor Location (choice=LUL)": "left upper lobe",
        "Tumor Location (choice=LLL)": "left lower lobe",
        "Tumor Location (choice=L Lingula)": "left upper lobe",
    }
    checked = [
        label
        for key, label in loc_map.items()
        if str(_row_get(row, key)).strip().lower() == "checked"
    ]
    if len(checked) == 1:
        lobe = checked[0]
    laterality = ""
    if lobe.startswith("right"):
        laterality = "right"
    elif lobe.startswith("left"):
        laterality = "left"
    return SegPromptFacts(
        case_id=case_id,
        cohort="nsclc-radiogenomics",
        histology=_normalize_histology(_row_get(row, "Histology")),
        t_stage=_normalize_t_stage(_row_get(row, "Pathological T stage")),
        lobe=lobe,
        laterality=laterality,
        source="nsclc-radiogenomics-csv",
    )


def _from_radiomics(
    case_id: str,
    *,
    csv_path: Path | None,
    allow_download: bool,
) -> SegPromptFacts:
    path = csv_path or _ensure_csv(
        "nsclc_radiomics_lung1_clinical.csv",
        _RADIOMICS_CSV_URL,
        env_name="AGENTIC_RADIOGEN_LUNG1_CLINICAL_CSV",
        allow_download=allow_download,
    )
    row = _row_by_id(path, case_id, id_keys=("PatientID", "patient_id", "Case ID"))
    if row is None:
        return SegPromptFacts(
            case_id=case_id, cohort="nsclc-radiomics", source="csv-missing"
        )
    return SegPromptFacts(
        case_id=case_id,
        cohort="nsclc-radiomics",
        histology=_normalize_histology(_row_get(row, "Histology")),
        t_stage=_normalize_t_stage(
            _row_get(row, "clinical.T.Stage") or _row_get(row, "Clinical.T.Stage")
        ),
        source="nsclc-radiomics-csv",
    )


def _from_tcga(case_id: str, *, allow_download: bool) -> SegPromptFacts:
    if not allow_download:
        return SegPromptFacts(case_id=case_id, cohort="tcga", source="download-off")
    from agentic_radiogen.data.gdc_client import GdcClient

    gdc = GdcClient()
    hit = gdc.get_seg_prompt_case(case_id)
    diagnosis = _primary_lung_diagnosis(hit or {})
    histology = _normalize_histology(
        str(diagnosis.get("primary_diagnosis") or "")
    )
    t_stage = _normalize_t_stage(str(diagnosis.get("ajcc_pathologic_t") or ""))
    laterality = _normalize_laterality(str(diagnosis.get("laterality") or ""))
    lobe = _lobe_from_harmonized(
        laterality, str(diagnosis.get("tissue_or_organ_of_origin") or "")
    )
    xml_lobe, xml_lat = _lobe_from_clinical_xml(gdc, case_id)
    if xml_lobe:
        lobe = xml_lobe
    if xml_lat and not laterality:
        laterality = xml_lat
    if lobe.startswith("right"):
        laterality = laterality or "right"
    elif lobe.startswith("left"):
        laterality = laterality or "left"
    project = str(((hit or {}).get("project") or {}).get("project_id") or "tcga")
    return SegPromptFacts(
        case_id=case_id,
        cohort=project,
        histology=histology,
        t_stage=t_stage,
        lobe=lobe,
        laterality=laterality,
        source="gdc",
    )


def _primary_lung_diagnosis(hit: dict[str, Any]) -> dict[str, Any]:
    diagnoses = [d for d in (hit.get("diagnoses") or []) if isinstance(d, dict)]
    lungish = []
    for d in diagnoses:
        site = " ".join(
            str(d.get(k) or "")
            for k in (
                "tissue_or_organ_of_origin",
                "site_of_resection_or_biopsy",
                "primary_diagnosis",
            )
        ).lower()
        if "lung" in site or "bronch" in site or "adenocarcinoma" in site or "squamous" in site:
            lungish.append(d)
    pool = lungish or diagnoses
    for d in pool:
        if str(d.get("classification_of_tumor") or "").lower() == "primary":
            return d
        if d.get("diagnosis_is_primary_disease") is True:
            return d
    return pool[0] if pool else {}


def _lobe_from_clinical_xml(gdc: Any, case_id: str) -> tuple[str, str]:
    try:
        files = gdc.list_clinical_files(case_id)
    except Exception:
        return "", ""
    xml_files = [
        f
        for f in files
        if str(f.get("data_format") or "").upper() == "BCR XML"
        or str(f.get("file_name") or "").lower().endswith(".xml")
    ]
    xml_files = [
        f
        for f in xml_files
        if "clinical" in str(f.get("file_name") or "").lower()
        or str(f.get("data_type") or "") == "Clinical Supplement"
    ] or xml_files
    if not xml_files:
        return "", ""
    try:
        raw = gdc.download_file(str(xml_files[0]["file_id"]))
        if raw[:2] == b"PK":
            import zipfile
            from io import BytesIO

            with zipfile.ZipFile(BytesIO(raw)) as zf:
                xml_name = next(
                    n for n in zf.namelist() if n.lower().endswith(".xml")
                )
                raw = zf.read(xml_name)
        root = ET.fromstring(raw)
    except Exception:
        return "", ""
    subdiv = ""
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "anatomic_neoplasm_subdivision" and (el.text or "").strip():
            subdiv = (el.text or "").strip()
            break
    lobe = _normalize_lobe(subdiv)
    laterality = "right" if lobe.startswith("right") else "left" if lobe.startswith("left") else ""
    return lobe, laterality


def _lobe_from_harmonized(laterality: str, tissue: str) -> str:
    tissue_l = (tissue or "").strip().lower()
    side = laterality if laterality in {"left", "right"} else ""
    if "upper lobe" in tissue_l and side:
        return f"{side} upper lobe"
    if "middle lobe" in tissue_l:
        return "right middle lobe"
    if "lower lobe" in tissue_l and side:
        return f"{side} lower lobe"
    return _normalize_lobe(tissue)


def _normalize_lobe(raw: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", (raw or "").strip().lower()).strip()
    if not text or text in {"not reported", "unknown", "lung nos", "lung"}:
        return ""
    compact = text.replace(" ", "")
    for key, label in _LOBE_FROM_TOKEN.items():
        if key.replace(" ", "") in compact or key in text:
            return label
    return ""


def _normalize_laterality(raw: str) -> str:
    text = (raw or "").strip().lower()
    if text in {"left", "right"}:
        return text
    return ""


def _normalize_histology(raw: str) -> str:
    text = (raw or "").strip().lower()
    if not text or text in {"na", "n/a", "not collected", "not reported", "nos"}:
        return ""
    if "squamous" in text:
        return "squamous cell carcinoma"
    if "adenocarcinoma" in text or "bronchiolo" in text:
        return "adenocarcinoma"
    if "large cell" in text:
        return "large cell carcinoma"
    if "nsclc" in text or "non-small" in text or "non small" in text:
        return "non-small cell lung carcinoma"
    return ""


def _normalize_t_stage(raw: str) -> str:
    text = (raw or "").strip().upper().replace(" ", "")
    if not text or text in {"NA", "N/A", "NOTCOLLECTED", "TX", "T0", "TIS"}:
        return ""
    if text in {"1", "2", "3", "4"}:
        return f"T{text}"
    match = re.match(r"T?([1-4])", text)
    if match:
        return f"T{match.group(1)}"
    return ""


def _ensure_csv(
    filename: str,
    url: str,
    *,
    env_name: str,
    allow_download: bool,
) -> Path:
    env = (os.environ.get(env_name) or "").strip()
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
    dest = prompt_cache_dir() / filename
    if dest.is_file() and dest.stat().st_size > 50:
        return dest
    if not allow_download:
        raise FileNotFoundError(f"Clinical CSV missing: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(get_bytes(url, timeout=120))
    return dest


def _row_by_id(
    path: Path, case_id: str, *, id_keys: tuple[str, ...]
) -> dict[str, str] | None:
    want = case_id.strip().upper()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            for key in id_keys:
                value = str(row.get(key) or "").strip()
                if value.upper() == want:
                    return {str(k): str(v) if v is not None else "" for k, v in row.items()}
            # Radiogenomics header can carry a trailing space on Histology.
            for key, value in row.items():
                if str(key).strip() in id_keys and str(value or "").strip().upper() == want:
                    return {str(k): str(v) if v is not None else "" for k, v in row.items()}
    return None


def _row_get(row: dict[str, str], key: str) -> str:
    if key in row:
        return str(row.get(key) or "")
    for existing, value in row.items():
        if str(existing).strip() == key:
            return str(value or "")
    return ""


def _fact_cache_path(case_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id)
    return prompt_cache_dir() / "facts" / f"{safe}.json"


def _read_fact_cache(case_id: str) -> SegPromptFacts | None:
    path = _fact_cache_path(case_id)
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(blob, dict):
        return None
    return SegPromptFacts(
        case_id=str(blob.get("case_id") or case_id),
        cohort=str(blob.get("cohort") or "unknown"),
        histology=str(blob.get("histology") or ""),
        t_stage=str(blob.get("t_stage") or ""),
        lobe=str(blob.get("lobe") or ""),
        laterality=str(blob.get("laterality") or ""),
        source=str(blob.get("source") or "cache"),
    )


def _write_fact_cache(facts: SegPromptFacts) -> None:
    if not facts.case_id:
        return
    path = _fact_cache_path(facts.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(facts.to_dict(), indent=2) + "\n", encoding="utf-8")
