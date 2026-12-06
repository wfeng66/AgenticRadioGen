"""Dataset discovery for segmentation fine-tuning.

Supported layouts (any may be used under ``--data-path``):

1. nnU-Net style::

       <root>/imagesTr/<id>_0000.nii.gz
       <root>/labelsTr/<id>.nii.gz

2. Flat paired NIfTI::

       <root>/images/<id>.nii.gz
       <root>/labels/<id>.nii.gz

3. Case folders::

       <root>/<case_id>/image.nii.gz
       <root>/<case_id>/label.nii.gz

4. LIDC-IDRI TCIA DICOM (+ XML in-tree or sibling ``manifest-*/LIDC-IDRI``)::

       <root>/LIDC-IDRI-0001/<study>/<series>/*.dcm
       # XML often at: ../manifest-*/LIDC-IDRI/LIDC-IDRI-0001/.../*.xml

``--dataset ntcia`` / ``lidc`` auto-detects the LIDC-IDRI tree and caches NIfTI
pairs under ``<root>/_finetune_cache/``.

``--dataset nsclc`` auto-detects NSCLC-Radiogenomics (TCIA) CT + DICOM-SEG and
caches NIfTI under ``<root>/_finetune_cache/``.

``--dataset nsclc-r`` / ``nsclc-radiomics``: NSCLC-Radiomics ``LUNG1-*`` CT +
DICOM-SEG (tumor/GTV segments only).

``--dataset lung-pet-ct-dx``: Lung-PET-CT-Dx CT only (PET ignored) + separate
PASCAL VOC XML bounding-box annotations rasterized to weak masks.

``--dataset all``: combine NSCLC-Radiogenomics + NSCLC-Radiomics +
Lung-PET-CT-Dx under ``--data-path`` (typically the parent LungCancer folder).
**Excludes LIDC-IDRI.**
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from agentic_radiogen.imaging.tumor_models.finetune.base import CasePair
from agentic_radiogen.imaging.tumor_models.finetune.lidc_idri import (
    discover_lidc_cases,
    looks_like_lidc_root,
    resolve_data_path,
)
from agentic_radiogen.imaging.tumor_models.finetune.lung_pet_ct_dx import (
    discover_lung_pet_ct_dx_cases,
    looks_like_lung_pet_ct_dx_root,
)
from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiogenomics import (
    discover_nsclc_cases,
    looks_like_nsclc_root,
)
from agentic_radiogen.imaging.tumor_models.finetune.nsclc_radiomics import (
    discover_nsclc_radiomics_cases,
    looks_like_nsclc_radiomics_root,
)
from agentic_radiogen.util.progress import log

_IMAGE_NAMES = (
    "image.nii.gz",
    "image.nii",
    "ct.nii.gz",
    "ct.nii",
    "volume.nii.gz",
    "img.nii.gz",
)
_LABEL_NAMES = (
    "label.nii.gz",
    "label.nii",
    "segmentation.nii.gz",
    "segmentation.nii",
    "mask.nii.gz",
    "mask.nii",
    "seg.nii.gz",
    "gt.nii.gz",
)

_NIFTI_RE = re.compile(r"\.(nii(\.gz)?)$", re.IGNORECASE)


def list_datasets() -> dict[str, str]:
    return {
        "ntcia": (
            "Lung TCIA helper alias. Auto-detects LIDC-IDRI DICOM+XML and/or "
            "NSCLC-Radiogenomics CT+SEG under --data-path "
            "(caches NIfTI to <root>/_finetune_cache)."
        ),
        "lidc": "LIDC-IDRI TCIA DICOM (+ XML annotations); same as ntcia LIDC path.",
        "lidc-idri": "Alias for lidc.",
        "nsclc": (
            "NSCLC-Radiogenomics (TCIA): patient/study/series DICOM with "
            "DICOM-SEG tumor masks (~144/211 labeled). Caches NIfTI to "
            "<root>/_finetune_cache/."
        ),
        "nsclc-radiogenomics": "Alias for nsclc.",
        "nsclc-r": (
            "NSCLC-Radiomics (TCIA): LUNG1-* CT + DICOM-SEG; keeps Neoplasm/GTV "
            "segments only (organs dropped). Caches NIfTI to "
            "<root>/_finetune_cache/."
        ),
        "nsclc-radiomics": "Alias for nsclc-r.",
        "lung-pet-ct-dx": (
            "Lung-PET-CT-Dx (TCIA): CT only (PET ignored) + separate PASCAL VOC "
            "XML bounding boxes rasterized to weak masks. Place Annotation*/ "
            "next to the DICOM root if not already present."
        ),
        "all": (
            "Combine NSCLC-Radiogenomics + NSCLC-Radiomics + Lung-PET-CT-Dx "
            "under --data-path (parent folder OK). Excludes LIDC-IDRI nodule cases."
        ),
        "generic": "Generic image/label NIfTI pairs.",
        "nnunet": "nnU-Net raw layout (imagesTr/ + labelsTr/).",
    }


def discover_cases(
    dataset: str,
    data_path: Path,
    *,
    verbose: bool = True,
    cache_dir: Path | None = None,
) -> list[CasePair]:
    """Return paired image/label cases for ``dataset`` under ``data_path``."""
    root = resolve_data_path(Path(data_path).expanduser())
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    name = (dataset or "generic").strip().lower().replace("_", "-")
    search_roots = _search_roots(name, root)

    cases: list[CasePair] = []
    seen: set[str] = set()

    shared_cache = cache_dir or (root / "_finetune_cache")
    max_cases = _max_cases_env()

    # Combined tumor datasets (explicitly excludes LIDC-IDRI).
    if name == "all":
        return _discover_all_except_lidc(
            root,
            search_roots=search_roots,
            shared_cache=shared_cache,
            max_cases=max_cases,
            verbose=verbose,
        )

    # Prefer LIDC DICOM+XML when the tree matches (or dataset explicitly asks).
    want_lidc = name in {"ntcia", "lidc", "lidc-idri", "lidcidri"} or any(
        looks_like_lidc_root(base) for base in search_roots
    )
    if want_lidc:
        lidc_bases = [b for b in search_roots if looks_like_lidc_root(b)]
        for base in lidc_bases:
            for case in discover_lidc_cases(
                base,
                cache_dir=shared_cache,
                max_cases=max_cases,
                verbose=verbose,
            ):
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)
        if not cases:
            cached = _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_LIDC)
            if cached and verbose:
                log(
                    f"[finetune] DICOM/XML pairing yielded 0 cases; "
                    f"reusing {len(cached)} NIfTI pair(s) from {shared_cache}",
                    enabled=True,
                )
            for case in cached:
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)

    # NSCLC-Radiogenomics: CT + DICOM-SEG (different layout from LIDC XML).
    want_nsclc = name in {
        "nsclc",
        "nsclc-radiogenomics",
        "nsclc-radiogenomic",
        "nsclcradiogenomics",
        "ntcia",
    } or any(looks_like_nsclc_root(base) for base in search_roots)
    # Do not auto-trigger radiogenomics when the user asked for radiomics / PET-CT-Dx.
    if name in {
        "nsclc-r",
        "nsclc-radiomics",
        "nsclcradiomics",
        "lung-pet-ct-dx",
        "lungpetctdx",
        "all",
    }:
        want_nsclc = False
    if want_nsclc and not cases:
        nsclc_bases = [b for b in search_roots if looks_like_nsclc_root(b)]
        if not nsclc_bases and looks_like_nsclc_root(root):
            nsclc_bases = [root]
        for base in nsclc_bases:
            for case in discover_nsclc_cases(
                base,
                cache_dir=shared_cache,
                max_cases=max_cases,
                verbose=verbose,
            ):
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)
        if not cases:
            cached = _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_NSCLC)
            if cached and verbose:
                log(
                    f"[finetune] NSCLC CT/SEG pairing yielded 0 cases; "
                    f"reusing {len(cached)} NIfTI pair(s) from {shared_cache}",
                    enabled=True,
                )
            for case in cached:
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)

    # NSCLC-Radiomics: LUNG1-* CT + multi-organ DICOM-SEG (tumor/GTV only).
    want_nsclc_r = name in {
        "nsclc-r",
        "nsclc-radiomics",
        "nsclcradiomics",
    } or any(looks_like_nsclc_radiomics_root(base) for base in search_roots)
    if name in {
        "nsclc",
        "nsclc-radiogenomics",
        "lung-pet-ct-dx",
        "lungpetctdx",
        "all",
    }:
        want_nsclc_r = name in {"nsclc-r", "nsclc-radiomics", "nsclcradiomics"}
    if want_nsclc_r and not cases:
        bases = [b for b in search_roots if looks_like_nsclc_radiomics_root(b)]
        if not bases and looks_like_nsclc_radiomics_root(root):
            bases = [root]
        for base in bases:
            for case in discover_nsclc_radiomics_cases(
                base,
                cache_dir=shared_cache,
                max_cases=max_cases,
                verbose=verbose,
            ):
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)
        if not cases:
            cached = _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_NSCLC_R)
            if cached and verbose:
                log(
                    f"[finetune] NSCLC-Radiomics CT/SEG pairing yielded 0 cases; "
                    f"reusing {len(cached)} NIfTI pair(s) from {shared_cache}",
                    enabled=True,
                )
            for case in cached:
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)

    # Lung-PET-CT-Dx: CT only + VOC XML boxes (PET ignored).
    want_lung_dx = name in {
        "lung-pet-ct-dx",
        "lungpetctdx",
        "lung-pet-ct",
    } or any(looks_like_lung_pet_ct_dx_root(base) for base in search_roots)
    if name in {
        "nsclc",
        "nsclc-r",
        "nsclc-radiomics",
        "nsclc-radiogenomics",
        "lidc",
        "ntcia",
        "all",
    }:
        want_lung_dx = name in {"lung-pet-ct-dx", "lungpetctdx", "lung-pet-ct"}
    if want_lung_dx and not cases:
        bases = [b for b in search_roots if looks_like_lung_pet_ct_dx_root(b)]
        if not bases and looks_like_lung_pet_ct_dx_root(root):
            bases = [root]
        for base in bases:
            for case in discover_lung_pet_ct_dx_cases(
                base,
                cache_dir=shared_cache,
                max_cases=max_cases,
                verbose=verbose,
            ):
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)
        if not cases:
            cached = _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_LUNG_DX)
            if cached and verbose:
                log(
                    f"[finetune] Lung-PET-CT-Dx CT/XML pairing yielded 0 cases; "
                    f"reusing {len(cached)} NIfTI pair(s) from {shared_cache}",
                    enabled=True,
                )
            for case in cached:
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                cases.append(case)

    if not cases:
        for base in search_roots:
            if base.name.lower() == "_finetune_cache":
                continue
            for finder in (_from_nnunet_raw, _from_flat_pairs, _from_case_folders):
                for case in finder(base):
                    if case.case_id in seen:
                        continue
                    seen.add(case.case_id)
                    cases.append(case)

    cases.sort(key=lambda c: c.case_id)
    if not cases:
        raise FileNotFoundError(
            f"No image/label pairs found under {root} for dataset='{name}'. "
            "Supported: imagesTr/labelsTr, images/labels, <case>/{image,label}.nii.gz, "
            "LIDC-IDRI DICOM+XML, NSCLC-Radiogenomics CT+SEG, "
            "NSCLC-Radiomics (nsclc-r) CT+SEG, or Lung-PET-CT-Dx CT+XML boxes."
        )
    log(
        f"[finetune] Discovered {len(cases)} labeled cases "
        f"(dataset={name}, root={root})",
        enabled=verbose,
    )
    return cases


def _max_cases_env() -> int | None:
    for key in (
        "AGENTIC_RADIOGEN_LIDC_MAX_CASES",
        "AGENTIC_RADIOGEN_NSCLC_MAX_CASES",
    ):
        raw = (os.environ.get(key) or "").strip()
        if not raw:
            continue
        try:
            return max(0, int(raw))
        except ValueError:
            continue
    return None


def _discover_all_except_lidc(
    root: Path,
    *,
    search_roots: list[Path],
    shared_cache: Path,
    max_cases: int | None,
    verbose: bool,
) -> list[CasePair]:
    """Merge NSCLC + NSCLC-Radiomics + Lung-PET-CT-Dx; never include LIDC."""
    cases: list[CasePair] = []
    seen: set[str] = set()
    counts: dict[str, int] = {
        "nsclc": 0,
        "nsclc-r": 0,
        "lung-pet-ct-dx": 0,
    }

    def _cache_for(base: Path) -> Path:
        # Prefer each collection's own conversion cache when present / writable.
        return shared_cache if shared_cache != (root / "_finetune_cache") else (
            base / "_finetune_cache"
        )

    def _extend(label: str, new_cases: list[CasePair]) -> None:
        n = 0
        for case in new_cases:
            if case.case_id in seen:
                continue
            seen.add(case.case_id)
            cases.append(case)
            n += 1
        counts[label] = counts.get(label, 0) + n

    # --- NSCLC-Radiogenomics (R01/AMC + DICOM-SEG) ---
    nsclc_bases = [b for b in search_roots if looks_like_nsclc_root(b)]
    if not nsclc_bases and looks_like_nsclc_root(root):
        nsclc_bases = [root]
    for base in nsclc_bases:
        _extend(
            "nsclc",
            discover_nsclc_cases(
                base,
                cache_dir=_cache_for(base),
                max_cases=max_cases,
                verbose=verbose,
            ),
        )
    if counts["nsclc"] == 0:
        _extend(
            "nsclc",
            _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_NSCLC),
        )
        for base in nsclc_bases:
            _extend(
                "nsclc",
                _from_nifti_cache(_cache_for(base), patient_re=_PATIENT_RE_NSCLC),
            )

    # --- NSCLC-Radiomics (LUNG1-* + tumor/GTV SEG) ---
    nsclc_r_bases = [b for b in search_roots if looks_like_nsclc_radiomics_root(b)]
    if not nsclc_r_bases and looks_like_nsclc_radiomics_root(root):
        nsclc_r_bases = [root]
    for base in nsclc_r_bases:
        _extend(
            "nsclc-r",
            discover_nsclc_radiomics_cases(
                base,
                cache_dir=_cache_for(base),
                max_cases=max_cases,
                verbose=verbose,
            ),
        )
    if counts["nsclc-r"] == 0:
        _extend(
            "nsclc-r",
            _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_NSCLC_R),
        )
        for base in nsclc_r_bases:
            _extend(
                "nsclc-r",
                _from_nifti_cache(_cache_for(base), patient_re=_PATIENT_RE_NSCLC_R),
            )

    # --- Lung-PET-CT-Dx (CT + XML boxes; PET ignored) ---
    lung_bases = [b for b in search_roots if looks_like_lung_pet_ct_dx_root(b)]
    if not lung_bases and looks_like_lung_pet_ct_dx_root(root):
        lung_bases = [root]
    for base in lung_bases:
        try:
            _extend(
                "lung-pet-ct-dx",
                discover_lung_pet_ct_dx_cases(
                    base,
                    cache_dir=_cache_for(base),
                    max_cases=max_cases,
                    verbose=verbose,
                ),
            )
        except FileNotFoundError as exc:
            log(
                f"[finetune:all] Lung-PET-CT-Dx skipped under {base}: {exc}",
                enabled=verbose,
            )
    if counts["lung-pet-ct-dx"] == 0:
        _extend(
            "lung-pet-ct-dx",
            _from_nifti_cache(shared_cache, patient_re=_PATIENT_RE_LUNG_DX),
        )
        for base in lung_bases:
            _extend(
                "lung-pet-ct-dx",
                _from_nifti_cache(_cache_for(base), patient_re=_PATIENT_RE_LUNG_DX),
            )

    cases.sort(key=lambda c: c.case_id)
    if not cases:
        raise FileNotFoundError(
            f"No labeled cases for dataset='all' under {root}. "
            "Expected NSCLC-Radiogenomics and/or NSCLC-Radiomics and/or "
            "Lung-PET-CT-Dx (LIDC-IDRI is excluded). "
            "For Lung-PET-CT-Dx, place TCIA Annotation Box XML files under "
            "Annotation/ next to the DICOM tree."
        )
    log(
        f"[finetune:all] Combined {len(cases)} cases "
        f"(nsclc={counts['nsclc']}, nsclc-r={counts['nsclc-r']}, "
        f"lung-pet-ct-dx={counts['lung-pet-ct-dx']}; LIDC excluded) root={root}",
        enabled=verbose,
    )
    return cases


def _search_roots(dataset: str, root: Path) -> list[Path]:
    roots = [root]
    want_all = dataset == "all"
    # Parent pointing at LIDC-IDRI/ with lidc_idri/ child.
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if not child.is_dir():
            continue
        low = child.name.lower().replace("-", "_")
        # Never treat conversion cache as a second LIDC data root (caused
        # nested ``_finetune_cache/_finetune_cache`` and 100% false skips).
        if low == "_finetune_cache" or child.name.lower() == "_finetune_cache":
            continue
        # ``all`` never pulls LIDC nodule trees.
        if not want_all and (
            low in {"lidc_idri", "lidc-idri", "lidcidri"} or looks_like_lidc_root(child)
        ):
            roots.append(child)
        if dataset in {
            "ntcia",
            "nsclc",
            "nsclc-radiogenomics",
            "nsclc-radiogenomic",
            "all",
        }:
            if (
                (low.startswith("nsclc") and "radiomics" not in low)
                or "radiogenomic" in low
                or looks_like_nsclc_root(child)
            ):
                roots.append(child)
        if dataset in {"nsclc-r", "nsclc-radiomics", "nsclcradiomics", "all"}:
            if (
                "radiomics" in low
                or looks_like_nsclc_radiomics_root(child)
                or low in {"nsclc_radiomics", "nsclc-radiomics"}
            ):
                roots.append(child)
        if dataset in {"lung-pet-ct-dx", "lungpetctdx", "lung-pet-ct", "all"}:
            if looks_like_lung_pet_ct_dx_root(child) or (
                "lung" in low and "pet" in low and "ct" in low
            ):
                roots.append(child)
            if "annot" in low:
                roots.append(child)
        # NBIA collection folder may contain spaces: "NSCLC Radiogenomics".
        if " " in child.name:
            spaced = child.name.lower().replace(" ", "_").replace("-", "_")
            if "nsclc" in spaced and "radiogenomic" in spaced:
                roots.append(child)
            if "nsclc" in spaced and "radiomics" in spaced:
                roots.append(child)
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        try:
            key = str(r.resolve())
        except OSError:
            key = str(r)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _stem_key(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".nii.gz"):
        name = name[:-7]
    elif name.lower().endswith(".nii"):
        name = name[:-4]
    if re.search(r"_0000$", name):
        name = name[:-5]
    return name


def _is_nifti(path: Path) -> bool:
    return bool(_NIFTI_RE.search(path.name))


def _from_nnunet_raw(root: Path) -> list[CasePair]:
    images = root / "imagesTr"
    labels = root / "labelsTr"
    if not images.is_dir() or not labels.is_dir():
        return []
    label_map = {_stem_key(p): p for p in labels.iterdir() if p.is_file() and _is_nifti(p)}
    pairs: list[CasePair] = []
    for img in sorted(images.iterdir()):
        if not img.is_file() or not _is_nifti(img):
            continue
        key = _stem_key(img)
        lab = label_map.get(key)
        if lab is None:
            continue
        pairs.append(CasePair(case_id=key, image=img, label=lab))
    return pairs


def _from_flat_pairs(root: Path) -> list[CasePair]:
    for img_dir_name, lab_dir_name in (
        ("images", "labels"),
        ("image", "label"),
        ("imgs", "masks"),
        ("ct", "seg"),
    ):
        images = root / img_dir_name
        labels = root / lab_dir_name
        if not images.is_dir() or not labels.is_dir():
            continue
        label_map = {
            _stem_key(p): p for p in labels.iterdir() if p.is_file() and _is_nifti(p)
        }
        pairs: list[CasePair] = []
        for img in sorted(images.iterdir()):
            if not img.is_file() or not _is_nifti(img):
                continue
            key = _stem_key(img)
            lab = label_map.get(key)
            if lab is None:
                continue
            pairs.append(CasePair(case_id=key, image=img, label=lab))
        if pairs:
            return pairs
    return []


def _from_case_folders(root: Path) -> list[CasePair]:
    pairs: list[CasePair] = []
    for case_dir in sorted(root.iterdir()):
        if not case_dir.is_dir():
            continue
        if case_dir.name.lower() in {
            "images",
            "labels",
            "imagestr",
            "labelstr",
            "imagests",
            "labelsts",
            "_finetune_cache",
        }:
            continue
        if (
            _PATIENT_RE_LIDC.match(case_dir.name)
            or _PATIENT_RE_NSCLC.match(case_dir.name)
            or _PATIENT_RE_NSCLC_R.match(case_dir.name)
            or _PATIENT_RE_LUNG_DX.match(case_dir.name)
        ):
            # Raw DICOM patients without conversion are not NIfTI case folders.
            continue
        img = _first_existing(case_dir, _IMAGE_NAMES)
        lab = _first_existing(case_dir, _LABEL_NAMES)
        if img is None or lab is None:
            nifti = [p for p in case_dir.iterdir() if p.is_file() and _is_nifti(p)]
            if len(nifti) == 2:
                a, b = nifti
                a_is_lab = bool(re.search(r"(seg|label|mask|gt)", a.name, re.I))
                b_is_lab = bool(re.search(r"(seg|label|mask|gt)", b.name, re.I))
                if a_is_lab and not b_is_lab:
                    img, lab = b, a
                elif b_is_lab and not a_is_lab:
                    img, lab = a, b
                else:
                    continue
            else:
                continue
        pairs.append(CasePair(case_id=case_dir.name, image=img, label=lab))
    return pairs


_PATIENT_RE_SKIP = re.compile(r"^LIDC-IDRI-\d+$", re.IGNORECASE)
_PATIENT_RE_LIDC = _PATIENT_RE_SKIP
_PATIENT_RE_NSCLC = re.compile(r"^(R01|AMC)-[0-9A-Za-z]+$", re.IGNORECASE)
_PATIENT_RE_NSCLC_R = re.compile(r"^LUNG1-\d+$", re.IGNORECASE)
_PATIENT_RE_LUNG_DX = re.compile(r"^Lung_Dx-[ABEG]\d+$", re.IGNORECASE)


def _from_lidc_nifti_cache(cache: Path) -> list[CasePair]:
    """Backward-compatible alias for LIDC cache loading."""
    return _from_nifti_cache(cache, patient_re=_PATIENT_RE_LIDC)


def _from_nifti_cache(cache: Path, *, patient_re: re.Pattern[str]) -> list[CasePair]:
    """Load ``_finetune_cache/<patient>/{image,label}.nii.gz`` matching ``patient_re``."""
    cache = Path(cache)
    if not cache.is_dir():
        return []
    pairs: list[CasePair] = []
    for case_dir in sorted(cache.iterdir()):
        if not case_dir.is_dir() or not patient_re.match(case_dir.name):
            continue
        img = case_dir / "image.nii.gz"
        lab = case_dir / "label.nii.gz"
        if not (img.is_file() and lab.is_file()):
            continue
        try:
            if lab.stat().st_size < 200 or img.stat().st_size < 200:
                continue
        except OSError:
            continue
        pairs.append(CasePair(case_id=case_dir.name, image=img, label=lab))
    return pairs


def _first_existing(folder: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        p = folder / name
        if p.is_file():
            return p
    return None
