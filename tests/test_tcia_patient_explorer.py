from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentic_radiogen.data.gdc_client import GdcClient
from agentic_radiogen.data.tcia_client import TciaSeries
from scripts.explore_tcia_patient import (
    _export_instance_pngs,
    _render_preview,
    _selected_modalities,
    explore_patient,
)


class _FakeTciaClient:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.downloaded: list[str] = []

    def list_series_for_patient(
        self, patient_id: str, modality: str | None = None
    ) -> list[TciaSeries]:
        assert patient_id == "TCGA-17-Z021"
        series = [
            TciaSeries(
                patient_id,
                "uid-ct",
                "CT",
                "TCGA-LUAD",
                image_count=2,
                series_description="Chest CT",
                body_part_examined="CHEST",
                source_metadata={
                    "PatientID": patient_id,
                    "SeriesInstanceUID": "uid-ct",
                    "StudyInstanceUID": "study-1",
                    "Modality": "CT",
                    "Collection": "TCGA-LUAD",
                    "BodyPartExamined": "CHEST",
                    "ImageCount": 2,
                    "FileSize": 1000,
                    "LicenseName": "CC BY 3.0",
                    "Manufacturer": "SIEMENS",
                    "SoftwareVersions": "VB40E",
                    "TimeStamp": "2012-01-01",
                    "DateReleased": "2012-01-01",
                    "CollectionURI": "https://doi.org/example",
                },
            ),
            TciaSeries(
                patient_id,
                "uid-mr",
                "MR",
                "TCGA-LUAD",
                image_count=1,
                series_description="MR series",
                source_metadata={
                    "PatientID": patient_id,
                    "SeriesInstanceUID": "uid-mr",
                    "StudyInstanceUID": "study-1",
                    "Modality": "MR",
                    "Collection": "TCGA-LUAD",
                    "ImageCount": 1,
                    "FileSize": 500,
                },
            ),
            TciaSeries(
                patient_id,
                "uid-pt",
                "PT",
                "TCGA-LUAD",
                image_count=3,
                series_description="PET/CT",
                source_metadata={
                    "PatientID": patient_id,
                    "SeriesInstanceUID": "uid-pt",
                    "StudyInstanceUID": "study-1",
                    "Modality": "PT",
                },
            ),
        ]
        if modality is None:
            return series
        return [item for item in series if item.modality == modality]

    def list_patient_studies(self, patient_id: str) -> list[dict[str, Any]]:
        return [
            {
                "PatientID": patient_id,
                "PatientSex": "F",
                "PatientAge": "061Y",
                "PatientName": patient_id,
                "StudyInstanceUID": "study-1",
                "StudyDate": "1982-12-19",
                "Collection": "TCGA-LUAD",
                "SeriesCount": 2,
            }
        ]

    def series_metadata(self, series_uid: str) -> dict[str, Any]:
        return {
            "Series UID": series_uid,
            "SOP Class UID": "1.2.840.10008.5.1.4.1.1.2",
            "Annotations Flag": "false",
            "Annotation Size": "0",
        }

    def series_size(self, series_uid: str) -> dict[str, Any]:
        return {"TotalSizeInBytes": 1000 if series_uid == "uid-ct" else 500, "ObjectCount": 2}

    def download_series(
        self, series_uid: str, dest: Path | None = None
    ) -> Path:
        self.downloaded.append(series_uid)
        destination = Path(dest) if dest is not None else self.cache_dir / series_uid
        destination.mkdir(parents=True, exist_ok=True)
        return destination


class _FakeGdcClient:
    def __init__(self) -> None:
        self.downloaded: list[str] = []

    def get_case_details(self, submitter_id: str) -> dict[str, Any]:
        return {"submitter_id": submitter_id, "project": {"project_id": "TCGA-LUAD"}}

    def list_clinical_files(self, submitter_id: str) -> list[dict[str, Any]]:
        return [{"file_id": "file-1", "file_name": "clinical.xml"}]

    def download_file(self, file_id: str) -> bytes:
        self.downloaded.append(file_id)
        return b"<clinical/>"


def test_explore_patient_downloads_selected_series_and_clinical_files(
    tmp_path: Path,
) -> None:
    tcia = _FakeTciaClient(tmp_path / "cache")
    gdc = _FakeGdcClient()
    out_dir = tmp_path / "output"

    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=out_dir,
        modalities={"CT"},
        previews=False,
        disease="lung cancer",
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=gdc,  # type: ignore[arg-type]
    )

    assert tcia.downloaded == ["uid-ct"]
    assert gdc.downloaded == ["file-1"]
    assert len(result["series"]) == 1
    assert result["series"][0]["status"] == "downloaded"
    assert (out_dir / "CT" / "uid-ct").is_dir()
    assert (tcia.cache_dir / "uid-ct").exists() is False
    assert (out_dir / "gdc_clinical_files" / "file-1_clinical.xml").read_bytes() == (
        b"<clinical/>"
    )
    assert (out_dir / "metadata" / "tcia_series.csv").is_file()
    assert (out_dir / "metadata" / "tcia_patient.csv").is_file()
    assert (out_dir / "metadata" / "tcia_studies.json").is_file()
    assert (out_dir / "series.log").is_file()
    series_log = (out_dir / "series.log").read_text(encoding="utf-8")
    assert "patient_id: TCGA-17-Z021" in series_log
    assert "downloaded_series_count: 1" in series_log
    assert "disease_question: lung cancer" in series_log
    assert "metadata_indicates_disease_match: True" in series_log
    assert "SeriesDescription=" in series_log or "BodyPartExamined=" in series_log
    patient_csv = (out_dir / "metadata" / "tcia_patient.csv").read_text(encoding="utf-8")
    assert "getPatientStudy.PatientSex" in patient_csv
    assert "series_records_json" in patient_csv
    assert "F" in patient_csv
    series_csv = (out_dir / "metadata" / "tcia_series.csv").read_text(encoding="utf-8")
    assert "getSeries.FileSize" in series_csv or "file_size" in series_csv
    assert "getSeriesMetaData.SOP_Class_UID" in series_csv
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["series"][0]["modality"] == "CT"
    assert manifest["tcia_patient"]["n_series"] == 1


def test_explore_patient_prefers_site_metadata_and_skips_whole_body(
    tmp_path: Path,
) -> None:
    class _SiteMetadataTcia(_FakeTciaClient):
        def list_series_for_patient(
            self, patient_id: str, modality: str | None = None
        ) -> list[TciaSeries]:
            series = [
                TciaSeries(
                    patient_id,
                    "uid-whole-body",
                    "CT",
                    "TCGA-LUAD",
                    image_count=40,
                    series_description="Whole Body CT",
                    body_part_examined="WHOLEBODY",
                    source_metadata={
                        "SeriesInstanceUID": "uid-whole-body",
                        "StudyInstanceUID": "study-whole-body",
                        "Modality": "CT",
                        "Collection": "TCGA-LUAD",
                        "SeriesNumber": 1,
                    },
                ),
                TciaSeries(
                    patient_id,
                    "uid-chest",
                    "CT",
                    "TCGA-LUAD",
                    image_count=20,
                    series_description="Axial CT",
                    body_part_examined="CHEST",
                    source_metadata={
                        "SeriesInstanceUID": "uid-chest",
                        "StudyInstanceUID": "study-chest",
                        "Modality": "CT",
                        "Collection": "TCGA-LUAD",
                        "SeriesNumber": 2,
                    },
                ),
            ]
            if modality is None:
                return series
            return [item for item in series if item.modality == modality]

    tcia = _SiteMetadataTcia(tmp_path / "cache")
    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=tmp_path / "output",
        modalities={"CT"},
        previews=False,
        disease="lung cancer",
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )

    assert tcia.downloaded == ["uid-chest"]
    assert result["series_selection"]["selection_method"] == "metadata_keywords"
    assert result["series_selection"]["selected_series_uids"] == ["uid-chest"]
    whole_body = next(
        row for row in result["series"] if row["series_uid"] == "uid-whole-body"
    )
    assert whole_body["selected"] is False
    assert whole_body["disease_evidence"]["whole_body_indication"] is True
    assert whole_body["disease_evidence"]["metadata_indicates_match"] is False


def test_all_series_downloads_every_modality_filtered_series(
    tmp_path: Path,
) -> None:
    class _SiteMetadataTcia(_FakeTciaClient):
        def list_series_for_patient(
            self, patient_id: str, modality: str | None = None
        ) -> list[TciaSeries]:
            series = [
                TciaSeries(
                    patient_id,
                    "uid-whole-body",
                    "CT",
                    "TCGA-LUAD",
                    image_count=40,
                    series_description="Whole Body CT",
                    body_part_examined="WHOLEBODY",
                    source_metadata={
                        "SeriesInstanceUID": "uid-whole-body",
                        "StudyInstanceUID": "study-whole-body",
                        "Modality": "CT",
                        "Collection": "TCGA-LUAD",
                        "SeriesNumber": 1,
                    },
                ),
                TciaSeries(
                    patient_id,
                    "uid-chest",
                    "CT",
                    "TCGA-LUAD",
                    image_count=20,
                    series_description="Axial CT",
                    body_part_examined="CHEST",
                    source_metadata={
                        "SeriesInstanceUID": "uid-chest",
                        "StudyInstanceUID": "study-chest",
                        "Modality": "CT",
                        "Collection": "TCGA-LUAD",
                        "SeriesNumber": 2,
                    },
                ),
                TciaSeries(
                    patient_id,
                    "uid-pt",
                    "PT",
                    "TCGA-LUAD",
                    image_count=3,
                    series_description="PET",
                    source_metadata={
                        "SeriesInstanceUID": "uid-pt",
                        "StudyInstanceUID": "study-pt",
                        "Modality": "PT",
                        "Collection": "TCGA-LUAD",
                        "SeriesNumber": 3,
                    },
                ),
            ]
            if modality is None:
                return series
            return [item for item in series if item.modality == modality]

    tcia = _SiteMetadataTcia(tmp_path / "cache")
    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=tmp_path / "output",
        modalities={"CT", "PT"},
        previews=False,
        disease="lung cancer",
        all_series=True,
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )

    out_dir = tmp_path / "output"
    assert set(tcia.downloaded) == {"uid-whole-body", "uid-chest", "uid-pt"}
    assert result["all_series"] is True
    assert result["series_selection"]["selection_method"] == "all_series"
    assert set(result["series_selection"]["selected_series_uids"]) == {
        "uid-whole-body",
        "uid-chest",
        "uid-pt",
    }
    assert all(row["selected"] for row in result["series"])
    assert all(
        "all_series mode" in str(row.get("selection_reason", ""))
        for row in result["series"]
    )
    assert (out_dir / "CT" / "uid-whole-body").is_dir()
    assert (out_dir / "CT" / "uid-chest").is_dir()
    assert (out_dir / "PT" / "uid-pt").is_dir()
    assert (tcia.cache_dir / "uid-chest").exists() is False


def test_metadata_only_does_not_download_images_or_clinical_files(
    tmp_path: Path,
) -> None:
    tcia = _FakeTciaClient(tmp_path / "cache")
    gdc = _FakeGdcClient()
    out_dir = tmp_path / "output"

    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=out_dir,
        modalities={"CT"},
        download=False,
        previews=False,
        disease="lung cancer",
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=gdc,  # type: ignore[arg-type]
    )

    assert tcia.downloaded == []
    assert gdc.downloaded == []
    assert result["series"][0]["status"] == "metadata_only"
    assert result["clinical_file_downloads"] == []
    series_log = (out_dir / "series.log").read_text(encoding="utf-8")
    assert "downloaded_series_count: 0" in series_log
    assert "metadata-only mode" in series_log


def test_pet_modality_is_included_by_default_and_pet_alias_maps_to_pt() -> None:
    assert _selected_modalities(None, all_modalities=False) == {"CT", "PT"}
    assert _selected_modalities(["CT", "PET"], all_modalities=False) == {"CT", "PT"}
    assert _selected_modalities(None, all_modalities=True) is None


def test_explore_patient_can_download_pet_and_ct_series(tmp_path: Path) -> None:
    tcia = _FakeTciaClient(tmp_path / "cache")
    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=tmp_path / "output",
        modalities={"CT", "PT"},
        previews=False,
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )

    assert tcia.downloaded == ["uid-ct", "uid-pt"]
    assert {row["modality"] for row in result["series"]} == {"CT", "PT"}
    assert (tmp_path / "output" / "CT" / "uid-ct").is_dir()
    assert (tmp_path / "output" / "PT" / "uid-pt").is_dir()
    assert (tcia.cache_dir / "uid-ct").exists() is False
    assert (tcia.cache_dir / "uid-pt").exists() is False


def test_series_log_ranks_and_reuses_organ_proportions_when_metadata_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BlankMetaTcia(_FakeTciaClient):
        def list_series_for_patient(
            self, patient_id: str, modality: str | None = None
        ) -> list[TciaSeries]:
            series = [
                TciaSeries(
                    patient_id,
                    "uid-ct",
                    "CT",
                    "OTHER",
                    image_count=2,
                    series_description="",
                    body_part_examined="",
                    source_metadata={
                        "PatientID": patient_id,
                        "SeriesInstanceUID": "uid-ct",
                        "StudyInstanceUID": "study-1",
                        "Modality": "CT",
                        "Collection": "OTHER",
                        "ImageCount": 2,
                        "SeriesNumber": 7,
                    },
                ),
                TciaSeries(
                    patient_id,
                    "uid-ct-largest-lung",
                    "CT",
                    "OTHER",
                    image_count=3,
                    source_metadata={
                        "PatientID": patient_id,
                        "SeriesInstanceUID": "uid-ct-largest-lung",
                        "StudyInstanceUID": "study-2",
                        "Modality": "CT",
                        "Collection": "OTHER",
                        "ImageCount": 3,
                        "SeriesNumber": 8,
                    },
                ),
            ]
            if modality is None:
                return series
            return [item for item in series if item.modality == modality]

    tcia = _BlankMetaTcia(tmp_path / "cache")
    verify_calls: list[str] = []

    def fake_verify(series_dir, *, disease, collection):
        uid = Path(series_dir).name
        verify_calls.append(uid)
        voxels = 8000 if uid == "uid-ct-largest-lung" else 2000
        return {
            "ran": True,
            "ok": True,
            "organ_keywords": ["lung"],
            "n_organ_voxels": voxels,
            "volume_voxels": 10000,
            "reason": f"organ ['lung'] voxels={voxels}",
        }

    monkeypatch.setattr(
        "scripts.explore_tcia_patient._verify_series_organ",
        fake_verify,
    )
    monkeypatch.setattr(
        "scripts.explore_tcia_patient._dicom_instances",
        lambda series_dir: [Path(series_dir) / "1.dcm", Path(series_dir) / "2.dcm"],
    )
    monkeypatch.setattr(
        "scripts.explore_tcia_patient._all_metadata_row",
        lambda series, **kwargs: {
            "tcia.series_uid": series.series_uid,
            "exploration.status": kwargs.get("status", ""),
        },
    )

    out_dir = tmp_path / "output"
    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=out_dir,
        modalities={"CT"},
        previews=False,
        disease="lung cancer",
        verify_organ=True,
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )
    assert tcia.downloaded == ["uid-ct", "uid-ct-largest-lung"]
    assert verify_calls == ["uid-ct", "uid-ct-largest-lung"]
    assert result["series_selection"]["selection_method"] == "organ_proportion"
    assert result["series_selection"]["selected_series_uids"] == [
        "uid-ct-largest-lung"
    ]
    assert (out_dir / "CT" / "uid-ct").exists() is False
    assert (out_dir / "CT" / "uid-ct-largest-lung").is_dir()
    assert (tcia.cache_dir / "uid-ct").exists() is False
    assert (tcia.cache_dir / "uid-ct-largest-lung").exists() is False
    series_log = (out_dir / "series.log").read_text(encoding="utf-8")
    assert "metadata_indicates_disease_match: False" in series_log
    assert "organ_gate PASS" in series_log
    assert "organ_proportion: 0.80000000" in series_log
    assert "downloaded_series_numbers: 8" in series_log
    selection_log = json.loads(
        Path(result["series_selection"]["series_selection_log"]).read_text(
            encoding="utf-8"
        )
    )
    assert selection_log["selected_series_uid"] == "uid-ct-largest-lung"
    assert [
        row["organ_proportion"] for row in selection_log["series"]
    ] == [0.2, 0.8]

    reused = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=out_dir,
        modalities={"CT"},
        previews=False,
        disease="lung cancer",
        verify_organ=True,
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )
    assert reused["series_selection"]["selection_method"] == "organ_proportion_cached"
    assert verify_calls == ["uid-ct", "uid-ct-largest-lung"]
    assert tcia.downloaded == ["uid-ct", "uid-ct-largest-lung"]


def test_gdc_patient_case_and_clinical_file_methods() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def poster(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append((url, payload))
        if url.endswith("/cases"):
            return {
                "data": {
                    "hits": [
                        {
                            "case_id": "case-uuid",
                            "submitter_id": "TCGA-17-Z021",
                            "diagnoses": [{"primary_diagnosis": "Adenocarcinoma"}],
                        }
                    ]
                }
            }
        return {
            "data": {
                "hits": [{"file_id": "file-uuid", "file_name": "case.xml"}],
                "pagination": {"total": 1},
            }
        }

    downloaded: list[str] = []

    def downloader(url: str, *, timeout: int) -> bytes:
        downloaded.append(url)
        assert timeout == 600
        return b"clinical-file"

    client = GdcClient(poster=poster, downloader=downloader)
    case = client.get_case_details("TCGA-17-Z021")
    files = client.list_clinical_files("TCGA-17-Z021")
    content = client.download_file("file-uuid")

    assert case is not None and case["case_id"] == "case-uuid"
    assert files == [{"file_id": "file-uuid", "file_name": "case.xml"}]
    assert len(calls) == 2
    assert calls[0][1]["fields"] and calls[1][1]["filters"]["op"] == "and"
    assert content == b"clinical-file"
    assert downloaded[0].endswith("/data/file-uuid")


def _write_tiny_dicom_series(series_dir: Path, instance_count: int) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    series_dir.mkdir(parents=True, exist_ok=True)
    for number in range(1, instance_count + 1):
        sop_uid = generate_uid()
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = FileDataset(
            str(series_dir / f"{number}.dcm"),
            {},
            file_meta=file_meta,
            preamble=b"\0" * 128,
        )
        dataset.SOPClassUID = CTImageStorage
        dataset.SOPInstanceUID = sop_uid
        dataset.Rows = 8
        dataset.Columns = 8
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        dataset.InstanceNumber = number
        dataset.PixelSpacing = [1, 1]
        dataset.ImagePositionPatient = [0, 0, number]
        dataset.PixelData = (
            np.arange(64, dtype=np.uint16).reshape(8, 8) + number
        ).tobytes()
        dataset.save_as(str(series_dir / f"{number}.dcm"))


@pytest.mark.parametrize("instance_count", [1, 2])
def test_render_preview_handles_single_image_and_mpr(
    tmp_path: Path, instance_count: int
) -> None:
    pydicom = pytest.importorskip("pydicom")
    pytest.importorskip("matplotlib")

    series_dir = tmp_path / "dicom"
    _write_tiny_dicom_series(series_dir, instance_count)

    series = TciaSeries("TCGA-17-Z021", "uid", "CT", "TCGA-LUAD")
    output = series_dir / "preview.png"
    thumbnail = _render_preview(series_dir, output, series, instance_count)
    png_paths = _export_instance_pngs(series_dir)

    assert output.is_file()
    assert thumbnail.shape == (8, 8)
    assert [path.name for path in png_paths] == [
        f"{number}.png" for number in range(1, instance_count + 1)
    ]
    assert all(path.is_file() for path in png_paths)
    assert pydicom.dcmread(str(series_dir / "1.dcm")).Rows == 8


def test_explore_patient_writes_pngs_beside_dicoms(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    pytest.importorskip("matplotlib")

    class _PreviewTcia(_FakeTciaClient):
        def download_series(
            self, series_uid: str, dest: Path | None = None
        ) -> Path:
            destination = super().download_series(series_uid, dest=dest)
            _write_tiny_dicom_series(destination, 2)
            return destination

    tcia = _PreviewTcia(tmp_path / "cache")
    out_dir = tmp_path / "output"
    result = explore_patient(
        patient_id="TCGA-17-Z021",
        out_dir=out_dir,
        modalities={"CT"},
        previews=True,
        disease="lung cancer",
        tcia_client=tcia,  # type: ignore[arg-type]
        gdc_client=_FakeGdcClient(),  # type: ignore[arg-type]
    )

    series_dir = out_dir / "CT" / "uid-ct"
    assert (series_dir / "1.dcm").is_file()
    assert (series_dir / "2.dcm").is_file()
    assert (series_dir / "1.png").is_file()
    assert (series_dir / "2.png").is_file()
    assert (series_dir / "preview.png").is_file()
    assert Path(result["series"][0]["preview_path"]) == (series_dir / "preview.png").resolve()
    assert len(result["series"][0]["png_paths"]) == 2
