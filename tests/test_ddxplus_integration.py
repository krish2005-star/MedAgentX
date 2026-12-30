import csv
import hashlib
import json

import pytest

from evaluation.benchmarks.datasets import ddxplus_metrics, sample_splits
from evaluation.benchmarks.ddxplus import (
    ddxplus_to_patient_intake,
    write_private_subsets,
)


CATALOG = {
    "E_START": {"question_en": "Do you have a cough?", "is_antecedent": False, "data_type": "B"},
    "E_NEG": {"question_en": "Do you have pain?", "is_antecedent": False, "data_type": "C",
               "possible-values": ["V_NO", "V_YES"], "value_meaning": {"V_NO": {"en": "No"}, "V_YES": {"en": "Yes"}}},
    "E_MULTI": {"question_en": "When does it happen?", "is_antecedent": False, "data_type": "M",
                 "possible-values": ["V_NIGHT"], "value_meaning": {"V_NIGHT": {"en": "At night"}}},
    "E_HISTORY": {"question_en": "Do you have a relevant history?", "is_antecedent": True, "data_type": "B"},
}
CONDITIONS = {"Condition A": {"condition_name": "Condition A"}, "Condition B": {"condition_name": "Condition B"}}


def write_ddx_csv(path, records):
    fields = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE", "DIFFERENTIAL_DIAGNOSIS"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(index, *, complaint="E_START"):
    return {
        "AGE": str(30 + index), "SEX": "F" if index % 2 else "M", "PATHOLOGY": "Condition A",
        "EVIDENCES": repr([complaint, "E_NEG_@_V_NO", "E_MULTI_@_V_NIGHT", "E_HISTORY"]),
        "INITIAL_EVIDENCE": complaint,
        "DIFFERENTIAL_DIAGNOSIS": repr([["Condition A", 0.7], ["Condition B", 0.3]]),
    }


def catalog_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def test_stream_sample_and_conversion_keep_gold_out_of_patient_intake(tmp_path):
    train, validation = tmp_path / "train.csv", tmp_path / "validation.csv"
    train_hash = write_ddx_csv(train, [record(i) for i in range(8)])
    validation_hash = write_ddx_csv(validation, [record(i + 20) for i in range(5)])
    sampled = sample_splits(
        {"train": train, "validation": validation}, counts={"train": 4, "validation": 2}, seed=91,
        version="10.6084/m9.figshare.22687585.v2", expected_hashes={"train": train_hash, "validation": validation_hash},
        kind="ddxplus", evidence_catalog=CATALOG, expected_evidence_hash=catalog_hash(CATALOG),
        condition_catalog=CONDITIONS, expected_condition_hash=catalog_hash(CONDITIONS),
        include=lambda row: _intakeable(row),
    )
    assert sampled.manifest()["sampling"]["seed"] == 91
    assert sampled.manifest()["split_counts"] == {"train": 4, "validation": 2}
    row = sampled.rows[0]
    intake = ddxplus_to_patient_intake(row)
    assert intake.synthetic is True
    assert intake.age >= 30 and intake.gender in {"Male", "Female"}
    assert "Do you have a cough?" in intake.chief_complaint
    assert "No" in intake.symptoms and "At night" in intake.symptoms
    assert "relevant history" in intake.additional
    assert "does not independently populate" in intake.additional
    assert "not a complete medical history" in intake.additional
    serialized = intake.model_dump_json().casefold()
    assert "condition a" not in serialized and "condition b" not in serialized
    assert "differential_diagnosis" not in serialized and "0.7" not in serialized


def _intakeable(row):
    try:
        ddxplus_to_patient_intake(row)
        return True
    except ValueError:
        return False


def test_private_subset_files_are_deterministic_separate_and_not_overwritten(tmp_path):
    train = tmp_path / "train.csv"
    valid = tmp_path / "validation.csv"
    train_hash = write_ddx_csv(train, [record(i) for i in range(6)])
    valid_hash = write_ddx_csv(valid, [record(i + 10) for i in range(4)])
    kwargs = dict(paths={"train": train, "validation": valid}, counts={"train": 3, "validation": 2},
                  seed=20261227, version="ddxplus-v2", expected_hashes={"train": train_hash, "validation": valid_hash},
                  kind="ddxplus", evidence_catalog=CATALOG, expected_evidence_hash=catalog_hash(CATALOG),
                  condition_catalog=CONDITIONS, expected_condition_hash=catalog_hash(CONDITIONS), include=_intakeable)
    first = sample_splits(**kwargs)
    second = sample_splits(**kwargs)
    assert first.manifest() == second.manifest()
    split_manifest = first.sampling["splits"]["train"]
    assert len(split_manifest["selected_sources"]) == 3
    assert len({source["source_row"] for source in split_manifest["selected_sources"]}) == 3
    output = tmp_path / "private-subsets"
    manifest = write_private_subsets(first, output, source_doi="10.6084/m9.figshare.22687585.v2", seed=20261227)
    assert output.stat().st_mode & 0o077 == 0
    assert manifest["held_out_test_split_accessed"] is False
    assert len(manifest["splits"]["train"]["selected_sources"]) == 3
    assert {item["case_id"] for item in manifest["splits"]["train"]["selected_sources"]} == set(
        manifest["splits"]["train"]["selected_case_ids"]
    )
    input_rows = [json.loads(line) for line in (output / "train-model-inputs.jsonl").read_text().splitlines()]
    ref_rows = [json.loads(line) for line in (output / "train-evaluator-references.jsonl").read_text().splitlines()]
    assert len(input_rows) == len(ref_rows) == 3
    assert input_rows[0]["case_id"] == ref_rows[0]["case_id"]
    assert "reference" not in input_rows[0] and "Condition A" not in json.dumps(input_rows)
    assert ref_rows[0]["reference"]["pathology"] == "Condition A"
    with pytest.raises(FileExistsError):
        write_private_subsets(first, output, source_doi="10.6084/m9.figshare.22687585.v2", seed=20261227)


def test_ddxplus_differential_metrics_topk_coverage_abstention_missing_and_invalid():
    rows = [
        {"id": "a", "reference": {"pathology": "A", "differential_diagnosis": [["A", 0.7], ["B", 0.3]]}},
        {"id": "b", "reference": {"pathology": "B", "differential_diagnosis": [["B", 1.0]]}},
        {"id": "c", "reference": {"pathology": "C", "differential_diagnosis": [["C", 1.0]]}},
        {"id": "d", "reference": {"pathology": "D", "differential_diagnosis": [["D", 1.0]]}},
    ]
    result = ddxplus_metrics(rows, {"a": ["B", "A", "C"], "b": None, "d": 42},
                             condition_ids={"A", "B", "C", "D"})
    assert result["pathology_accuracy"] == 0
    assert result["top3_pathology_recovery"] == 0.25
    assert result["top5_pathology_recovery"] == 0.25
    assert result["reference_differential_coverage"] == pytest.approx(0.25)
    assert result["abstention_count"] == 1 and result["abstention_rate"] == 0.25
    assert result["missing_prediction_count"] == 1
    assert result["invalid_prediction_count"] == 1


def test_checksum_malformed_and_unknown_reference_are_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    digest = write_ddx_csv(path, [{**record(1), "PATHOLOGY": "unlisted condition"}])
    kwargs = dict(paths={"train": path}, counts={"train": 1}, seed=3, version="fixture",
                  expected_hashes={"train": "bad"}, kind="ddxplus", evidence_catalog=CATALOG,
                  expected_evidence_hash=catalog_hash(CATALOG), condition_catalog=CONDITIONS,
                  expected_condition_hash=catalog_hash(CONDITIONS))
    with pytest.raises(ValueError, match="integrity"):
        sample_splits(**kwargs)
    kwargs["expected_hashes"] = {"train": digest}
    with pytest.raises(ValueError, match="valid records"):
        sample_splits(**kwargs)
