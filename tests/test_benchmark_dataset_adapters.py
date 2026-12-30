import hashlib
import csv
import json

import pytest

from evaluation.benchmarks.datasets import (
    ddxplus_metrics,
    label_accuracy,
    load_splits,
    map_medmcqa_specialty,
    medmcqa_specialty_metrics,
    mcq_metrics,
    mcq_accuracy,
    model_facing_input,
    pubmedqa_critic_verdict_metrics,
    pubmedqa_decision_metrics,
    pubmedqa_retrieval_metrics,
    sample_splits,
)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_medmcqa_csv(path, rows):
    fields = ["id", "question", "opa", "opb", "opc", "opd", "cop", "exp", "subject_name", "topic_name", "choice_type"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ddxplus_csv_decodes_model_evidence_and_hides_reference(tmp_path):
    path = tmp_path / "ddx.csv"
    path.write_text(
        'AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS\n'
        '42,F,Condition X,"[\'E_1\', \'E_2_@_V_3\']",E_1,"[[\'Condition X\', 0.75], [\'Condition Y\', 0.25]]"\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = load_splits({"development": path}, version="ddx-fixture-v1",
                          expected_hashes={"development": digest}, kind="ddxplus")
    row = dataset.rows[0]
    assert model_facing_input(row) == {
        "age": 42, "sex": "F", "initial_evidence": "E_1", "evidences": [
            {"code": "E_1", "value_code": None},
            {"code": "E_2", "value_code": "V_3"},
        ]
    }
    assert row["reference"]["pathology"] == "Condition X"
    assert row["reference"]["differential_diagnosis"][1] == ["Condition Y", 0.25]
    assert "pathology" not in model_facing_input(row)
    assert ddxplus_metrics([row], {row["id"]: "Condition X"})["pathology_accuracy"] == 1


def test_ddxplus_uses_pinned_catalog_for_english_evidence_and_values(tmp_path):
    path = tmp_path / "ddx.csv"
    path.write_text(
        'AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS\n'
        '42,F,Condition X,"[\'E_1\', \'E_2_@_V_3\']",E_1,"[[\'Condition X\', 1.0]]"\n',
        encoding="utf-8",
    )
    catalog = {
        "E_1": {"question_en": "Do you have pain?", "data_type": "B"},
        "E_2": {"question_en": "Where?", "data_type": "C", "value_meaning": {"V_3": {"en": "Left side"}}},
    }
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    catalog_hash = hashlib.sha256(json.dumps(catalog, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    dataset = load_splits({"development": path}, version="fixture", expected_hashes={"development": digest},
                          kind="ddxplus", evidence_catalog=catalog, expected_evidence_hash=catalog_hash)
    assert model_facing_input(dataset.rows[0])["evidences"] == [
        {"code": "E_1", "value_code": None, "question": "Do you have pain?", "is_antecedent": None,
         "data_type": "B", "answer": "Yes"},
        {"code": "E_2", "value_code": "V_3", "question": "Where?", "is_antecedent": None,
         "data_type": "C", "answer": "Left side"},
    ]
    assert "Condition X" not in json.dumps(model_facing_input(dataset.rows[0]))


def test_ddxplus_catalog_must_be_pinned_and_cover_all_codes(tmp_path):
    from evaluation.benchmarks.datasets import decode_ddxplus_evidence

    with pytest.raises(ValueError, match="missing from the pinned"):
        decode_ddxplus_evidence(["E_UNKNOWN"], {})
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"E_1": {"question_en": "Question", "data_type": "B"}}), encoding="utf-8")
    source = tmp_path / "ddx.csv"
    source.write_text(
        'AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS\n'
        '42,F,Condition X,"[\'E_1\']",E_1,"[[\'Condition X\', 1.0]]"\n', encoding="utf-8"
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="catalog integrity"):
        load_splits({"dev": source}, version="fixture", expected_hashes={"dev": digest}, kind="ddxplus",
                    evidence_catalog=path, expected_evidence_hash="incorrect")


@pytest.mark.parametrize("record", [
    {"AGE": 42, "SEX": "F", "PATHOLOGY": "x", "EVIDENCES": ["E_1"],
     "INITIAL_EVIDENCE": "E_2", "DIFFERENTIAL_DIAGNOSIS": [["x", 1.0]]},
    {"AGE": 42, "SEX": "F", "PATHOLOGY": "x", "EVIDENCES": [],
     "INITIAL_EVIDENCE": "E_1", "DIFFERENTIAL_DIAGNOSIS": [["x", 1.0]]},
])
def test_ddxplus_rejects_invalid_evidence_fields(tmp_path, record):
    path = tmp_path / "ddx.jsonl"
    write_jsonl(path, [record])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        load_splits({"dev": path}, version="fixture", expected_hashes={"dev": digest}, kind="ddxplus")


def test_medmcqa_one_based_answer_mapping_subject_metadata_and_accuracy(tmp_path):
    path = tmp_path / "medmcqa.csv"
    digest = write_medmcqa_csv(path, [{"id": "m1", "question": "Which?", "opa": "A", "opb": "B", "opc": "C", "opd": "D",
                                       "cop": 3, "exp": "private rationale", "subject_name": "Cardiology",
                                       "topic_name": "Rhythm", "choice_type": "single"}])
    dataset = load_splits({"development": path}, version="medmcqa-fixture-v1",
                          expected_hashes={"development": digest}, kind="medmcqa")
    row = dataset.rows[0]
    assert row["answer_idx"] == "C"
    assert row["reference"]["metadata"] == {
        "subject": "Cardiology", "topic": "Rhythm", "choice_type": "single",
        "source_choice_type": "single", "source_answer_encoding": "one-based-source",
        "normalized_answer_encoding": "A-D-option-label",
    }
    assert "explanation" not in model_facing_input(row)
    assert mcq_accuracy([row], {"m1": "C"})["accuracy"] == 1


@pytest.mark.parametrize("choice_type", ["single", "single-choice", "multi", "multi-choice"])
def test_medmcqa_choice_type_is_preserved_but_published_scalar_key_is_scored(tmp_path, choice_type):
    path = tmp_path / "medmcqa.csv"
    digest = write_medmcqa_csv(path, [{
        "id": "mcq-1", "question": "Which option?", "opa": "one", "opb": "two",
        "opc": "three", "opd": "four", "cop": "2", "exp": "private explanation",
        "subject_name": "Medicine", "topic_name": "Topic", "choice_type": choice_type,
    }])
    row = load_splits({"validation": path}, version="fixture-v1",
                      expected_hashes={"validation": digest}, kind="medmcqa").rows[0]
    assert row["reference"]["answer_idx"] == "B"
    assert row["reference"]["metadata"]["choice_type"] == choice_type.split("-")[0]
    assert row["reference"]["metadata"]["source_answer_encoding"] == "one-based-source"
    assert row["reference"]["metadata"]["normalized_answer_encoding"] == "A-D-option-label"
    assert model_facing_input(row) == {
        "question": "Which option?",
        "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
    }
    assert "private explanation" not in json.dumps(model_facing_input(row))
    assert "answer_idx" not in model_facing_input(row)


@pytest.mark.parametrize("record", [
    {"question": "No id", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
     "subject_name": "Medicine", "topic_name": "Topic", "choice_type": "single"},
    {"id": "x", "question": "", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
     "subject_name": "Medicine", "topic_name": "Topic", "choice_type": "single"},
    {"id": "x", "question": "Q?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
     "subject_name": "", "topic_name": "Topic", "choice_type": "single"},
    {"id": "x", "question": "Q?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
     "subject_name": "Medicine", "topic_name": "Topic", "choice_type": "other"},
    {"id": "x", "question": "Q?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": [1, 2],
     "subject_name": "Medicine", "topic_name": "Topic", "choice_type": "multi"},
])
def test_medmcqa_rejects_missing_or_ambiguous_source_fields(tmp_path, record):
    path = tmp_path / "invalid.csv"
    digest = write_medmcqa_csv(path, [record])
    with pytest.raises(ValueError):
        load_splits({"train": path}, version="fixture", expected_hashes={"train": digest}, kind="medmcqa")


def test_medmcqa_exact_specialty_mapping_keeps_ambiguous_and_unmapped(tmp_path):
    path = tmp_path / "mapping.csv"
    rows = [
        {"id": "m1", "question": "Q1?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
         "exp": "answer explanation", "subject_name": "Medicine", "topic_name": "Cardiac topic", "choice_type": "single"},
        {"id": "m2", "question": "Q2?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 2,
         "exp": "another explanation", "subject_name": "Pathology", "topic_name": "Nervous topic", "choice_type": "multi"},
        {"id": "m3", "question": "Q3?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 3,
         "exp": "third explanation", "subject_name": "Cardiology", "topic_name": "Topic", "choice_type": "single"},
    ]
    digest = write_medmcqa_csv(path, rows)
    dataset = load_splits({"development": path}, version="fixture-v1",
                          expected_hashes={"development": digest}, kind="medmcqa")
    assert map_medmcqa_specialty(dataset.rows[0])["specialty"] == "GeneralMedicine"
    assert map_medmcqa_specialty(dataset.rows[1])["status"] == "unmapped"
    report = medmcqa_specialty_metrics(dataset.rows, {"m1": "A", "m2": None, "m3": "Z"})
    assert report["mapping_version"] == "medmcqa-specialty-map-v1"
    assert report["mapped"] == 2 and report["unmapped"] == 1 and report["mapping_coverage"] == 2 / 3
    assert report["categories"]["GeneralMedicine"]["accuracy"] == 1
    assert report["categories"]["Cardiology"]["invalid"] == 1
    assert report["categories"]["unmapped"]["abstentions"] == 1
    assert report["categories"]["Pulmonology"]["total"] == 0
    assert "answer explanation" not in json.dumps([model_facing_input(row) for row in dataset.rows])


def test_medmcqa_rejects_duplicate_identifiers_and_inputs_across_splits(tmp_path):
    left, right = tmp_path / "train.csv", tmp_path / "validation.csv"
    record = {"id": "same", "question": "Q?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
              "exp": "rationale", "subject_name": "Medicine", "topic_name": "Topic", "choice_type": "single"}
    left_hash = write_medmcqa_csv(left, [record])
    right_hash = write_medmcqa_csv(right, [{**record, "id": "other"}])
    with pytest.raises(ValueError, match="Duplicate"):
        load_splits({"train": left, "validation": right}, version="fixture",
                    expected_hashes={"train": left_hash, "validation": right_hash}, kind="medmcqa")


def test_medmcqa_deterministic_sampling_manifest_preserves_split_source_ids(tmp_path):
    path = tmp_path / "train.csv"
    records = [{"id": f"q-{i}", "question": f"Question {i}?", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
                "cop": 1, "exp": "private rationale", "subject_name": "Medicine", "topic_name": "Topic",
                "choice_type": "single"} for i in range(4)]
    digest = write_medmcqa_csv(path, records)
    kwargs = {"counts": {"train": 2}, "seed": 8, "version": "medmcqa-fixture-v1",
              "expected_hashes": {"train": digest}, "kind": "medmcqa"}
    first = sample_splits({"train": path}, **kwargs)
    second = sample_splits({"train": path}, **kwargs)
    assert [row["id"] for row in first.rows] == [row["id"] for row in second.rows]
    assert first.manifest() == second.manifest()
    assert first.manifest()["sampling"]["splits"]["train"]["selected"] == 2


def test_medmcqa_parquet_reader_fails_clearly_without_optional_dependency(tmp_path):
    path = tmp_path / "train.parquet"
    path.write_bytes(b"controlled-not-parquet-payload")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="optional pyarrow"):
        load_splits({"train": path}, version="fixture", expected_hashes={"train": digest}, kind="medmcqa")


def test_medmcqa_parquet_reader_streams_batches_when_optional_dependency_exists(tmp_path, monkeypatch):
    import sys
    import types

    path = tmp_path / "train.parquet"
    path.write_bytes(b"controlled-parquet-fixture")
    source_record = {
        "id": "pq-1", "question": "Parquet question?", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
        "cop": 0, "exp": "private explanation", "subject_name": "Medicine", "topic_name": "Topic",
        "choice_type": "single",
    }

    class Batch:
        def to_pylist(self):
            return [source_record]

    class Reader:
        def __init__(self, _path):
            self.path = _path

        def iter_batches(self, *, batch_size):
            assert batch_size == 1024
            yield Batch()

    package = types.ModuleType("pyarrow")
    package.__path__ = []
    parquet = types.ModuleType("pyarrow.parquet")
    parquet.ParquetFile = Reader
    package.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", package)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = load_splits({"train": path}, version="fixture", expected_hashes={"train": digest}, kind="medmcqa")
    assert dataset.rows[0]["id"] == "pq-1"
    assert dataset.rows[0]["reference"]["answer_idx"] == "A"
    assert dataset.rows[0]["reference"]["metadata"]["source_answer_encoding"] == "zero-based-class-label"
    assert "private explanation" not in json.dumps(model_facing_input(dataset.rows[0]))


def test_medmcqa_original_json_one_based_key_normalizes_separately_from_parquet(tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps([{
        "id": "json-1", "question": "JSON source?", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
        "cop": 1, "exp": "answer text", "subject_name": "Medicine", "topic_name": "Topic",
        "choice_type": "single",
    }]), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    row = load_splits({"train": path}, version="fixture", expected_hashes={"train": digest},
                      kind="medmcqa").rows[0]
    assert row["reference"]["answer_idx"] == "A"
    assert row["reference"]["metadata"]["source_answer_encoding"] == "one-based-source"


def test_medmcqa_missing_subject_is_reported_ambiguous_not_guessed():
    row = {
        "kind": "medmcqa",
        "reference": {"metadata": {"subject": None, "topic": "Cardiology"}},
    }
    assert map_medmcqa_specialty(row) == {
        "mapping_version": "medmcqa-specialty-map-v1", "status": "ambiguous",
        "specialty": None, "source_subject": None,
    }


@pytest.mark.parametrize("subject,expected", [
    ("Cardiology", "Cardiology"),
    ("Pulmonology", "Pulmonology"),
    ("Neurology", "Neurology"),
    ("Gastroenterology", "Gastroenterology"),
    ("Medicine", "GeneralMedicine"),
])
def test_medmcqa_exact_specialty_mapping_to_registered_roles(subject, expected):
    row = {"kind": "medmcqa", "reference": {"metadata": {"subject": subject}}}
    assert map_medmcqa_specialty(row)["specialty"] == expected


@pytest.mark.parametrize("cop", [0, 5, "-1", True, None, "invalid"])
def test_medmcqa_rejects_incorrect_answer_key_mapping(tmp_path, cop):
    path = tmp_path / "medmcqa.csv"
    digest = write_medmcqa_csv(path, [{"id": "m1", "question": "Which?", "opa": "A", "opb": "B", "opc": "C", "opd": "D", "cop": cop}])
    with pytest.raises(ValueError, match="cop"):
        load_splits({"dev": path}, version="fixture", expected_hashes={"dev": digest}, kind="medmcqa")


def test_pubmedqa_context_input_label_separation_and_metric(tmp_path):
    path = tmp_path / "pqal.json"
    path.write_text(json.dumps({"123": {
        "question": "Does the intervention help?", "context": {"contexts": ["Study results", "Limitations"]},
        "final_decision": "maybe", "long_answer": "evaluator-only conclusion"
    }}), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = load_splits({"test": path}, version="pubmedqa-fixture-v1",
                          expected_hashes={"test": digest}, kind="pubmedqa")
    row = dataset.rows[0]
    assert model_facing_input(row) == {
        "question": "Does the intervention help?", "context": ["Study results", "Limitations"],
        "context_labels": [],
    }
    assert row["reference"]["label"] == "maybe"
    assert "long_answer" not in model_facing_input(row)
    assert label_accuracy([row], {"123": "MAYBE"})["accuracy"] == 1


def test_pubmedqa_original_json_sections_and_expert_label_are_isolated(tmp_path):
    path = tmp_path / "ori-pqal.json"
    source = {
        "12345": {
            "QUESTION": "Does the intervention improve the outcome?",
            "CONTEXTS": ["Background abstract text.", "Methods and results."],
            "LABELS": ["BACKGROUND", "METHODS"], "MESHES": ["Example MeSH"],
            "LONG_ANSWER": "Answer-bearing conclusion excluded from the prompt.",
            "final_decision": "yes", "reasoning_required_pred": "yes", "reasoning_free_pred": "no",
        }
    }
    path.write_text(json.dumps(source), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = load_splits({"development": path}, version="pqa-l-fixture-v1",
                          expected_hashes={"development": digest}, kind="pubmedqa",
                          source_subsets={"development": "pqa_labeled"})
    row = dataset.rows[0]
    assert row["id"] == "12345" and row["reference"]["pubid"] == "12345"
    assert model_facing_input(row) == {
        "question": "Does the intervention improve the outcome?",
        "context": ["Background abstract text.", "Methods and results."],
        "context_labels": ["BACKGROUND", "METHODS"],
    }
    assert row["reference"] == {
        "pubid": "12345", "subset": "pqa_labeled", "source_type": "expert-labeled",
        "meshes": ["Example MeSH"], "label": "yes",
        "long_answer": "Answer-bearing conclusion excluded from the prompt.",
    }
    assert "LONG_ANSWER" not in json.dumps(model_facing_input(row))
    assert "reasoning_required_pred" not in json.dumps(model_facing_input(row))


def test_pubmedqa_unlabeled_and_artificial_sources_remain_distinct(tmp_path):
    unlabeled, artificial = tmp_path / "pqa-u.json", tmp_path / "pqa-a.json"
    unlabeled.write_text(json.dumps({"91": {
        "QUESTION": "Unlabeled question?", "CONTEXTS": ["Context"], "LABELS": ["BACKGROUND"],
        "MESHES": [], "LONG_ANSWER": "Source conclusion without an expert decision.",
    }}), encoding="utf-8")
    artificial.write_text(json.dumps({"92": {
        "QUESTION": "Generated question?", "CONTEXTS": ["Context"], "LABELS": ["RESULTS"],
        "MESHES": [], "LONG_ANSWER": "Generated source conclusion.", "final_decision": "maybe",
    }}), encoding="utf-8")
    hashes = {"validation": hashlib.sha256(unlabeled.read_bytes()).hexdigest(),
              "pilot": hashlib.sha256(artificial.read_bytes()).hexdigest()}
    rows = load_splits({"validation": unlabeled, "pilot": artificial}, version="fixture-v1",
                       expected_hashes=hashes, kind="pubmedqa",
                       source_subsets={"validation": "pqa_unlabeled", "pilot": "pqa_artificial"}).rows
    by_id = {row["id"]: row for row in rows}
    assert "label" not in by_id["91"]["reference"]
    assert by_id["91"]["reference"]["source_type"] == "unlabeled"
    assert by_id["92"]["reference"]["label"] == "maybe"
    assert by_id["92"]["reference"]["source_type"] == "artificially-generated"
    metrics = pubmedqa_decision_metrics(rows, {"92": "maybe"})
    assert metrics["total"] == 1 and metrics["correct"] == 1


def test_pubmedqa_duplicate_split_isolation_and_deterministic_sampling(tmp_path):
    train, development = tmp_path / "train.json", tmp_path / "development.json"
    train_records = {
        "201": {"question": "Question one?", "context": {"contexts": ["Abstract one"], "labels": ["RESULTS"]},
                "final_decision": "yes"},
        "202": {"question": "Question two?", "context": {"contexts": ["Abstract two"], "labels": ["RESULTS"]},
                "final_decision": "no"},
        "203": {"question": "Question three?", "context": {"contexts": ["Abstract three"], "labels": ["RESULTS"]},
                "final_decision": "maybe"},
    }
    train.write_text(json.dumps(train_records), encoding="utf-8")
    train_hash = hashlib.sha256(train.read_bytes()).hexdigest()
    dev_record = {"204": {"question": "Question four?", "context": {"contexts": ["Abstract four"],
                                                                      "labels": ["RESULTS"]},
                           "final_decision": "yes"}}
    development.write_text(json.dumps(dev_record), encoding="utf-8")
    dev_hash = hashlib.sha256(development.read_bytes()).hexdigest()
    paths = {"train": train, "development": development}
    hashes = {"train": train_hash, "development": dev_hash}
    kwargs = {"counts": {"train": 2, "development": 1}, "seed": 31, "version": "pubmedqa-fixture-v1",
              "expected_hashes": hashes, "kind": "pubmedqa",
              "source_subsets": {"train": "pqa_labeled", "development": "pqa_labeled"}}
    first, second = sample_splits(paths, **kwargs), sample_splits(paths, **kwargs)
    assert first.manifest() == second.manifest()
    assert [row["id"] for row in first.rows] == [row["id"] for row in second.rows]
    assert all(row["reference"]["subset"] == "pqa_labeled" for row in first.rows)

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps({"999": train_records["201"]}), encoding="utf-8")
    duplicate_hash = hashlib.sha256(duplicate.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Duplicate"):
        load_splits({"train": train, "development": duplicate}, version="fixture",
                    expected_hashes={"train": train_hash, "development": duplicate_hash}, kind="pubmedqa",
                    source_subsets={"train": "pqa_labeled", "development": "pqa_labeled"})


@pytest.mark.parametrize("record", [
    {"pubid": "not-a-pmid", "question": "Q?", "context": ["C"], "final_decision": "yes"},
    {"pubid": 7, "question": "Q?", "context": ["C"], "final_decision": "unknown"},
    {"pubid": 8, "question": "Q?", "context": {"contexts": ["C"], "labels": ["BACKGROUND", "RESULTS"]},
     "final_decision": "no"},
    {"pubid": 9, "question": "Q?", "context": ["C"], "long_answer": ""},
])
def test_pubmedqa_rejects_malformed_identifiers_context_labels_and_conclusions(tmp_path, record):
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps([record]), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="PubMedQA"):
        load_splits({"development": path}, version="fixture", expected_hashes={"development": digest}, kind="pubmedqa")


def test_pubmedqa_decision_metrics_report_classes_abstention_missing_and_invalid(tmp_path):
    path = tmp_path / "labeled.json"
    records = {str(i): {"question": f"Question {i}?", "context": [f"Abstract {i}"],
                       "final_decision": label}
               for i, label in enumerate(("yes", "no", "maybe", "yes"), start=100)}
    path.write_text(json.dumps(records), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = load_splits({"development": path}, version="fixture", expected_hashes={"development": digest},
                       kind="pubmedqa", source_subsets={"development": "pqa_labeled"}).rows
    metrics = pubmedqa_decision_metrics(rows, {"100": "YES", "101": "maybe", "102": None, "103": "invalid"})
    assert metrics["total"] == 4 and metrics["correct"] == 1
    assert metrics["abstentions"] == 1 and metrics["invalid"] == 1 and metrics["missing"] == 0
    assert metrics["confusion_matrix"]["no"]["maybe"] == 1
    assert metrics["per_class"]["yes"]["recall"] == 0.5
    assert metrics["macro_f1"] is not None
    assert pubmedqa_decision_metrics([], {})["accuracy"] is None


def test_pubmedqa_retrieval_metrics_are_separate_from_decision_labels(tmp_path):
    path = tmp_path / "retrieval.json"
    path.write_text(json.dumps({"123": {"question": "Q?", "context": ["Context"], "final_decision": "maybe"},
                                "124": {"question": "Q2?", "context": ["Context 2"], "final_decision": "yes"}}),
                    encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = load_splits({"development": path}, version="fixture", expected_hashes={"development": digest},
                       kind="pubmedqa").rows
    results = pubmedqa_retrieval_metrics(rows, {"123": ["999", 123], "124": []}, k_values=(1, 2))
    assert results["recall_at_k"] == {1: 0.0, 2: 0.5}
    assert results["mean_reciprocal_rank"] == 0.25
    assert pubmedqa_retrieval_metrics([], {})["available"] is False


def test_pubmedqa_critic_verdicts_require_explicit_independent_mapping():
    references = {"claim-a": "supported", "claim-b": "contradicted", "claim-c": "insufficient"}
    results = pubmedqa_critic_verdict_metrics(references, {
        "claim-a": "supported", "claim-b": "unverified", "claim-c": None,
    })
    assert results["correct"] == 1 and results["total"] == 3
    assert results["abstentions"] == 1
    with pytest.raises(ValueError, match="explicitly supplied"):
        pubmedqa_critic_verdict_metrics({"claim-a": "maybe"}, {"claim-a": "insufficient"})


@pytest.mark.parametrize("record", [
    {"pubid": "bad-context", "question": "Question?", "context": {"contexts": []}, "final_decision": "yes"},
    {"pubid": "bad-label", "question": "Question?", "context": {"contexts": ["Abstract"]}, "final_decision": "uncertain"},
])
def test_pubmedqa_rejects_missing_context_or_nonofficial_label(tmp_path, record):
    path = tmp_path / "bad-pqal.json"
    path.write_text(json.dumps([record]), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        load_splits({"dev": path}, version="fixture", expected_hashes={"dev": digest}, kind="pubmedqa")


def test_duplicate_input_across_splits_and_deterministic_versioned_manifest(tmp_path):
    left, right = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
    record = {"id": "q1", "question": "Question?",
              "options": {"A": "one", "B": "two", "C": "three", "D": "four"}, "answer_idx": "A"}
    left_hash = write_jsonl(left, [record])
    right_hash = write_jsonl(right, [{**record, "id": "q2"}])
    with pytest.raises(ValueError, match="Duplicate"):
        load_splits({"train": left, "test": right}, version="fixture", expected_hashes={"train": left_hash, "test": right_hash}, kind="medqa")
    dataset = load_splits({"train": left}, version="fixture-v3", expected_hashes={"train": left_hash}, kind="medqa")
    assert dataset.sample("train", 1, 19) == dataset.sample("train", 1, 19)
    assert dataset.manifest() == {"version": "fixture-v3", "source_sha256": {"train": left_hash}, "split_counts": {"train": 1}}


def test_vignette_family_leakage_is_rejected_across_splits(tmp_path):
    left, right = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    left_hash = write_jsonl(left, [{"id": "v1", "family_id": "family-shared", "patient_case": "First synthetic presentation"}])
    right_hash = write_jsonl(right, [{"id": "v2", "family_id": "family-shared", "patient_case": "Different synthetic presentation"}])
    with pytest.raises(ValueError, match="family leakage"):
        load_splits({"train": left, "test": right}, version="fixture",
                    expected_hashes={"train": left_hash, "test": right_hash}, kind="vignette")


def test_existing_vignette_and_medqa_interfaces_remain_compatible(tmp_path):
    vignette, medqa = tmp_path / "v.jsonl", tmp_path / "m.jsonl"
    vhash = write_jsonl(vignette, [{"id": "v1", "family_id": "family-1", "patient_case": "Synthetic symptoms", "reference": {"x": 1}}])
    mhash = write_jsonl(medqa, [{"id": "m1", "question": "Question?",
                                  "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
                                  "answer_idx": "A", "answer": "one"}])
    vdata = load_splits({"development": vignette}, version="v1", expected_hashes={"development": vhash}, kind="vignette")
    mdata = load_splits({"test": medqa}, version="m1", expected_hashes={"test": mhash}, kind="medqa")
    assert vdata.rows[0]["patient_case"] == "Synthetic symptoms"
    assert vdata.rows[0]["reference"] == {"x": 1}
    assert mdata.rows[0]["options"]["A"] == "one"
    assert mcq_accuracy(mdata.rows, {"m1": "A"}) == {"total": 1, "correct": 1, "missing": 0, "accuracy": 1.0}


def test_medqa_model_input_excludes_key_and_source_metadata(tmp_path):
    path = tmp_path / "medqa.jsonl"
    digest = write_jsonl(path, [{
        "id": "q-001", "question": "Which option is correct?", "meta_info": "step2&3",
        "options": {"A": "first", "B": "second", "C": "third", "D": "fourth"},
        "answer_idx": "C", "answer": "third",
    }])
    dataset = load_splits({"development": path}, version="fixture-v1",
                          expected_hashes={"development": digest}, kind="medqa")
    row = dataset.rows[0]
    assert model_facing_input(row) == {
        "question": "Which option is correct?",
        "options": {"A": "first", "B": "second", "C": "third", "D": "fourth"},
    }
    assert row["reference"] == {
        "answer_idx": "C", "answer": "third", "metadata": {"meta_info": "step2&3"},
    }
    assert "answer_idx" not in row
    assert "meta_info" not in json.dumps(model_facing_input(row))


@pytest.mark.parametrize("options,answer", [
    ({"A": "one", "B": "two", "C": "three"}, "A"),
    ({"A": "one", "B": "two", "C": "three", "D": "four", "F": "six"}, "A"),
    ({"A": "one", "B": "two", "C": "three", "D": "four"}, "E"),
])
def test_medqa_rejects_noncanonical_options_or_answer_key(tmp_path, options, answer):
    path = tmp_path / "invalid-medqa.jsonl"
    digest = write_jsonl(path, [{"question": "Question?", "options": options, "answer_idx": answer}])
    with pytest.raises(ValueError, match="MedQA"):
        load_splits({"development": path}, version="fixture-v1",
                    expected_hashes={"development": digest}, kind="medqa")


def test_mcq_metrics_separates_accuracy_completion_abstention_and_invalid_output(tmp_path):
    path = tmp_path / "medqa.jsonl"
    digest = write_jsonl(path, [
        {"id": f"q{i}", "question": f"Question {i}?",
         "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
         "answer_idx": "A"}
        for i in range(5)
    ])
    dataset = load_splits({"development": path}, version="fixture-v1",
                          expected_hashes={"development": digest}, kind="medqa")
    metrics = mcq_metrics(dataset.rows, {"q0": "A", "q1": "B", "q2": None, "q3": "Z"})
    assert metrics == {
        "total": 5, "correct": 1, "missing": 1, "abstentions": 1, "invalid": 1,
        "completed": 4, "accuracy": 0.2, "completion_rate": 0.8,
        "abstention_rate": 0.2, "invalid_response_rate": 0.2,
    }
