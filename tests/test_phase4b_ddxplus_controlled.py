import hashlib
import json
import stat

from evaluation.benchmarks import ddxplus_controlled, runner
from evaluation.benchmarks.runner import RunConfig, run


def _private_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _private_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    path.chmod(0o600)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepared_fixture(tmp_path, monkeypatch):
    from app.report.patient import PatientIntake

    subset = tmp_path / "subset"
    subset.mkdir(mode=0o700)
    subset.chmod(0o700)
    source_dir = tmp_path / "source"
    source_dir.mkdir(mode=0o700)
    source_dir.chmod(0o700)
    fake_sources = {
        "release_conditions.json": "condition catalog fixture",
        "release_evidences.json": "evidence catalog fixture",
        "release_train_patients.zip": "train archive fixture",
        "release_validate_patients.zip": "validation archive fixture",
    }
    source_hashes = {}
    for name, contents in fake_sources.items():
        path = source_dir / name
        path.write_text(contents, encoding="utf-8")
        path.chmod(0o600)
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    subset_source_hashes = {
        "condition_catalog": source_hashes["release_conditions.json"],
        "evidence_catalog": source_hashes["release_evidences.json"],
        "train": source_hashes["release_train_patients.zip"],
        "validation": source_hashes["release_validate_patients.zip"],
    }
    source_manifest = {"doi": "10.6084/m9.figshare.22687585.v2", "scope": "development and validation only",
                       "license": "CC-BY-4.0", "files": {
                           name: {"sha256": digest} for name, digest in source_hashes.items()}}
    source_manifest_path = source_dir / "manifest.json"
    source_manifest_hash = _private_json(source_manifest_path, source_manifest)
    monkeypatch.setattr(runner, "DDXPLUS_SOURCE_SHA256", subset_source_hashes)
    monkeypatch.setattr(runner, "DDXPLUS_ACQUISITION_MANIFEST_SHA256", source_manifest_hash)
    monkeypatch.setattr(ddxplus_controlled, "DDXPLUS_SUBSET_MANIFEST_SHA256", "0" * 64)

    splits = {}
    for split, count in (("train", 24), ("validation", 12)):
        ids = [f"fixture-{split}-{index:02d}" for index in range(count)]
        inputs = [{"case_id": case_id, "intake": PatientIntake(
            age=45, chief_complaint="Synthetic cough", symptoms="Reported cough.", synthetic=True
        ).model_dump(mode="json")} for case_id in ids]
        refs = [{"case_id": case_id, "reference": {"pathology": "Fixture condition",
                 "differential_diagnosis": [["Fixture condition", 1.0]]}} for case_id in ids]
        input_name, reference_name = f"{split}-model-inputs.jsonl", f"{split}-evaluator-references.jsonl"
        input_hash = _private_jsonl(subset / input_name, inputs)
        reference_hash = _private_jsonl(subset / reference_name, refs)
        splits[split] = {"selected": count, "selected_case_ids": ids,
                         "model_input_file": input_name, "model_input_sha256": input_hash,
                         "reference_file": reference_name, "reference_sha256": reference_hash}
    manifest = {"dataset_version": "10.6084/m9.figshare.22687585.v2", "seed": 20261227,
                "held_out_test_split_accessed": False, "source_sha256": subset_source_hashes,
                "splits": splits}
    manifest_path = subset / "manifest.json"
    manifest_hash = _private_json(manifest_path, manifest)
    monkeypatch.setattr(runner, "DDXPLUS_SUBSET_MANIFEST_SHA256", manifest_hash)
    monkeypatch.setattr(ddxplus_controlled, "DDXPLUS_SUBSET_MANIFEST_SHA256", manifest_hash)
    return subset, source_manifest_path, source_manifest_hash, manifest_hash


def test_prepared_subset_binding_separates_model_inputs_and_references(tmp_path, monkeypatch):
    subset, source_path, source_hash, subset_hash = _prepared_fixture(tmp_path, monkeypatch)
    split = "train"
    manifest = json.loads((subset / "manifest.json").read_text())
    entry = manifest["splits"][split]
    config = RunConfig(
        dataset_kind="ddxplus", dataset_version="10.6084/m9.figshare.22687585.v2", split=split,
        dataset_path=subset / entry["model_input_file"], dataset_sha256=entry["model_input_sha256"],
        task="differential_recovery", component="controlled-workflow", model_profile="mock-only-v1",
        execution_mode="controlled", seed=20261227, sample_count=24,
        predictions_path=tmp_path / "predictions.json", predictions_sha256="a" * 64,
        annotation_path=subset / entry["reference_file"], annotation_sha256=entry["reference_sha256"],
        output_directory=tmp_path / "scored", metric_options={}, evidence_configuration={},
        subset_manifest_path=subset / "manifest.json", subset_manifest_sha256=subset_hash,
        source_manifest_path=source_path, source_manifest_sha256=source_hash,
    )
    loaded = runner._load_dataset(config)
    assert len(loaded.rows) == 24
    assert "Fixture condition" not in json.dumps(loaded.rows[0]["model_input"])
    assert loaded.rows[0]["reference"]["pathology"] == "Fixture condition"


def test_controlled_ddxplus_workflow_to_phase4a_scores_all_train_cases(tmp_path, monkeypatch):
    from app.report.patient import PatientIntake

    subset, source_path, source_hash, subset_hash = _prepared_fixture(tmp_path, monkeypatch)
    prompts = []
    original_invoker = ddxplus_controlled._controlled_invoker

    def capture_request(request):
        prompts.append(request.prompt)
        return original_invoker(request)

    monkeypatch.setattr(ddxplus_controlled, "_controlled_invoker", capture_request)
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(mode=0o700)
    artifact_dir.chmod(0o700)
    prediction_path = artifact_dir / "train-predictions.json"
    produced = ddxplus_controlled.execute_controlled_split(subset, "train", prediction_path)
    assert produced["case_count"] == 24
    assert produced["controlled_mock_invocations"] == 48
    assert produced["genuine_model_invocations"] == produced["provider_requests"] == 0
    payload = json.loads(prediction_path.read_text())
    assert all(item["differential"] == [] and item["report"]["validation_status"] == "passed"
               for item in payload["predictions"].values())
    assert prompts and all("Fixture condition" not in prompt for prompt in prompts)
    input_rows = [json.loads(line) for line in (subset / "train-model-inputs.jsonl").read_text().splitlines()]
    for row in input_rows:
        expected_case = PatientIntake.model_validate(row["intake"]).case_text()
        assert payload["predictions"][row["case_id"]]["report"]["case"]["original_text"] == expected_case
    entry = json.loads((subset / "manifest.json").read_text())["splits"]["train"]
    config = RunConfig(
        dataset_kind="ddxplus", dataset_version="10.6084/m9.figshare.22687585.v2", split="train",
        dataset_path=subset / entry["model_input_file"], dataset_sha256=entry["model_input_sha256"],
        task="differential_recovery", component="controlled-workflow", model_profile="mock-only-v1",
        execution_mode="controlled", seed=20261227, sample_count=24,
        predictions_path=prediction_path, predictions_sha256=produced["predictions_sha256"],
        annotation_path=subset / entry["reference_file"], annotation_sha256=entry["reference_sha256"],
        output_directory=tmp_path / "scored", metric_options={}, evidence_configuration={},
        subset_manifest_path=subset / "manifest.json", subset_manifest_sha256=subset_hash,
        source_manifest_path=source_path, source_manifest_sha256=source_hash,
    )
    result = run(config)
    metrics = result["results"]["metrics"]
    assert metrics["total"] == 24
    assert metrics["case_coverage"] == {"completed_workflow_cases": 24, "denominator": 24}
    assert metrics["prediction_artifact_coverage"] == {"cases_with_workflow_artifact": 24, "denominator": 24}
    assert metrics["canonical_report_valid_count"] == 24
    assert metrics["abstention_count"] == 24 and metrics["abstention_rate"] == 1.0
    assert metrics["top1_pathology_recovery"] == 0.0
    assert metrics["top3_pathology_recovery"] == metrics["top5_pathology_recovery"] == 0.0
    assert metrics["reference_differential_coverage"] == 0.0
    assert metrics["controlled_mock_dispatches"] == 48
    assert metrics["genuine_model_invocations"] == metrics["provider_requests"] == 0
    score_manifest = json.loads((tmp_path / "scored" / "manifest.json").read_text())
    assert "evaluation/benchmarks/ddxplus_controlled.py" in score_manifest["workflow_source_fingerprints"]
    assert "app/main.py" in score_manifest["workflow_source_fingerprints"]
    assert score_manifest["dataset"]["source_sha256"]["subset_manifest"] == subset_hash
    assert stat.S_IMODE((tmp_path / "scored").stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (tmp_path / "scored").iterdir())


def test_prepared_subset_rejects_modified_input_bytes(tmp_path, monkeypatch):
    subset, source_path, source_hash, subset_hash = _prepared_fixture(tmp_path, monkeypatch)
    manifest = json.loads((subset / "manifest.json").read_text())
    entry = manifest["splits"]["validation"]
    input_path = subset / entry["model_input_file"]
    input_path.write_text(input_path.read_text() + "\n", encoding="utf-8")
    input_path.chmod(0o600)
    config = RunConfig(
        dataset_kind="ddxplus", dataset_version="10.6084/m9.figshare.22687585.v2", split="validation",
        dataset_path=input_path, dataset_sha256=entry["model_input_sha256"], task="differential_recovery",
        component="controlled-workflow", model_profile="mock-only-v1", execution_mode="controlled",
        seed=20261227, sample_count=12, predictions_path=tmp_path / "predictions.json",
        predictions_sha256="a" * 64, annotation_path=subset / entry["reference_file"],
        annotation_sha256=entry["reference_sha256"], output_directory=tmp_path / "out",
        metric_options={}, evidence_configuration={}, subset_manifest_path=subset / "manifest.json",
        subset_manifest_sha256=subset_hash, source_manifest_path=source_path, source_manifest_sha256=source_hash,
    )
    try:
        runner._load_dataset(config)
    except runner.BenchmarkConfigurationError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("Modified DDXPlus inputs must be rejected.")
