import hashlib
import json
import stat

import pytest

from evaluation.benchmarks.runner import (
    BenchmarkConfigurationError,
    GenuineExecutionBlocked,
    RunConfig,
    baseline_profiles,
    run,
)


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(tmp_path, *, kind="medqa", task="medical_qa", source=None, prediction=None,
            split="development", annotations=None, baseline_arm=None):
    source = source if source is not None else [{
        "id": "q1", "question": "Synthetic fixture question?",
        "options": {"A": "first", "B": "second", "C": "third", "D": "fourth"},
        "answer_idx": "B", "answer": "second", "explanation": "Evaluator-only explanation.",
    }]
    source_path = tmp_path / "source.jsonl"
    source_hash = hashlib.sha256(("".join(json.dumps(row) + "\n" for row in source)).encode()).hexdigest()
    source_path.write_text("".join(json.dumps(row) + "\n" for row in source), encoding="utf-8")
    prediction_path = tmp_path / "predictions.json"
    _write(prediction_path, {"predictions": prediction if prediction is not None else {"q1": "B"}})
    annotation_path = None
    annotation_hash = None
    if annotations is not None:
        annotation_path = tmp_path / "annotations.json"
        annotation_hash = _write(annotation_path, {"dataset_version": "fixture-v1", "split": split,
                                                   "held_out_accessed": False, "cases": annotations})
    return RunConfig(
        dataset_kind=kind, dataset_version="fixture-v1", split=split,
        dataset_path=source_path, dataset_sha256=source_hash,
        task=task, component="fixture-component", model_profile="controlled-fixture-v1",
        execution_mode="controlled", seed=41, sample_count=len(source),
        predictions_path=prediction_path, predictions_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        annotation_path=annotation_path, annotation_sha256=annotation_hash,
        output_directory=tmp_path / "output", metric_options={}, evidence_configuration={},
        baseline_arm=baseline_arm,
    )


def test_medqa_controlled_run_separates_inputs_references_and_exports_private_reproducibility(tmp_path):
    result = run(_config(tmp_path))
    output = tmp_path / "output"
    assert result["results"]["metrics"]["accuracy"] == 1.0
    assert result["results"]["model_invocations"] == result["results"]["provider_requests"] == 0
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in output.iterdir())
    inputs = (output / "model-inputs.jsonl").read_text()
    references = (output / "evaluator-references.jsonl").read_text()
    assert "Evaluator-only explanation" not in inputs and '"answer_idx"' not in inputs
    assert '"answer_idx":"B"' in references
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["held_out_enabled"] is False
    assert manifest["provider_requests"] == 0
    assert "sealed evaluator" in manifest["isolation_note"]
    assert "Genuine model performance: not measured" in (output / "summary.md").read_text()


def test_runner_rejects_genuine_mode_and_held_out_split(tmp_path):
    genuine = _config(tmp_path)
    with pytest.raises(GenuineExecutionBlocked):
        RunConfig(**{**genuine.__dict__, "execution_mode": "genuine"}).validate()
    held_out = _config(tmp_path, split="test")
    with pytest.raises(BenchmarkConfigurationError, match="Held-out"):
        held_out.validate()


def test_runner_preserves_missing_and_abstention_as_distinct_qa_outcomes(tmp_path):
    missing = _config(tmp_path, prediction={})
    metrics = run(missing)["results"]["metrics"]
    assert metrics["missing"] == 1 and metrics["abstentions"] == 0
    abstaining = _config(tmp_path, prediction={"q1": None})
    abstaining = RunConfig(**{**abstaining.__dict__, "output_directory": tmp_path / "abstention-output"})
    metrics = run(abstaining)["results"]["metrics"]
    assert metrics["missing"] == 0 and metrics["abstentions"] == 1


def test_task_dataset_compatibility_rejects_unsupported_labels(tmp_path):
    config = _config(tmp_path, kind="ddxplus", task="planner_routing")
    with pytest.raises(BenchmarkConfigurationError, match="Unsupported dataset-task"):
        config.validate()


def test_planner_routing_is_unavailable_without_independent_routing_labels(tmp_path):
    source = [{"id": "v1", "family_id": "f1", "patient_case": "Synthetic vignette."}]
    config = _config(tmp_path, kind="vignette", task="planner_routing", source=source,
                     prediction={"v1": ["Cardiology"]})
    metric = run(config)["results"]["metrics"]
    assert metric == {"available": False, "reason": "explicit required/acceptable routing labels unavailable"}


def test_medmcqa_specialty_metrics_keep_unmapped_source_subjects_separate(tmp_path):
    source = [{
        "id": "m1", "question": "Fixture cardiology question?", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
        "cop": 1, "choice_type": "single", "subject_name": "Cardiology", "topic_name": "Fixture",
    }, {
        "id": "m2", "question": "Fixture broad question?", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
        "cop": 2, "choice_type": "single", "subject_name": "Unclassified Subject", "topic_name": "Fixture",
    }]
    config = _config(tmp_path, kind="medmcqa", task="specialist_qa", source=source,
                     prediction={"m1": "A", "m2": "B"})
    metrics = run(config)["results"]["metrics"]
    assert metrics["mapping_version"] == "medmcqa-specialty-map-v1"
    assert metrics["categories"]["Cardiology"]["accuracy"] == 1.0
    assert metrics["categories"]["unmapped"]["total"] == 1
    inputs = (tmp_path / "output" / "model-inputs.jsonl").read_text()
    references = (tmp_path / "output" / "evaluator-references.jsonl").read_text()
    assert '"cop"' not in inputs and "Unclassified Subject" not in inputs
    assert '"answer_idx":"A"' in references


def test_pubmedqa_maybe_is_scored_as_qa_label_not_critic_verdict(tmp_path):
    source = [{"pubid": 991, "question": "Does the fixture establish an effect?", "context": ["Synthetic abstract context."],
               "context_labels": ["Conclusion"], "final_decision": "maybe", "long_answer": "Answer-bearing text."}]
    config = _config(tmp_path, kind="pubmedqa", task="medical_qa", source=source, prediction={"991": "maybe"})
    metric = run(config)["results"]["metrics"]
    assert metric["accuracy"] == 1.0
    inputs = (tmp_path / "output" / "model-inputs.jsonl").read_text()
    assert "Answer-bearing text" not in inputs and "final_decision" not in inputs


def test_graph_task_requires_fingerprinted_explicit_annotations(tmp_path):
    config = _config(tmp_path, kind="medqa", task="graph_retrieval")
    with pytest.raises(BenchmarkConfigurationError, match="requires separately fingerprinted annotations"):
        config.validate()


def test_annotation_split_binding_rejects_mismatch_and_held_out_declaration(tmp_path):
    config = _config(tmp_path, kind="vignette", task="graph_retrieval", source=[
        {"id": "v1", "family_id": "f1", "patient_case": "Synthetic graph query."}
    ], prediction={"v1": {"node_ids": [], "edge_ids": []}}, annotations={"v1": {"node_ids": [], "edge_ids": []}})
    raw = json.loads(config.annotation_path.read_text())
    raw["split"] = "test"
    config.annotation_path.write_text(json.dumps(raw) + "\n")
    config = RunConfig(**{**config.__dict__, "annotation_sha256": hashlib.sha256(config.annotation_path.read_bytes()).hexdigest()})
    with pytest.raises(BenchmarkConfigurationError, match="matching dataset version and split"):
        run(config)


def test_text_retrieval_uses_explicit_relevance_grades_and_preserves_missing_as_unavailable(tmp_path):
    source = [{"id": "v1", "family_id": "f1", "patient_case": "Synthetic query one."},
              {"id": "v2", "family_id": "f2", "patient_case": "Synthetic query two."}]
    config = _config(tmp_path, kind="vignette", task="text_retrieval", source=source,
                     prediction={"v1": {"ranked_ids": ["chunk-a", "chunk-b"], "latency_seconds": 0.04}},
                     annotations={"v1": {"grades": {"chunk-a": 2, "chunk-b": 0}},
                                  "v2": {"grades": {"chunk-z": 1}}})
    metrics = run(config)["results"]["metrics"]
    assert metrics["per_case"]["v1"]["recall_at_k"] == 1.0
    assert metrics["per_case"]["v1"]["reciprocal_rank_at_k"] == 1.0
    assert metrics["per_case"]["v1"]["retrieval_latency_seconds"] == 0.04
    assert metrics["per_case"]["v2"]["available"] is False


def test_pubmedqa_source_article_retrieval_uses_pmid_target(tmp_path):
    source = [{"pubid": 991, "question": "Which article?", "context": ["Synthetic abstract context."],
               "context_labels": ["Conclusion"], "final_decision": "maybe"}]
    config = _config(tmp_path, kind="pubmedqa", task="text_retrieval", source=source,
                     prediction={"991": ["992", "991"]})
    metrics = run(config)["results"]["metrics"]
    assert metrics["recall_at_k"][5] == 1.0
    assert metrics["mean_reciprocal_rank"] == 0.5


def test_pubmedqa_unlabeled_subset_keeps_decision_metric_unavailable(tmp_path):
    source = [{"pubid": 993, "question": "Unlabeled fixture question?", "context": ["Synthetic abstract."],
               "context_labels": ["Methods"]}]
    config = _config(tmp_path, kind="pubmedqa", task="medical_qa", source=source,
                     prediction={"993": "yes"})
    metrics = run(config)["results"]["metrics"]
    assert metrics["available"] is False
    assert metrics["accuracy"] is None


def test_graph_retrieval_scores_explicit_node_edge_and_citation_labels(tmp_path):
    config = _config(
        tmp_path, kind="medqa", task="graph_retrieval",
        prediction={"q1": {"node_ids": ["n1"], "edge_ids": ["e1"], "cited_ids": ["e1"]}},
        annotations={"q1": {"node_ids": ["n1"], "edge_ids": ["e1"]}},
    )
    metrics = run(config)["results"]["metrics"]["per_case"]["q1"]
    assert metrics["node_ids"] == {"precision": 1.0, "recall": 1.0}
    assert metrics["edge_ids"] == {"precision": 1.0, "recall": 1.0}
    assert metrics["citation_validity"] == 1.0


def test_full_workflow_scores_canonical_report_and_keeps_real_execution_fields(tmp_path):
    from app.report.demo import run_demo

    source = [{"id": "v1", "family_id": "f1", "patient_case": "Controlled synthetic report fixture."}]
    canonical_report = run_demo("full")["report"].model_dump(mode="json")
    config = _config(
        tmp_path, kind="vignette", task="full_workflow", source=source,
        prediction={"v1": {"status": "complete", "report": canonical_report,
                          "execution": {"latency_seconds": 12.5, "input_tokens": 510, "peak_memory_mib": 2048}}},
        baseline_arm="B0",
    )
    metrics = run(config)["results"]["metrics"]
    assert metrics["complete"] == 1 and metrics["report_schema_validity"] == 1.0
    stored = json.loads((tmp_path / "output" / "execution-measurements.json").read_text())
    assert stored["v1"] == {"latency_seconds": 12.5, "input_tokens": 510, "peak_memory_mib": 2048}


def test_ddxplus_runner_reports_simulator_differential_metrics(tmp_path):
    source = [{"AGE": "42", "SEX": "F", "PATHOLOGY": "Condition A", "EVIDENCES": "['E1']",
               "INITIAL_EVIDENCE": "E1", "DIFFERENTIAL_DIAGNOSIS": "[['Condition A', 0.7], ['Condition B', 0.3]]"}]
    config = _config(tmp_path, kind="ddxplus", task="differential_recovery", source=source,
                     prediction={})
    csv_path = tmp_path / "ddx.csv"
    csv_path.write_text(
        "id,AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS\n"
        'fixture-0,42,F,Condition A,"[\'E1\']",E1,"[[\'Condition A\', 0.7], [\'Condition B\', 0.3]]"\n',
        encoding="utf-8",
    )
    config = RunConfig(**{**config.__dict__, "dataset_path": csv_path,
                          "dataset_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()})
    prediction_path = config.predictions_path
    _write(prediction_path, {"predictions": {"fixture-0": ["Condition A", "Condition B"]}})
    config = RunConfig(**{**config.__dict__, "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest()})
    metrics = run(config)["results"]["metrics"]
    assert metrics["top1_pathology_recovery"] == 1.0
    assert metrics["top3_pathology_recovery"] == 1.0
    assert metrics["reference_differential_coverage"] == 1.0


def test_consensus_and_critic_paths_require_and_score_explicit_reference_artifacts(tmp_path):
    from app.consensus.schemas import ConsensusOutput
    from app.critic.schemas import CriticOutput

    source = [{"id": "v1", "family_id": "f1", "patient_case": "Synthetic fixture."}]
    consensus = ConsensusOutput(status="passthrough", mode="disabled", method="none", reason="fixture", partial=False)
    consensus_config = _config(
        tmp_path, kind="vignette", task="consensus", source=source,
        prediction={"v1": consensus.model_dump(mode="json")},
        annotations={"v1": {"reference": consensus.model_dump(mode="json"), "labels": {"label": "fixture"}}},
    )
    assert run(consensus_config)["results"]["metrics"]["per_case"]["v1"]["available"] is True

    # Use a separate output path and response artifact for the Critic task.
    critic = CriticOutput(mode="disabled", status="skipped", termination="not_requested")
    critic_config = _config(
        tmp_path, kind="vignette", task="semantic_critic", source=source,
        prediction={"v1": critic.model_dump(mode="json")},
        annotations={"v1": {"labels": {"label": "controlled empty-claim fixture", "verdicts": {}, "edits": {}, "claim_ids": []}}},
    )
    critic_config = RunConfig(**{**critic_config.__dict__, "output_directory": tmp_path / "critic-output"})
    assert run(critic_config)["results"]["metrics"]["per_case"]["v1"]["available"] is True


def test_existing_b0_to_b8_protocol_profiles_are_exposed_unchanged():
    profiles = baseline_profiles()
    assert set(profiles) == {"B0", "B1", "B2", "B2m", "B3", "B4", "B5", "B6", "B7", "B8"}
    assert profiles["B1"]["retrieval"] == "text"
    assert profiles["B5"]["retrieval"] == "hybrid"
    assert profiles["B8"]["max_revision_iterations"] == 2
