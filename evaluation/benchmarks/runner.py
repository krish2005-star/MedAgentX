"""Offline, versioned benchmark scoring runner.

This runner consumes pre-recorded controlled predictions. It never imports a
provider, constructs a model runtime, or creates an approval. Its input and
reference exports are separated for leakage reduction, not cryptographically
sealed against an evaluator with filesystem access.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from typing import Any

from evaluation.benchmarks.datasets import (
    Dataset,
    ddxplus_metrics,
    load_splits,
    map_medmcqa_specialty,
    mcq_metrics,
    medmcqa_specialty_metrics,
    model_facing_input,
    pubmedqa_decision_metrics,
    pubmedqa_retrieval_metrics,
)

CONFIG_VERSION = 1
TASKS = {
    "planner_routing", "medical_qa", "specialist_qa", "differential_recovery",
    "text_retrieval", "graph_retrieval", "consensus", "semantic_critic", "full_workflow",
}
SAFE_SPLITS = {"train", "development", "validation", "dev"}
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs" / "draft_protocol.json"
DDXPLUS_SUBSET_MANIFEST_SHA256 = "c6a7659e83cfb9ffbd60b585531906789939f0801c052f72429177ff52746f02"
DDXPLUS_ACQUISITION_MANIFEST_SHA256 = "93e6c599af7358dd372a11cfcdca6f763fdbd1a9d9fefb99596500328a8a40f2"
DDXPLUS_SOURCE_SHA256 = {
    "condition_catalog": "56edf4682d8e86a4209fc3a33932e50ce03d1cc1fecc326c26d5ef8fa5c24890",
    "evidence_catalog": "281c78b044ae60514e28ecc9052d08a8225dd3e2db3f00f8788b99c47b05e0c0",
    "train": "174ae1d56f36a15b7144838ecd214e1e1748a5369fc90c559529b6dc6ecfb218",
    "validation": "625a96855becf0efe5da339fd3d440aa99597d48f784957a97dacc3fceaa7e40",
}


class BenchmarkConfigurationError(ValueError):
    """The versioned run configuration or its referenced artifacts are invalid."""


class GenuineExecutionBlocked(PermissionError):
    """Genuine execution belongs to existing approval-controlled runners."""


def _digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _write_private(path: Path, content: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class RunConfig:
    dataset_kind: str
    dataset_version: str
    split: str
    dataset_path: Path
    dataset_sha256: str
    task: str
    component: str
    model_profile: str
    execution_mode: str
    seed: int
    sample_count: int
    predictions_path: Path
    predictions_sha256: str
    output_directory: Path
    metric_options: dict
    evidence_configuration: dict
    annotation_path: Path | None = None
    annotation_sha256: str | None = None
    evidence_catalog_path: Path | None = None
    evidence_catalog_sha256: str | None = None
    condition_catalog_path: Path | None = None
    condition_catalog_sha256: str | None = None
    subset_manifest_path: Path | None = None
    subset_manifest_sha256: str | None = None
    source_manifest_path: Path | None = None
    source_manifest_sha256: str | None = None
    baseline_arm: str | None = None

    @classmethod
    def from_dict(cls, value: dict, *, base_directory: Path) -> "RunConfig":
        if not isinstance(value, dict) or value.get("schema_version") != CONFIG_VERSION:
            raise BenchmarkConfigurationError("Unsupported benchmark configuration schema_version.")
        dataset = value.get("dataset")
        artifacts = value.get("artifacts")
        if not isinstance(dataset, dict) or not isinstance(artifacts, dict):
            raise BenchmarkConfigurationError("dataset and artifacts objects are required.")

        def path_field(mapping: dict, name: str, *, optional: bool = False):
            raw = mapping.get(name)
            if raw is None and optional:
                return None
            if not isinstance(raw, str) or not raw.strip():
                raise BenchmarkConfigurationError(f"Missing path: {name}.")
            return (base_directory / raw).resolve()

        reference_mapping = dataset if dataset.get("evaluator_references") is not None else artifacts
        reference_path_field = "evaluator_references" if reference_mapping is dataset else "annotations"
        reference_hash_field = "evaluator_references_sha256" if reference_mapping is dataset else "annotations_sha256"

        config = cls(
            dataset_kind=dataset.get("kind"), dataset_version=dataset.get("version"),
            split=dataset.get("split"), dataset_path=path_field(dataset, "path"),
            dataset_sha256=dataset.get("sha256"), task=value.get("task"),
            component=value.get("component"), model_profile=value.get("model_profile"),
            execution_mode=value.get("execution_mode"), seed=value.get("seed"),
            sample_count=value.get("sample_count"), predictions_path=path_field(artifacts, "predictions"),
            predictions_sha256=artifacts.get("predictions_sha256"),
            annotation_path=path_field(reference_mapping, reference_path_field, optional=True),
            annotation_sha256=reference_mapping.get(reference_hash_field),
            output_directory=path_field(value, "output_directory"),
            metric_options=value.get("metrics", {}), evidence_configuration=value.get("evidence", {}),
            evidence_catalog_path=path_field(dataset, "evidence_catalog", optional=True),
            evidence_catalog_sha256=dataset.get("evidence_catalog_sha256"),
            condition_catalog_path=path_field(dataset, "condition_catalog", optional=True),
            condition_catalog_sha256=dataset.get("condition_catalog_sha256"),
            subset_manifest_path=path_field(dataset, "subset_manifest", optional=True),
            subset_manifest_sha256=dataset.get("subset_manifest_sha256"),
            source_manifest_path=path_field(dataset, "source_manifest", optional=True),
            source_manifest_sha256=dataset.get("source_manifest_sha256"),
            baseline_arm=value.get("baseline_arm"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.execution_mode != "controlled":
            raise GenuineExecutionBlocked(
                "This runner accepts controlled prediction artifacts only; genuine execution must use its existing authorization-reviewed runner."
            )
        if self.dataset_kind not in {"vignette", "medqa", "medmcqa", "pubmedqa", "ddxplus"}:
            raise BenchmarkConfigurationError("Unsupported dataset kind.")
        if self.split not in SAFE_SPLITS:
            raise BenchmarkConfigurationError("Held-out, test, pilot, and unspecified splits are disabled.")
        if self.task not in TASKS:
            raise BenchmarkConfigurationError("Unsupported evaluation task.")
        if not all(isinstance(item, str) and item.strip() for item in (
            self.dataset_version, self.component, self.model_profile,
        )):
            raise BenchmarkConfigurationError("Dataset version, component, and model profile are required.")
        if (type(self.seed) is not int or type(self.sample_count) is not int or self.sample_count < 1
                or not _is_digest(self.dataset_sha256) or not _is_digest(self.predictions_sha256)):
            raise BenchmarkConfigurationError("Invalid sample bounds or SHA-256 binding.")
        if self.metric_options is None or not isinstance(self.metric_options, dict):
            raise BenchmarkConfigurationError("metrics must be an object.")
        if not isinstance(self.evidence_configuration, dict):
            raise BenchmarkConfigurationError("evidence must be an object.")
        if (self.annotation_path is None) != (self.annotation_sha256 is None):
            raise BenchmarkConfigurationError("Annotations require a matching SHA-256 binding.")
        if self.annotation_sha256 is not None and not _is_digest(self.annotation_sha256):
            raise BenchmarkConfigurationError("Invalid annotation SHA-256.")
        if (self.evidence_catalog_path is None) != (self.evidence_catalog_sha256 is None):
            raise BenchmarkConfigurationError("DDXPlus evidence catalog requires a SHA-256 binding.")
        if (self.condition_catalog_path is None) != (self.condition_catalog_sha256 is None):
            raise BenchmarkConfigurationError("DDXPlus condition catalog requires a SHA-256 binding.")
        if (self.subset_manifest_path is None) != (self.subset_manifest_sha256 is None):
            raise BenchmarkConfigurationError("Prepared DDXPlus subsets require a fingerprinted subset manifest.")
        if (self.source_manifest_path is None) != (self.source_manifest_sha256 is None):
            raise BenchmarkConfigurationError("Prepared DDXPlus subsets require a fingerprinted source acquisition manifest.")
        if (self.subset_manifest_path is None) != (self.source_manifest_path is None):
            raise BenchmarkConfigurationError("Prepared DDXPlus subsets require both subset and source manifests.")
        if self.subset_manifest_path is not None and self.annotation_path is None:
            raise BenchmarkConfigurationError("Prepared DDXPlus input and evaluator-reference files must be bound together.")
        if self.subset_manifest_path is not None and self.dataset_kind != "ddxplus":
            raise BenchmarkConfigurationError("Prepared subset manifests are supported only for DDXPlus.")
        if self.baseline_arm is not None and (self.task != "full_workflow" or self.baseline_arm not in baseline_profiles()):
            raise BenchmarkConfigurationError("B0–B8 labels are available only for full_workflow and must exist in the frozen draft protocol.")
        _validate_compatibility(self)


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_compatibility(config: RunConfig) -> None:
    valid = {
        "planner_routing": {"vignette"},
        "medical_qa": {"medqa", "medmcqa", "pubmedqa"},
        "specialist_qa": {"medmcqa"},
        "differential_recovery": {"ddxplus"},
        "text_retrieval": {"vignette", "medqa", "medmcqa", "pubmedqa", "ddxplus"},
        "graph_retrieval": {"vignette", "ddxplus", "medqa", "medmcqa", "pubmedqa"},
        "consensus": {"vignette", "ddxplus"},
        "semantic_critic": {"vignette", "ddxplus"},
        "full_workflow": {"vignette", "ddxplus"},
    }
    if config.dataset_kind not in valid[config.task]:
        raise BenchmarkConfigurationError(f"Unsupported dataset-task combination: {config.dataset_kind}/{config.task}.")
    if (config.task in {"graph_retrieval", "consensus", "semantic_critic"}
            or config.task == "text_retrieval" and config.dataset_kind != "pubmedqa") and config.annotation_path is None:
        raise BenchmarkConfigurationError(f"{config.task} requires separately fingerprinted annotations.")


def baseline_profiles() -> dict:
    """Expose the existing B0–B8 protocol definitions without reinterpreting them."""
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    arms = protocol.get("arms")
    if not isinstance(arms, dict) or set(arms) != {"B0", "B1", "B2", "B2m", "B3", "B4", "B5", "B6", "B7", "B8"}:
        raise BenchmarkConfigurationError("The existing draft protocol arm inventory is unexpected.")
    return {name: dict(arm) for name, arm in arms.items()}


def _read_json(path: Path, expected_hash: str, label: str) -> Any:
    if not path.is_file() or _digest_file(path) != expected_hash:
        raise BenchmarkConfigurationError(f"{label} is missing or its SHA-256 does not match.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BenchmarkConfigurationError(f"{label} is not valid UTF-8 JSON.") from exc


def _load_dataset(config: RunConfig) -> Dataset:
    if config.subset_manifest_path is not None:
        return _load_prepared_ddxplus(config)
    catalogs = {}
    if config.evidence_catalog_path:
        catalogs.update(evidence_catalog=config.evidence_catalog_path,
                        expected_evidence_hash=config.evidence_catalog_sha256)
    if config.condition_catalog_path:
        catalogs.update(condition_catalog=config.condition_catalog_path,
                        expected_condition_hash=config.condition_catalog_sha256)
    return load_splits(
        {config.split: config.dataset_path}, version=config.dataset_version,
        expected_hashes={config.split: config.dataset_sha256}, kind=config.dataset_kind, **catalogs,
    )


def _private_regular_file(path: Path, label: str) -> None:
    try:
        info = path.lstat()
        parent_mode = stat.S_IMODE(path.parent.lstat().st_mode)
    except OSError as exc:
        raise BenchmarkConfigurationError(f"{label} is unavailable.") from exc
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
        raise BenchmarkConfigurationError(f"{label} must be an owner-only regular file (0600).")
    if parent_mode != 0o700:
        raise BenchmarkConfigurationError(f"{label} parent directory must be owner-only (0700).")


def _jsonl(path: Path, expected_hash: str, label: str) -> list[dict]:
    if _digest_file(path) != expected_hash:
        raise BenchmarkConfigurationError(f"{label} SHA-256 does not match its subset manifest.")
    rows = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise BenchmarkConfigurationError(f"{label} contains a blank row at line {line_number}.")
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise BenchmarkConfigurationError(f"{label} rows must be JSON objects.")
                rows.append(item)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BenchmarkConfigurationError(f"{label} is not valid UTF-8 JSONL.") from exc
    return rows


def _load_prepared_ddxplus(config: RunConfig) -> Dataset:
    """Load only the previously frozen, private DDXPlus 24/12 development subsets."""
    from app.report.patient import PatientIntake

    assert config.subset_manifest_path and config.source_manifest_path and config.annotation_path
    manifest_path, source_path = config.subset_manifest_path, config.source_manifest_path
    input_path, reference_path = config.dataset_path, config.annotation_path
    for path, label in ((manifest_path, "DDXPlus subset manifest"), (source_path, "DDXPlus source manifest"),
                        (input_path, "DDXPlus prepared inputs"), (reference_path, "DDXPlus evaluator references")):
        _private_regular_file(path, label)
    manifest = _read_json(manifest_path, config.subset_manifest_sha256, "DDXPlus subset manifest")
    source_manifest = _read_json(source_path, config.source_manifest_sha256, "DDXPlus source manifest")
    if (config.subset_manifest_sha256 != DDXPLUS_SUBSET_MANIFEST_SHA256
            or config.source_manifest_sha256 != DDXPLUS_ACQUISITION_MANIFEST_SHA256):
        raise BenchmarkConfigurationError("DDXPlus prepared subset/source manifest is not the pinned original.")
    if (manifest.get("dataset_version") != "10.6084/m9.figshare.22687585.v2"
            or config.dataset_version != "10.6084/m9.figshare.22687585.v2"
            or manifest.get("seed") != 20261227 or manifest.get("held_out_test_split_accessed") is not False
            or manifest.get("source_sha256") != DDXPLUS_SOURCE_SHA256
            or source_manifest.get("doi") != "10.6084/m9.figshare.22687585.v2"
            or source_manifest.get("scope") != "development and validation only"
            or source_manifest.get("license") != "CC-BY-4.0"):
        raise BenchmarkConfigurationError("DDXPlus dataset version, acquisition scope, or source bindings changed.")
    source_files = source_manifest.get("files")
    if not isinstance(source_files, dict) or {name: item.get("sha256") for name, item in source_files.items()} != {
        "release_conditions.json": DDXPLUS_SOURCE_SHA256["condition_catalog"],
        "release_evidences.json": DDXPLUS_SOURCE_SHA256["evidence_catalog"],
        "release_train_patients.zip": DDXPLUS_SOURCE_SHA256["train"],
        "release_validate_patients.zip": DDXPLUS_SOURCE_SHA256["validation"],
    }:
        raise BenchmarkConfigurationError("DDXPlus source acquisition manifest content bindings changed.")
    for name, record in source_files.items():
        source_artifact = source_path.parent / name
        if not source_artifact.is_file() or _digest_file(source_artifact) != record.get("sha256"):
            raise BenchmarkConfigurationError(f"Pinned DDXPlus source artifact failed verification: {name}.")
    if config.split not in {"train", "validation"}:
        raise BenchmarkConfigurationError("Only the preserved DDXPlus train and validation subsets are available.")
    split_manifest = manifest.get("splits", {}).get(config.split)
    expected_count = 24 if config.split == "train" else 12
    if not isinstance(split_manifest, dict) or split_manifest.get("selected") != expected_count:
        raise BenchmarkConfigurationError("Pinned DDXPlus subset split count is invalid.")
    if (input_path.name != split_manifest.get("model_input_file")
            or reference_path.name != split_manifest.get("reference_file")
            or input_path.parent.resolve() != manifest_path.parent.resolve()
            or reference_path.parent.resolve() != manifest_path.parent.resolve()
            or config.dataset_sha256 != split_manifest.get("model_input_sha256")
            or config.annotation_sha256 != split_manifest.get("reference_sha256")):
        raise BenchmarkConfigurationError("Prepared DDXPlus file paths or fingerprints do not match the subset manifest.")
    input_rows = _jsonl(input_path, config.dataset_sha256, "DDXPlus model inputs")
    reference_rows = _jsonl(reference_path, config.annotation_sha256, "DDXPlus evaluator references")
    expected_ids = split_manifest.get("selected_case_ids")
    if (not isinstance(expected_ids, list) or len(expected_ids) != expected_count
            or len(set(expected_ids)) != expected_count or {item.get("case_id") for item in input_rows} != set(expected_ids)
            or {item.get("case_id") for item in reference_rows} != set(expected_ids)
            or len(input_rows) != expected_count or len(reference_rows) != expected_count):
        raise BenchmarkConfigurationError("Prepared DDXPlus identities do not match the pinned subset manifest.")
    if {item.get("case_id") for item in input_rows} != {item.get("case_id") for item in reference_rows}:
        raise BenchmarkConfigurationError("DDXPlus model inputs and evaluator references are not aligned.")
    inputs = {item["case_id"]: item.get("intake") for item in input_rows}
    references = {item["case_id"]: item.get("reference") for item in reference_rows}
    rows = []
    for identifier in sorted(expected_ids):
        try:
            intake = PatientIntake.model_validate(inputs[identifier])
        except Exception as exc:
            raise BenchmarkConfigurationError("Prepared DDXPlus model input is not a valid synthetic intake.") from exc
        reference = references[identifier]
        if (not intake.synthetic or not isinstance(reference, dict)
                or not isinstance(reference.get("pathology"), str)
                or not isinstance(reference.get("differential_diagnosis"), list)):
            raise BenchmarkConfigurationError("Prepared DDXPlus evaluator reference is malformed.")
        rows.append({"id": identifier, "source_id": identifier, "split": config.split, "kind": "ddxplus",
                     "patient_case": intake.case_text(), "model_input": intake.model_dump(mode="json"),
                     "reference": reference})
    # Defense in depth: this pinned subset manifest records disjoint selected ID sets.
    other = "validation" if config.split == "train" else "train"
    other_ids = manifest.get("splits", {}).get(other, {}).get("selected_case_ids", [])
    if set(expected_ids) & set(other_ids):
        raise BenchmarkConfigurationError("DDXPlus prepared train and validation identities overlap.")
    return Dataset(config.dataset_version, {
        "subset_manifest": config.subset_manifest_sha256,
        "source_manifest": config.source_manifest_sha256,
        "prepared_inputs": config.dataset_sha256,
        "evaluator_references": config.annotation_sha256,
        **DDXPLUS_SOURCE_SHA256,
    }, tuple(rows))


def _select(dataset: Dataset, config: RunConfig) -> tuple[dict, ...]:
    rows = tuple(row for row in dataset.rows if row["split"] == config.split)
    if len(rows) < config.sample_count:
        raise BenchmarkConfigurationError("sample_count exceeds the pinned split size.")
    return tuple(sorted(dataset.sample(config.split, config.sample_count, config.seed), key=lambda row: row["id"]))


def _prediction_map(payload: Any, selected: tuple[dict, ...]) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("predictions"), dict):
        raise BenchmarkConfigurationError("Predictions must be an object keyed by case identifier.")
    ids = {row["id"] for row in selected}
    predictions = payload["predictions"]
    if predictions.keys() - ids:
        raise BenchmarkConfigurationError("Predictions contain identifiers outside the selected subset.")
    return predictions


def _annotations(payload: Any, selected: tuple[dict, ...], config: RunConfig) -> dict:
    if payload is None:
        return {}
    if (not isinstance(payload, dict) or not isinstance(payload.get("cases"), dict)
            or payload.get("dataset_version") != config.dataset_version
            or payload.get("split") != config.split or payload.get("held_out_accessed") is not False):
        raise BenchmarkConfigurationError(
            "Annotations must declare the matching dataset version and split and held_out_accessed=false."
        )
    ids = {row["id"] for row in selected}
    if payload["cases"].keys() - ids:
        raise BenchmarkConfigurationError("Annotations contain identifiers outside the selected subset.")
    return payload["cases"]


def _score(config: RunConfig, rows: tuple[dict, ...], predictions: dict, annotations: dict) -> dict:
    task = config.task
    if task == "planner_routing":
        reference = {}
        for row in rows:
            value = row["reference"]
            if isinstance(value, dict) and isinstance(value.get("reference"), dict):
                value = value["reference"]
            if not isinstance(value, dict) or not {"required", "acceptable"} <= value.keys():
                return {"available": False, "reason": "explicit required/acceptable routing labels unavailable"}
            reference[row["id"]] = value
        from evaluation.metrics.routing import score_routing
        return {"available": True, **score_routing(reference, predictions)}
    if task == "medical_qa":
        if config.dataset_kind == "medqa":
            return {"available": True, **mcq_metrics(rows, predictions)}
        if config.dataset_kind == "medmcqa":
            return {"available": True, **mcq_metrics(rows, predictions)}
        if config.dataset_kind == "pubmedqa":
            labeled_ids = {row["id"] for row in rows
                           if isinstance(row.get("reference"), dict)
                           and row["reference"].get("label") in {"yes", "no", "maybe"}}
            labeled_predictions = {case_id: value for case_id, value in predictions.items() if case_id in labeled_ids}
            return pubmedqa_decision_metrics(rows, labeled_predictions)
    if task == "specialist_qa":
        # Subjects are exact, versioned source labels. Unmapped records remain visible in the metric output.
        return {"available": True, **medmcqa_specialty_metrics(rows, predictions)}
    if task == "differential_recovery":
        workflow = any(isinstance(item, dict) and "status" in item for item in predictions.values())
        if not workflow:
            return {"available": True, **ddxplus_metrics(rows, predictions)}
        from evaluation.report import score_report

        differential_predictions = {}
        total = len(rows)
        counts = {name: 0 for name in ("complete", "degraded", "failed", "missing", "invalid_status")}
        checked_reports = valid_reports = invalid_reports = 0
        mock_dispatches = 0
        per_case = {}
        for row in rows:
            case_id = row["id"]
            item = predictions.get(case_id)
            if not isinstance(item, dict):
                counts["missing"] += 1
                per_case[case_id] = {"status": "missing", "canonical_report": None, "differential": "missing"}
                continue
            status = item.get("status")
            if status in {"complete", "degraded"}:
                counts[status] += 1
            elif status in {"failed", "failed_upstream", "interrupted"}:
                counts["failed"] += 1
            else:
                counts["invalid_status"] += 1
            execution = item.get("execution") if isinstance(item.get("execution"), dict) else {}
            if type(execution.get("controlled_mock_invocations")) is int:
                mock_dispatches += execution["controlled_mock_invocations"]
            canonical = item.get("report")
            report_result = score_report(canonical) if isinstance(canonical, dict) else None
            if report_result is not None:
                checked_reports += 1
                is_valid = report_result["schema_valid"] and report_result["serialization_valid"]
                valid_reports += bool(is_valid)
                invalid_reports += not bool(is_valid)
            proposed = item.get("differential")
            if report_result and report_result["schema_valid"] and report_result["serialization_valid"]:
                differential_predictions[case_id] = proposed
            elif proposed is not None:
                differential_predictions[case_id] = {"invalid_report": True}
            per_case[case_id] = {"status": status if isinstance(status, str) else "invalid",
                                 "canonical_report": report_result,
                                 "differential": "present" if "differential" in item else "missing",
                                 "execution": execution}
        differential = ddxplus_metrics(rows, differential_predictions)
        differential.update({
            "case_coverage": {"completed_workflow_cases": counts["complete"] + counts["degraded"], "denominator": total},
            "prediction_artifact_coverage": {"cases_with_workflow_artifact": total - counts["missing"],
                                             "denominator": total},
            "workflow_completion_rate": counts["complete"] / total if total else None,
            "workflow_status_counts": counts,
            "canonical_reports_checked": checked_reports,
            "canonical_report_valid_count": valid_reports,
            "canonical_report_invalid_count": invalid_reports,
            "canonical_report_validity": valid_reports / checked_reports if checked_reports else None,
            "unavailable_metric_count": 0,
            "controlled_mock_dispatches": mock_dispatches,
            "genuine_model_invocations": 0,
            "provider_requests": 0,
            "per_case_workflow": per_case,
            "reference_interpretation": "DDXPlus simulator labels; not clinical ground truth or clinical accuracy",
        })
        return {"available": True, **differential}
    if task == "text_retrieval":
        if config.dataset_kind == "pubmedqa" and not annotations:
            return pubmedqa_retrieval_metrics(rows, predictions, k_values=tuple(config.metric_options.get("k_values", (1, 5, 10))))
        from evaluation.retrieval import score_ranking
        k = config.metric_options.get("k", 5)
        per_case, aggregates = {}, {}
        metric_names = ("precision_at_k", "recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k", "judgment_coverage")
        for row in rows:
            identifier = row["id"]
            judgment = annotations.get(identifier)
            proposed = predictions.get(identifier)
            if isinstance(proposed, dict):
                ranked_ids = proposed.get("ranked_ids")
            else:
                ranked_ids = proposed
            grades = judgment.get("grades") if isinstance(judgment, dict) else None
            if not isinstance(ranked_ids, list) or not isinstance(grades, dict):
                per_case[identifier] = {"available": False, "reason": "ranking or explicit relevance grades unavailable"}
                continue
            scored = score_ranking(ranked_ids, grades, k)
            if isinstance(proposed, dict) and isinstance(proposed.get("latency_seconds"), (int, float)):
                scored["retrieval_latency_seconds"] = proposed["latency_seconds"]
            per_case[identifier] = {"available": True, **scored}
            for metric_name in metric_names:
                value = scored.get(metric_name)
                if isinstance(value, (int, float)):
                    aggregates.setdefault(metric_name, []).append(value)
        aggregate = {name: {"mean": sum(values) / len(values) if values else None, "count": len(values)}
                     for name, values in aggregates.items()}
        return {"available": any(item["available"] for item in per_case.values()), "k": k,
                "per_case": per_case, "aggregate": aggregate,
                "latency_source": "only explicit retrieval execution measurements are included"}
    if task == "graph_retrieval":
        from evaluation.graph import precision_recall
        from evaluation.retrieval import citation_validity
        per_case = {}
        for row in rows:
            item = predictions.get(row["id"])
            labels = annotations.get(row["id"])
            if not isinstance(item, dict) or not isinstance(labels, dict):
                per_case[row["id"]] = {"available": False, "reason": "graph prediction or explicit annotations unavailable"}
                continue
            values = {}
            for field in ("node_ids", "edge_ids"):
                expected, proposed = labels.get(field), item.get(field)
                if isinstance(expected, list) and isinstance(proposed, list):
                    precision, recall = precision_recall(proposed, expected)
                    values[field] = {"precision": precision, "recall": recall}
                else:
                    values[field] = None
            values["citation_validity"] = citation_validity(item.get("cited_ids", []), item.get("edge_ids", []))
            values["available"] = any(value is not None for key, value in values.items() if key != "available")
            per_case[row["id"]] = values
        return {"available": any(item["available"] for item in per_case.values()), "per_case": per_case,
                "label": "explicit local graph annotations; graph associations are not diagnosis evidence"}
    if task == "consensus":
        from app.consensus.schemas import ConsensusOutput
        from evaluation.consensus import evaluate
        return _score_structured(rows, predictions, annotations, ConsensusOutput, evaluate)
    if task == "semantic_critic":
        from app.critic.schemas import CriticOutput
        from evaluation.critic import evaluate
        return _score_structured(rows, predictions, annotations, CriticOutput, evaluate)
    if task == "full_workflow":
        from evaluation.report import score_report
        complete = degraded = failed = missing = invalid_status = report_checked = valid_reports = 0
        per_case = {}
        for row in rows:
            item = predictions.get(row["id"])
            if not isinstance(item, dict):
                missing += 1
                per_case[row["id"]] = {"status": "missing", "report": None, "execution": None}
                continue
            status = item.get("status")
            if status in {"complete", "degraded", "failed", "failed_upstream", "interrupted"}:
                complete += status == "complete"
                degraded += status == "degraded"
                failed += status in {"failed", "failed_upstream", "interrupted"}
            else:
                invalid_status += 1
            report = score_report(item["report"]) if isinstance(item.get("report"), dict) else None
            if report is not None:
                report_checked += 1
                valid_reports += bool(report.get("schema_valid") and report.get("serialization_valid"))
            per_case[row["id"]] = {"status": status if isinstance(status, str) else "invalid",
                                    "report": report, "execution": item.get("execution")}
        total = len(rows)
        return {"available": True, "total": total, "complete": complete, "degraded": degraded,
                "failed": failed, "missing": missing, "invalid_status": invalid_status,
                "completion_rate": complete / total if total else None,
                "report_schema_validity": valid_reports / report_checked if report_checked else None,
                "reports_checked": report_checked,
                "per_case": per_case,
                "resource_measurements": "reported only when supplied by the execution artifact; no inferred values"}
    raise BenchmarkConfigurationError("Task scorer is not implemented.")


def _score_structured(rows, predictions, annotations, schema, evaluator) -> dict:
    per_case = {}
    for row in rows:
        case_id = row["id"]
        candidate = predictions.get(case_id)
        labels = annotations.get(case_id)
        reference = labels.get("reference") if isinstance(labels, dict) else None
        if not isinstance(candidate, dict) or (schema.__name__ == "ConsensusOutput" and not isinstance(reference, dict)):
            per_case[case_id] = {"available": False, "reason": "candidate or explicit reference artifact unavailable"}
            continue
        try:
            output = schema.model_validate(candidate)
            reference_output = schema.model_validate(reference) if schema.__name__ == "ConsensusOutput" else None
            measured = evaluator(reference_output, output, labels=labels.get("labels")) if reference_output else evaluator(output, labels.get("labels", {}))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            per_case[case_id] = {"available": False, "reason": "structured artifact validation failed", "error_type": type(exc).__name__}
            continue
        per_case[case_id] = {"available": True, "metrics": measured}
    available = sum(item["available"] for item in per_case.values())
    return {"available": available > 0, "evaluated": available, "total": len(rows), "per_case": per_case}


def _execution_payload(predictions: dict) -> dict:
    return {case_id: item.get("execution") for case_id, item in predictions.items()
            if isinstance(item, dict) and isinstance(item.get("execution"), dict)}


def run(config: RunConfig) -> dict:
    """Score a frozen controlled prediction artifact without making model calls."""
    config.validate()
    dataset = _load_dataset(config)
    rows = _select(dataset, config)
    prediction_payload = _read_json(config.predictions_path, config.predictions_sha256, "predictions")
    predictions = _prediction_map(prediction_payload, rows)
    annotation_payload = None
    if config.annotation_path and config.subset_manifest_path is None:
        annotation_payload = _read_json(config.annotation_path, config.annotation_sha256, "annotations")
    annotations = _annotations(annotation_payload, rows, config)
    metrics = _score(config, rows, predictions, annotations)

    output = config.output_directory
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(output, 0o700)
    if stat.S_IMODE(output.stat().st_mode) != 0o700:
        raise PermissionError("Benchmark output directory must be owner-only.")
    input_rows = [{"case_id": row["id"], "split": row["split"], "kind": row["kind"],
                   "model_input": model_facing_input(row)} for row in rows]
    reference_rows = [{"case_id": row["id"], "reference": row["reference"]} for row in rows]
    input_bytes = b"".join(_canonical(item) + b"\n" for item in input_rows)
    reference_bytes = b"".join(_canonical(item) + b"\n" for item in reference_rows)
    prediction_bytes = json.dumps(prediction_payload, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n"
    annotation_bytes = (json.dumps(annotation_payload, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n"
                        if annotation_payload is not None else b"")
    if _digest_file(config.predictions_path) != config.predictions_sha256:
        raise BenchmarkConfigurationError("Predictions changed while the run was being prepared.")

    source_paths = [Path(__file__), Path(__file__).with_name("datasets.py")]
    metric_sources = {
        "planner_routing": ["evaluation/metrics/routing.py"],
        "text_retrieval": ["evaluation/retrieval.py"],
        "graph_retrieval": ["evaluation/graph.py", "evaluation/retrieval.py"],
        "consensus": ["evaluation/consensus.py"],
        "semantic_critic": ["evaluation/critic.py"],
        "full_workflow": ["evaluation/report.py", "evaluation/baselines/execute.py"],
    }.get(config.task, [])
    source_paths.extend(Path(__file__).resolve().parents[2] / name for name in metric_sources)
    if config.baseline_arm is not None:
        source_paths.append(PROTOCOL_PATH)
    source_hashes = {path.name: _digest_file(path) for path in source_paths}
    workflow_source_hashes = {}
    if config.subset_manifest_path is not None:
        root = Path(__file__).resolve().parents[2]
        workflow_sources = (
            "evaluation/benchmarks/ddxplus.py", "evaluation/benchmarks/ddxplus_controlled.py",
            "evaluation/benchmarks/ddxplus_phase4b.py", "app/main.py", "app/state.py", "app/schemas.py",
            "app/registry.py", "app/planner.py", "app/report/patient.py", "app/report/workflow.py",
            "app/report/assembly.py", "app/report/schemas.py", "app/consensus/aggregate.py",
            "app/consensus/local_wire.py", "app/consensus/schemas.py", "app/consensus/workflow.py",
            "app/critic/claims.py", "app/critic/local_wire.py", "app/critic/schemas.py",
            "app/critic/verification.py", "app/critic/workflow.py",
            "app/specialists/_shared.py", "app/specialists/cardiology.py",
            "app/specialists/gastroenterology.py", "app/specialists/general_medicine.py",
            "app/specialists/neurology.py", "app/specialists/pulmonology.py",
        )
        workflow_source_hashes = {name: _digest_file(root / name) for name in workflow_sources}
    manifest = {
        "schema_version": CONFIG_VERSION, "runner_version": "phase4a-v1",
        "dataset": {"kind": config.dataset_kind, "version": config.dataset_version, "split": config.split,
                    "source_sha256": dataset.hashes},
        "selection": {"algorithm": "datasets.Dataset.sample/random.Random-v1", "seed": config.seed,
                      "sample_count": len(rows), "selected_ids_sha256": sha256(_canonical([row["id"] for row in rows])).hexdigest()},
        "task": config.task, "component": config.component, "model_profile": config.model_profile,
        "execution_mode": "controlled", "model_invocations": 0, "provider_requests": 0,
        "prediction_source_sha256": config.predictions_sha256,
        "predictions_sha256": sha256(prediction_bytes).hexdigest(),
        "annotation_source_sha256": config.annotation_sha256,
        "annotations_sha256": sha256(annotation_bytes).hexdigest() if annotation_bytes else None,
        "model_inputs_sha256": sha256(input_bytes).hexdigest(),
        "evaluator_references_sha256": sha256(reference_bytes).hexdigest(),
        "source_fingerprints": source_hashes,
        "workflow_source_fingerprints": workflow_source_hashes,
        "evidence_configuration": config.evidence_configuration,
        "metric_configuration": config.metric_options,
        "baseline_arm": config.baseline_arm,
        "configuration_sha256": sha256(_canonical({
            "schema_version": CONFIG_VERSION, "dataset_kind": config.dataset_kind,
            "dataset_version": config.dataset_version, "split": config.split,
            "dataset_sha256": config.dataset_sha256, "task": config.task,
            "component": config.component, "model_profile": config.model_profile,
            "execution_mode": config.execution_mode, "seed": config.seed,
            "sample_count": config.sample_count, "predictions_sha256": config.predictions_sha256,
            "annotations_sha256": config.annotation_sha256, "metrics": config.metric_options,
            "evidence": config.evidence_configuration, "baseline_arm": config.baseline_arm,
            "evidence_catalog_sha256": config.evidence_catalog_sha256,
            "condition_catalog_sha256": config.condition_catalog_sha256,
            "subset_manifest_sha256": config.subset_manifest_sha256,
            "source_manifest_sha256": config.source_manifest_sha256,
        })).hexdigest(),
        "held_out_enabled": False,
        "isolation_note": "Separate owner-only files reduce accidental leakage but are not a sealed evaluator or independent custody boundary.",
    }
    results = {"schema_version": CONFIG_VERSION, "task": config.task, "dataset_kind": config.dataset_kind,
               "execution_mode": "controlled", "metrics": metrics, "model_invocations": 0,
               "provider_requests": 0, "execution_measurements": "unavailable unless embedded in actual execution artifacts"}
    summary = _human_summary(config, results, manifest)
    execution_bytes = json.dumps(_execution_payload(predictions), indent=2, sort_keys=True).encode() + b"\n"
    results_bytes = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n"
    summary_bytes = summary.encode("utf-8")
    manifest["export_sha256"] = {
        "execution_measurements": sha256(execution_bytes).hexdigest(),
        "results": sha256(results_bytes).hexdigest(),
        "summary": sha256(summary_bytes).hexdigest(),
    }
    _write_private(output / "model-inputs.jsonl", input_bytes)
    _write_private(output / "evaluator-references.jsonl", reference_bytes)
    _write_private(output / "predictions.json", prediction_bytes)
    if annotation_bytes:
        _write_private(output / "task-annotations.json", annotation_bytes)
    _write_private(output / "execution-measurements.json", execution_bytes)
    _write_private(output / "results.json", results_bytes)
    _write_private(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    _write_private(output / "summary.md", summary_bytes)
    return {"manifest": manifest, "results": results, "output_directory": str(output)}


def _human_summary(config: RunConfig, result: dict, manifest: dict) -> str:
    metric = result["metrics"]
    available = metric.get("available")
    status = "available" if available else "unavailable"
    return (
        "# MedAgentX controlled benchmark result\n\n"
        f"- Runner: `phase4a-v1`\n- Task: `{config.task}`\n- Dataset: `{config.dataset_kind}` `{config.dataset_version}` / `{config.split}`\n"
        f"- Component/profile: `{config.component}` / `{config.model_profile}`\n- Execution mode: controlled fixture\n"
        f"- Selected cases: {manifest['selection']['sample_count']}\n- Metric status: {status}\n"
        f"- Runner model invocations: 0\n- Provider requests: 0\n"
        f"- Controlled mock dispatches recorded: {metric.get('controlled_mock_dispatches', 0)}\n"
        f"- Genuine model performance: not measured\n"
        f"- Held-out data: disabled\n\nMetric payload is in `results.json`; reproduce from `manifest.json` and the separately stored artifacts.\n"
    )


def load_config(path: str | Path) -> RunConfig:
    location = Path(path).resolve()
    try:
        value = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BenchmarkConfigurationError("Could not read benchmark configuration JSON.") from exc
    return RunConfig.from_dict(value, base_directory=location.parent)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        result = run(load_config(args.config))
    except (BenchmarkConfigurationError, GenuineExecutionBlocked, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
