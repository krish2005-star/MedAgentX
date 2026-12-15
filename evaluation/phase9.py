"""Offline-only Phase 9 fixture matrix. This module cannot invoke a live provider."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3
from statistics import median, mean, stdev
from tempfile import TemporaryDirectory

from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.main import load_sample_cases
from evaluation.baselines.execute import PANEL, FIXED_SIZE, execute
from app.rag.context import RetrievalConfig
from app.rag.corpus import DEFAULT_CORPUS
from app.report.demo import GRAPH_DATA, SYNTHETIC_ROUTES, demo_graph, _fixture

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "evaluation/configs/draft_protocol.json"
ARMS = ("B0", "B1", "B2", "B2m", "B3", "B4", "B5", "B6", "B7", "B8")
ADAPTIVE = ARMS[4:]


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def load_cases(rows):
    """Validate existing synthetic fixture rows without inventing reference outcomes."""
    cases = {}
    texts = set()
    for row in rows:
        identifier, text = row.get("id"), row.get("patient_case")
        if not isinstance(identifier, str) or identifier not in SYNTHETIC_ROUTES or identifier in cases:
            raise ValueError("Invalid or duplicate bundled case identifier.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing fixture text.")
        normalized = " ".join(text.casefold().split())
        if normalized in texts:
            raise ValueError("Duplicate fixture input.")
        texts.add(normalized)
        cases[identifier] = row
    if set(cases) != SYNTHETIC_ROUTES.keys():
        raise ValueError("The fixture set must contain all three bundled cases.")
    return cases


def describe(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "mean": None, "median": None, "sd": None, "p95": None}
    return {"n": len(ordered), "mean": mean(ordered), "median": median(ordered),
            "sd": stdev(ordered) if len(ordered) > 1 else None,
            "p95": ordered[(95*len(ordered)+99)//100-1]}


def paired_bootstrap(left, right, *, seed, draws=2000):
    """Percentile interval over paired case-level means, with complete pairs required."""
    if left.keys() != right.keys() or len(left) < 2 or draws < 2:
        raise ValueError("At least two matched case-level observations are required.")
    effects = [left[key]-right[key] for key in sorted(left)]
    rng = random.Random(seed)
    estimates = sorted(mean(rng.choices(effects, k=len(effects))) for _ in range(draws))
    return {"n": len(effects), "mean_difference": mean(effects),
            "lower_95": estimates[int(.025*(draws-1))], "upper_95": estimates[int(.975*(draws-1))],
            "seed": seed, "draws": draws}


def options(arm, graph):
    retrieval = arm["retrieval"]

    retrieval_config = None

    if retrieval in ("text", "hybrid"):
        retrieval_config = RetrievalConfig(
            mode=retrieval,
            all_specialties=arm["routing"] == "single",
        )

    consensus = {
        "consensus": "adaptive",
        "single": "disabled",
        "deterministic_merge": "deterministic",
    }[arm["aggregation"]]

    iterations = arm["max_revision_iterations"]

    mode = (
        "refine" if iterations
        else "cove" if arm["verify_claims"]
        else "disabled"
    )

    return {
        "routing": arm["routing"],
        "retrieval": retrieval_config,
        "knowledge_graph": graph if retrieval == "hybrid" else None,
        "consensus": ConsensusConfig(mode=consensus),
        "critic": CriticConfig(
            mode=mode,
            max_iterations=iterations,
            max_provider_attempts=2 + 2 * iterations if iterations else 4,
        ),
    }


def observation(identifier, case, parameters):
    routing = parameters["routing"]
    roles = {"single": ("GeneralMedicine",), "fixed_all": PANEL, "fixed_size": PANEL[:FIXED_SIZE],
             "adaptive": SYNTHETIC_ROUTES[identifier]}[routing]
    result = execute(case["patient_case"], case_id=identifier,
                     invoker=lambda request: _fixture(request, "full", roles), **parameters)
    return summarize_result(result)


def summarize_result(result, *, live=False):
    report, metadata = result["report"], result["metadata"]
    return {"workflow_status": metadata["status"], "report_status": report.status,
            "report_sha256": report.content_sha256, "selected_roles": report.planner.selected_specialists if report.planner else [],
            "stage_metrics": {key: {k: value.get(k) for k in (
                "status", "reason", "latency_seconds", "attempt_count", "retry_count", "prompt_sha256", "schema_sha256")} | {"observed_model_revisions": sorted({attempt["model_revision"] for attempt in value.get("attempts", []) if attempt.get("model_revision")})}
                for key,value in metadata["stages"].items()},
            "latency_seconds": metadata["latency_seconds"], "attempts": metadata["attempt_count"],
            "retries": metadata["retry_count"], "token_usage": metadata["usage"], "usage_coverage": metadata["usage_coverage"],
            "cost": None, "provider_requests": None if live else 0, "execution_mode": metadata["mode"], "model_settings": report.reproducibility.model_settings,
            "artifacts": report.reproducibility.artifacts, "evidence_records": len(report.evidence),
            "retrieval_mode": (metadata.get("retrieval") or {}).get("mode")}


def run_matrix(output, *, dry_run=False, seed=321118, arms=ARMS, runner=observation):
    protocol = json.loads(PROTOCOL.read_text())
    cases = load_cases(load_sample_cases())
    if not arms or len(arms) != len(set(arms)) or not set(arms) <= set(ARMS):
        raise ValueError("Choose unique draft protocol arms.")
    inputs = [DEFAULT_CORPUS, *sorted(GRAPH_DATA.glob("primekg-development-*"))]
    source_paths = [*sorted((ROOT/"evaluation").rglob("*.py")), *sorted((ROOT/"app").rglob("*.py"))]
    manifest = {"kind": "software_fixture", "split": "bundled_development", "seed": seed,
                "protocol_version": protocol["protocol_version"], "retrieval_semantics": protocol["retrieval_semantics"],
                "protocol_sha256": digest(protocol), "dataset_sha256": digest(cases),
                "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs},
                "source_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in source_paths},
                "arms": {key: protocol["arms"][key] for key in arms}, "provider_requests": 0}
    experiment = digest(manifest)
    schedule = [(arm, case) for arm in arms for case in sorted(cases)]
    random.Random(seed).shuffle(schedule)
    if dry_run:
        return {"experiment_id": experiment, "manifest": manifest, "schedule": schedule}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="medagentx-phase9-") as temp, closing(sqlite3.connect(output/"observations.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (experiment TEXT, arm TEXT, case_id TEXT, payload TEXT, PRIMARY KEY (experiment, arm, case_id))")
        graph = demo_graph(Path(temp)/"development.sqlite")
        for arm, identifier in schedule:
            with db:
                # Serialize competing writers through fixture execution and insertion.
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM results WHERE experiment=? AND arm=? AND case_id=?",
                              (experiment, arm, identifier)).fetchone():
                    continue
                record = runner(identifier, cases[identifier], options(protocol["arms"][arm], graph))
                db.execute("INSERT INTO results VALUES (?, ?, ?, ?)", (experiment, arm, identifier, canonical(record)))
        rows = [{"arm": arm, "case_id": case, **json.loads(payload)} for arm,case,payload in db.execute(
            "SELECT arm, case_id, payload FROM results WHERE experiment=? ORDER BY arm, case_id", (experiment,))]
    summary = {arm: {"latency_seconds": describe([r["latency_seconds"] for r in rows if r["arm"]==arm]),
                     "statuses": [r["report_status"] for r in rows if r["arm"]==arm]} for arm in arms}
    payload = {"experiment_id": experiment, "manifest": manifest, "observations": rows, "summary": summary}
    (output/f"{experiment}.json").write_text(json.dumps(payload, indent=2)+"\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".medagentx/phase9"))
    parser.add_argument("--seed", type=int, default=321118)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    result = run_matrix(args.output, dry_run=args.dry_run, seed=args.seed, arms=tuple(args.arms))
    print(json.dumps({key: value for key,value in result.items() if key != "observations"}, indent=2))


if __name__ == "__main__":
    main()
