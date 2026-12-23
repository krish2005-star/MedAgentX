"""Explicitly approved paired pilot only. Never enabled by the offline CLI."""

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from app.config import Settings, load_settings
from app.gemini import GeminiTransport, InvocationStopped, ModelResponse, _usage_counts, classify_error
from app.main import load_sample_cases
from app.rag.corpus import DEFAULT_CORPUS
from app.report.demo import GRAPH_DATA, demo_graph
from evaluation.baselines.execute import execute
from evaluation.benchmarks.datasets import load_splits
from evaluation.phase9 import PROTOCOL, digest, options, run_matrix, summarize_result

from evaluation.pilot_quota import (
    MAX_RPM, PILOT_DIRECTORY, PILOT_MODEL, QUOTA_DATABASE, attach_quota, quota_day, quota_snapshot,
)
from evaluation.stage_a import CASE_ID
from evaluation.stage_b_policy import (
    CEILINGS, MAX_REQUESTS, StopPilot, authorize_request,
    file_digest, strict_json, transient_rejection, validate_approval, wire_check,
)

AUTHORIZATION = "I_AUTHORIZE_BILLED_GEMINI_PILOT"


class Ledger:
    def __init__(self, db, maximum, interval, quota, *, clock=monotonic, wall_clock=time, sleeper=sleep,
                 approval=None):
        self.db, self.maximum, self.interval = db, maximum, interval
        self.clock, self.wall_clock, self.sleeper = clock, wall_clock, sleeper
        self.quota = quota
        self.approval = approval
        db.executescript("""
          CREATE TABLE IF NOT EXISTS requests(id INTEGER PRIMARY KEY, job TEXT NOT NULL, stage TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT);
          CREATE TABLE IF NOT EXISTS approval(digest TEXT PRIMARY KEY);
        """)
        if approval is not None:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS request_usage(
                request_id INTEGER PRIMARY KEY REFERENCES requests(id),
                quota_id INTEGER NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('reserved','in_flight','completed','rejected','uncertain')),
                input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
                charge_nanos INTEGER NOT NULL, usage TEXT
              );
              CREATE TABLE IF NOT EXISTS quota.input_reservations(
                request_id INTEGER PRIMARY KEY REFERENCES reservations(id), input_tokens INTEGER NOT NULL
              );
            """)

    def bind(self, frozen, schedule=()):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.db.execute("SELECT digest FROM approval").fetchall()
            ids = {digest([arm, row["id"]]) for arm, row in schedule}
            if previous:
                if previous != [(frozen,)]:
                    raise StopPilot("checkpoint_approval_mismatch")
                if self.approval and ({row[0] for row in self.db.execute("SELECT id FROM jobs")} != ids
                                      or self.db.execute("""
                        SELECT 1 FROM requests r
                        LEFT JOIN jobs j ON j.id=r.job LEFT JOIN request_usage u ON u.request_id=r.id
                        WHERE j.id IS NULL OR u.request_id IS NULL OR j.status='pending'
                        LIMIT 1
                    """).fetchone()):
                    raise StopPilot("checkpoint_schedule_mismatch")
                return
            if self.db.execute("SELECT 1 FROM jobs UNION ALL SELECT 1 FROM requests LIMIT 1").fetchone():
                raise StopPilot("unbound_checkpoint")
            if self.approval:
                if not self.db.execute("INSERT OR IGNORE INTO quota.stage_claims VALUES ('B')").rowcount:
                    raise StopPilot("stage_b_already_claimed")
                self.db.executemany("INSERT INTO jobs VALUES (?, 'pending', NULL)", [(job,) for job in sorted(ids)])
            self.db.execute("INSERT INTO approval VALUES (?)", (frozen,))

    def check_daily_budget(self, timestamp, required):
        today = quota_day(timestamp)
        if self.quota["date_pacific"] != today:
            raise RuntimeError("Project quota confirmation expired at midnight Pacific.")
        reserved = self.db.execute(
            "SELECT count(*) FROM quota.reservations WHERE date_pacific=?", (today,)
        ).fetchone()[0]
        if self.quota["project_requests_used"] + reserved + required > self.quota["rpd"]:
            raise RuntimeError("Remaining project quota cannot cover the requested budget.")
        return today

    def claim(self, job, ceiling, *, stage_a=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM jobs WHERE status IN ('running', 'stopped')").fetchone():
                raise RuntimeError("Pilot halted or in-flight. Reconcile the checkpoint before any continuation.")
            existing = self.db.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()
            if existing and existing[0] == "recorded":
                return False
            if self.approval and existing != ("pending",):
                raise StopPilot("checkpoint_job_mismatch")
            if self.db.execute("SELECT count(*) FROM requests").fetchone()[0] + ceiling > self.maximum:
                if self.approval:
                    raise StopPilot("job_request_headroom")
                raise RuntimeError("Remaining budget cannot cover this case.")
            try:
                self.check_daily_budget(self.wall_clock(), ceiling)
            except RuntimeError:
                if self.approval:
                    raise StopPilot("job_quota_headroom") from None
                raise
            if stage_a and not self.db.execute(
                "INSERT OR IGNORE INTO quota.stage_claims(stage) VALUES ('A')"
            ).rowcount:
                raise RuntimeError("Stage A already has a checkpoint in this project's quota ledger.")
            if stage_a and self.db.execute("SELECT 1 FROM quota.stage_claims WHERE stage='B'").fetchone():
                raise StopPilot("stage_b_quota_already_claimed")
            if existing:
                self.db.execute("UPDATE jobs SET status='running' WHERE id=?", (job,))
            else:
                self.db.execute("INSERT INTO jobs VALUES (?, 'running', NULL)", (job,))
        return True

    def stop(self, job, arm, case_id, reason, *, previous="running"):
        record = {"case_id": case_id, "arm": arm, "workflow_status": "stopped", "reason": reason}
        with self.db:
            self.db.execute("UPDATE jobs SET status='stopped',payload=? WHERE id=? AND status=?",
                            (json.dumps(record), job, previous))

    def reserve(self, job, stage, ceiling, deadline, tokens=None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT count(*) FROM requests WHERE job=?", (job,)).fetchone()[0] >= ceiling:
                raise RuntimeError("Case request budget reached.")
            if self.db.execute("SELECT count(*) FROM requests").fetchone()[0] >= self.maximum:
                raise RuntimeError("Experiment request budget reached.")
            now = self.wall_clock()
            today = self.check_daily_budget(now, 1)
            previous = self.db.execute("SELECT max(reserved_at) FROM quota.reservations").fetchone()[0]
            delay = 0 if previous is None else max(0, previous + self.interval - now)
            if deadline - self.clock() - delay < .001:
                raise TimeoutError("Provider pacing exceeds the request allowance.")
            if delay:
                return delay, None
            debit = self.check_tokens(job, now, tokens) if tokens is not None else None
            request_id = self.db.execute("INSERT INTO requests(job,stage) VALUES (?,?)", (job, stage)).lastrowid
            quota_id = self.db.execute("INSERT INTO quota.reservations(date_pacific,reserved_at) VALUES (?,?)",
                                       (today, now)).lastrowid
            if debit is not None:
                self.db.execute("INSERT INTO request_usage VALUES (?, ?, 'reserved', ?, ?, ?, NULL)",
                                (request_id, quota_id, *tokens, debit))
                self.db.execute("INSERT INTO quota.input_reservations VALUES (?, ?)", (quota_id, tokens[0]))
        return 0, request_id

    def check_tokens(self, job, now, tokens):
        limits = self.approval.limits
        incoming, outgoing = tokens
        debit = incoming * limits.input_rate_nanos + outgoing * limits.output_rate_nanos
        so_far = self.db.execute("""
            SELECT coalesce(sum(input_tokens),0), coalesce(sum(output_tokens),0)
            FROM request_usage JOIN requests ON requests.id=request_usage.request_id WHERE requests.job=?
        """, (job,)).fetchone()
        if so_far[0] + incoming > limits.workflow_input or so_far[1] + outgoing > limits.workflow_output:
            raise StopPilot("workflow_token_budget")
        used, spent = self.db.execute("""
            SELECT coalesce(sum(input_tokens + output_tokens),0), coalesce(sum(charge_nanos),0)
            FROM request_usage
        """).fetchone()
        if used + incoming + outgoing > limits.experiment_tokens:
            raise StopPilot("experiment_token_budget")
        if spent + debit > limits.spending_nanos:
            raise StopPilot("spending_budget")
        rolling = self.db.execute("""
            SELECT coalesce(sum(input_tokens),0)
            FROM quota.input_reservations JOIN quota.reservations ON reservations.id=input_reservations.request_id
            WHERE reserved_at > ?
        """, (now - 60,)).fetchone()[0]
        if rolling + incoming > limits.input_tpm:
            raise StopPilot("project_input_tpm")
        return debit

    def transition(self, request_id, previous, state, usage=None, actual=None):
        with self.db:
            changed = self.db.execute("UPDATE request_usage SET status=?,usage=? WHERE request_id=? AND status=?",
                                      (state, json.dumps(usage), request_id, previous))
            if changed.rowcount != 1:
                raise StopPilot("request_transition_mismatch")
            if actual is not None:
                incoming, outgoing = actual
                limits = self.approval.limits
                charge = incoming * limits.input_rate_nanos + outgoing * limits.output_rate_nanos
                self.db.execute("UPDATE request_usage SET input_tokens=?,output_tokens=?,charge_nanos=? WHERE request_id=?",
                                (incoming, outgoing, charge, request_id))

    def mark_dispatched(self, request_id, tokens):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            (quota_id,) = self.db.execute("SELECT quota_id FROM request_usage WHERE request_id=?",
                                          (request_id,)).fetchone()
            now = self.wall_clock()
            today = self.check_daily_budget(now, 0)
            current = self.db.execute("SELECT date_pacific FROM quota.reservations WHERE id=?",
                                      (quota_id,)).fetchone()
            if current != (today,):
                raise StopPilot("quota_reservation_date")
            recent, unknown, last = self.db.execute("""
                SELECT coalesce(sum(t.input_tokens),0), count(*)-count(t.input_tokens), max(r.reserved_at)
                FROM quota.reservations r LEFT JOIN quota.input_reservations t ON r.id=t.request_id
                WHERE r.id<>? AND r.reserved_at > ?
            """, (quota_id, now - 60)).fetchone()
            if unknown or recent + tokens[0] > self.approval.limits.input_tpm:
                raise StopPilot("project_input_tpm")
            if last is not None and now < last + self.interval:
                raise StopPilot("project_request_pacing")
            self.db.execute("UPDATE quota.reservations SET reserved_at=? WHERE id=?", (now, quota_id))
            if self.db.execute("UPDATE request_usage SET status='in_flight' WHERE request_id=? AND status='reserved'",
                               (request_id,)).rowcount != 1:
                raise StopPilot("request_transition_mismatch")

    def guarded_dispatch(self, request, request_id, tokens, transport, deadline):
        incoming, outgoing = tokens
        wire_sent = False

        def guard(http_request):
            nonlocal wire_sent
            if wire_sent:
                raise StopPilot("duplicate_wire_attempt")
            if self.clock() >= deadline:
                raise StopPilot("deadline")
            wire_check(http_request, request, incoming, outgoing, self.approval.limits)
            self.mark_dispatched(request_id, tokens)
            wire_sent = True

        request = replace(request, wire_guard=guard, max_output_tokens=outgoing)
        try:
            response = transport(request)
        except Exception as exc:
            if not wire_sent:
                self.transition(request_id, "reserved", "rejected")
                if isinstance(exc, InvocationStopped):
                    raise
                raise StopPilot("transport_pre_dispatch_failure") from None
            if transient_rejection(exc):
                self.transition(request_id, "in_flight", "rejected")
                rejects = self.db.execute("""
                    SELECT count(*) FROM request_usage JOIN requests ON requests.id=request_usage.request_id
                    WHERE job=? AND stage=? AND status='rejected'
                """, (request.scope, request.stage)).fetchone()[0]
                if rejects < 2:
                    raise
                raise StopPilot("repeated_provider_rejection") from None
            failure = classify_error(exc)
            if failure.http_status in (400, 401, 403, 404, 429):
                self.transition(request_id, "in_flight", "rejected")
                raise StopPilot(failure.code) from None
            self.transition(request_id, "in_flight", "uncertain")
            if isinstance(exc, InvocationStopped):
                raise
            raise StopPilot("uncertain_provider_outcome") from None
        if not wire_sent:
            raise StopPilot("transport_bypassed_wire_guard")
        if not isinstance(response, ModelResponse):
            self.transition(request_id, "in_flight", "uncertain")
            raise StopPilot("invalid_provider_envelope")
        usage = _usage_counts(response.usage) or {}
        used_in, used_out, total = (usage.get(name) for name in ("input_tokens", "output_tokens", "total_tokens"))
        if (max(used_in or 0, usage.get("cached_input_tokens") or 0) > incoming
                or max(used_out or 0, usage.get("reasoning_tokens") or 0) > outgoing
                or (total or 0) > incoming + outgoing):
            self.transition(request_id, "in_flight", "uncertain", usage)
            raise StopPilot("usage_exceeded_reservation")
        known = used_in is not None and used_out is not None and total == used_in + used_out
        if known and ((usage.get("reasoning_tokens") or 0) > used_out or (usage.get("cached_input_tokens") or 0) > used_in):
            known = False
        self.transition(request_id, "in_flight", "completed", usage, (used_in, used_out) if known else None)
        if response.revision not in self.approval.approved_revisions:
            raise StopPilot("unapproved_model_revision")
        if len(json.dumps(response.payload, ensure_ascii=True).encode()) > 65_536:
            raise StopPilot("oversized_provider_payload")
        return response

    def wrap(self, job, ceiling, transport):
        def invoke(request):
            deadline = self.clock() + request.timeout
            tokens = authorize_request(self.approval, request, job) if self.approval is not None else None
            try:
                delay, request_id = self.reserve(job, request.stage, ceiling, deadline, tokens)
                while delay:
                    self.sleeper(delay)
                    delay, request_id = self.reserve(job, request.stage, ceiling, deadline, tokens)
            except (RuntimeError, TimeoutError, sqlite3.Error) as exc:
                if tokens is None or isinstance(exc, StopPilot):
                    raise
                reason = "deadline" if isinstance(exc, TimeoutError) else "request_or_quota_reservation"
                raise StopPilot(reason) from None
            timeout = int((deadline - self.clock()) * 1000) / 1000
            if timeout < .001:
                if tokens is not None:
                    self.transition(request_id, "reserved", "rejected")
                    raise StopPilot("deadline")
                raise TimeoutError("Provider allowance exhausted before dispatch.")
            request = replace(request, timeout=timeout)
            if tokens is not None:
                return self.guarded_dispatch(request, request_id, tokens, transport, deadline)
            return transport(request)
        return invoke


def run(approval_path, payload_path, database, *, quota_database=QUOTA_DATABASE):
    if os.environ.get("MEDAGENTX_LIVE_PILOT_AUTHORIZATION") != AUTHORIZATION:
        raise RuntimeError("Live pilot authorization is absent.")
    raw_approval = approval_path.read_bytes()
    approval = strict_json(raw_approval)
    if not isinstance(approval, dict):
        raise StopPilot("invalid_approval")
    if approval.get("kind") == "stage-b-v1":
        if (os.environ.get("MEDAGENTX_STAGE_B_APPROVAL_SHA256") != file_digest(raw_approval)
                or database.resolve() != PILOT_DIRECTORY / "stage-b" / "ledger.sqlite"
                or database.is_symlink() or quota_database != QUOTA_DATABASE or quota_database.is_symlink()):
            raise StopPilot("stage_b_approval_or_checkpoint_path")
        manifest = run_matrix(Path("."), dry_run=True)["manifest"]
        paired, schedule = validate_approval(approval, payload_path.read_bytes(), manifest)
        configured = load_settings()
        if (configured.api_key is None or configured.planner_model != paired.model
                or configured.model_for("GeneralMedicine") != paired.model):
            raise StopPilot("runtime_settings_mismatch")
        transport = GeminiTransport(configured.api_key, guarded=True)
        try:
            return run_paired(paired, schedule, database, quota_database, transport, live=True,
                              api_key=configured.api_key, live_approval_bytes=raw_approval)
        finally:
            transport.close()
    if approval.get("stage") != "A":
        raise StopPilot("unrecognized_pilot_approval")
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in
              (DEFAULT_CORPUS, *sorted(GRAPH_DATA.glob("primekg-development-*")))}
    if approval.get("assets") != hashes or approval.get("purpose") != "approved_synthetic_development_pilot":
        raise ValueError("Frozen development assets and approval purpose are required.")
    protocol = json.loads(PROTOCOL.read_text())
    if approval.get("protocol_sha256") != digest(protocol) or approval.get("data_permission") != "synthetic_external_processing_approved":
        raise ValueError("The approved draft protocol hash does not match.")
    if approval.get("source_sha256") != digest(run_matrix(Path("."), dry_run=True)["manifest"]["source_sha256"]):
        raise ValueError("Approved source fingerprint does not match.")
    arms = approval.get("arms")
    if arms not in (["B1"], ["B1", "B8"]):
        raise ValueError("Approve single-arm connectivity or the paired pilot.")
    count, maximum, rpm = (approval[key] for key in ("cases", "max_requests", "rpm"))
    if any(type(value) is not int for value in (count, maximum, rpm)) or not (
        1 <= count <= (1 if arms == ["B1"] else 20) and 1 <= maximum <= sum(CEILINGS[arm] for arm in arms)*count and 1 <= rpm <= MAX_RPM
    ):
        raise ValueError("Invalid approved pilot limits.")
    quota = approval["quota"]
    if not isinstance(quota, dict) or quota != quota_snapshot(quota.get("project_requests_used"), maximum):
        raise ValueError("A current project quota confirmation is required.")
    if approval.get("model") != PILOT_MODEL:
        raise ValueError("All pilot arms require the same frozen research model.")
    dataset = load_splits({"pilot": payload_path}, version=approval["dataset_version"],
                          expected_hashes={"pilot": approval["dataset_sha256"]}, kind="vignette")
    cases = dataset.sample("pilot", count, approval["seed"])
    bundled = {row["id"]: row["patient_case"] for row in load_sample_cases()}
    if (arms != ["B1"] or count != 1 or cases[0]["id"] != CASE_ID
            or approval.get("project_preflight_confirmed") is not True
            or len(dataset.rows) != 1 or bundled.get(cases[0]["id"]) != cases[0]["patient_case"]):
        raise ValueError("Stage A requires the approved model, project preflight and one exact bundled case.")
    configured = load_settings()
    model = approval["model"]
    if configured.planner_model != model or configured.model_for("GeneralMedicine") != model:
        raise ValueError("Runtime model differs from the approved model.")
    settings = Settings(planner_model=model, api_key=configured.api_key, max_attempts=3,
                        request_timeout=approval["timeout_seconds"], run_budget=approval["run_budget_seconds"])
    if settings.api_key is None:
        raise ValueError("A local Gemini credential is required.")
    if any(options(protocol["arms"][arm], None)["retrieval"] is not None for arm in arms):
        raise StopPilot("legacy_evidence_requires_external_processing_review")
    transport = GeminiTransport(settings.api_key)
    schedule = [(key,row) for row in cases for key in arms]
    random.Random(approval["seed"]).shuffle(schedule)
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    database.touch(mode=0o600, exist_ok=True)
    try:
        with closing(sqlite3.connect(database)) as db, TemporaryDirectory() as scratch:
            attach_quota(db, quota_database)
            ledger = Ledger(db, maximum, 60/rpm, quota)
            frozen = digest(approval)
            with db:
                db.execute("BEGIN IMMEDIATE")
                previous = db.execute("SELECT digest FROM approval").fetchone()
                if previous and previous[0] != frozen:
                    raise ValueError("Approval does not match the checkpoint.")
                if not previous:
                    db.execute("INSERT INTO approval VALUES (?)", (frozen,))
            graph = demo_graph(Path(scratch)/"pilot.sqlite")
            for arm, case in schedule:
                job = digest([arm, case["id"]])
                if not ledger.claim(job, CEILINGS[arm], stage_a=True):
                    continue
                result = execute(case["patient_case"], case_id=job, settings=settings, live=True,
                                 invoker=ledger.wrap(job, CEILINGS[arm], transport), **options(protocol["arms"][arm], graph))
                record = summarize_result(result, live=True)
                metadata = result["metadata"]
                retrieval = metadata.get("retrieval", {}).get("specialists", {}).get("GeneralMedicine", {})
                record.update(arm=arm, approved_case_hash=digest(case["id"]), experiment_id=frozen,
                              started_at_utc=metadata["started_at_utc"], quota_policy=quota, rpm=rpm, retrieval_status=retrieval.get("status"),
                              evidence_identifier_status=retrieval.get("citation_status"),
                              retrieved_evidence_count=len(retrieval.get("retrieved_evidence_ids", [])),
                              report_validation_status=result["report"].validation_status,
                              provider_attempts=[{key: attempt.get(key) for key in (
                                  "reason", "http_status", "provider_reason", "transport_reason",
                                  "latency_seconds", "model_revision", "usage")}
                                  for value in metadata["stages"].values() for attempt in value.get("attempts", [])])
                record["case_id"] = case["id"]
                actual = db.execute("SELECT count(*) FROM requests WHERE job=?", (job,)).fetchone()[0]
                record["provider_requests"] = actual
                record["report"] = result["report"].model_dump(mode="json")
                stopped = record["workflow_status"] != "complete" or record["report_status"] != "complete" or any(
                    stage["reason"] in {"quota_exhausted", "authentication", "permission", "rate_limit", "internal_error"}
                    for stage in record["stage_metrics"].values()
                )
                if (record["retrieval_status"] != "available" or
                                record["evidence_identifier_status"] not in ("valid_ids", "no_citations") or
                                record["retrieved_evidence_count"] == 0 or actual == 0):
                    stopped = True
                with db:
                    db.execute("UPDATE jobs SET status=?, payload=? WHERE id=?",
                               ("stopped" if stopped else "recorded", json.dumps(record), job))
                if stopped:
                    raise RuntimeError("Pilot stopped on an unsuccessful or unsafe execution state.")
    finally:
        transport.close()


def run_paired(approval, schedule, database, quota_database, transport, *, live=False, api_key=None,
               ledger_options=None, live_approval_bytes=None):
    """Run the paired path with the same guarded invoker for mock and live transport."""
    # Bind source/data again at the execution entry so callers cannot inject a
    # different schedule between preflight and use.
    from evaluation.stage_b_policy import bundled_payload

    _, payload = bundled_payload()
    current = run_matrix(Path("."), dry_run=True)["manifest"]
    _, expected = validate_approval(approval.model_dump(), payload, current)
    if schedule != expected:
        raise StopPilot("unapproved_schedule")
    if live:
        if (live_approval_bytes is None
                or os.environ.get("MEDAGENTX_LIVE_PILOT_AUTHORIZATION") != AUTHORIZATION
                or os.environ.get("MEDAGENTX_STAGE_B_APPROVAL_SHA256") != file_digest(live_approval_bytes)
                or strict_json(live_approval_bytes) != approval.model_dump()
                or database.resolve() != PILOT_DIRECTORY / "stage-b" / "ledger.sqlite"
                or quota_database != QUOTA_DATABASE or ledger_options is not None
                or not isinstance(transport, GeminiTransport) or not transport.guarded or api_key is None):
            raise StopPilot("unapproved_transport_or_live_approval")
        if any(options(strict_json(PROTOCOL.read_bytes())["arms"][arm], None)["retrieval"] is not None
               for arm, _ in schedule):
            raise StopPilot("legacy_evidence_requires_external_processing_review")
    elif (isinstance(transport, GeminiTransport)
          or any(path.resolve().is_relative_to(PILOT_DIRECTORY) for path in (database, quota_database))):
        raise StopPilot("offline_transport_or_quota")
    protocol_content = PROTOCOL.read_bytes()
    protocol = strict_json(protocol_content)
    if digest(protocol) != approval.protocol_sha256:
        raise StopPilot("protocol_changed")
    settings = Settings(planner_model=approval.model, api_key=api_key, max_attempts=3,
                        request_timeout=60, run_budget=180)
    for path in (database, quota_database):
        if path.is_symlink():
            raise StopPilot("invalid_checkpoint_path")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        if path.stat().st_mode & 0o077:
            raise StopPilot("checkpoint_permissions")
    with closing(sqlite3.connect(database)) as db, TemporaryDirectory() as temp:
        db.execute("PRAGMA foreign_keys=ON")
        # ATTACH with rollback journals permits atomic reservation across both
        # files. WAL does not provide this cross-database crash guarantee.
        attach_quota(db, quota_database)
        for schema in ("main", "quota"):
            if (db.execute(f"PRAGMA {schema}.integrity_check").fetchall() != [("ok",)]
                    or db.execute(f"PRAGMA {schema}.journal_mode").fetchone() != ("delete",)):
                raise StopPilot("checkpoint_integrity")
            db.execute(f"PRAGMA {schema}.synchronous=FULL")
        ledger = Ledger(db, MAX_REQUESTS, 60/approval.rpm, approval.quota, approval=approval,
                        **(ledger_options or {}))
        scratch = Path(temp)
        paths = (DEFAULT_CORPUS, *sorted(GRAPH_DATA.glob("primekg-development-*")))
        snapshots = {path.name: path.read_bytes() for path in paths}
        if {name: file_digest(raw) for name, raw in snapshots.items()} != approval.assets:
            raise StopPilot("unapproved_evidence")
        for name, raw in snapshots.items():
            (scratch/name).write_bytes(raw)
        graph = demo_graph(scratch/"pilot.sqlite", scratch)
        ledger.bind(digest(approval.model_dump()), schedule)
        for arm, case in schedule:
            job = digest([arm, case["id"]])
            try:
                if not ledger.claim(job, CEILINGS[arm]):
                    continue
            except StopPilot as exc:
                if str(exc) in ("job_request_headroom", "job_quota_headroom"):
                    ledger.stop(job, arm, case["id"], str(exc), previous="pending")
                raise
            try:
                config = options(protocol["arms"][arm], graph)
                config["retrieval"] = replace(config["retrieval"], corpus_path=scratch/DEFAULT_CORPUS.name)
                result = execute(case["patient_case"].strip(), case_id=job, settings=settings, live=live,
                                 invoker=ledger.wrap(job, CEILINGS[arm], transport), strict_responses=True, **config)
                record = summarize_result(result, live=live)
                report = result["report"]
                record.update(case_id=case["id"], arm=arm, report_validation_status=report.validation_status)
                record["specialist_evidence"] = {
                    participant.specialist: participant.evidence_status for participant in report.specialists
                }
                record["guarded_reservations"] = db.execute("SELECT count(*) FROM requests WHERE job=?", (job,)).fetchone()[0]
                record["provider_requests"] = record["guarded_reservations"] if live else 0
                if (record["workflow_status"] != "complete" or record["report_status"] != "complete"
                        or report.validation_status != "passed"):
                    reason = next((value["reason"] for value in record["stage_metrics"].values()
                                   if value["status"] == "failed" and value["reason"]), "incomplete_workflow")
                    raise StopPilot(reason)
                with db:
                    db.execute("UPDATE jobs SET status='recorded', payload=? WHERE id=?", (json.dumps(record), job))
            except Exception as exc:
                reason = str(exc) if isinstance(exc, InvocationStopped) else (
                    "deadline" if isinstance(exc, TimeoutError) else "workflow_interrupted"
                )
                ledger.stop(job, arm, case["id"], reason)
                raise StopPilot(reason) from None
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs ORDER BY id")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-live", action="store_true", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.approval, args.dataset, args.checkpoint)
    except (ValueError, RuntimeError, OSError, KeyError, sqlite3.Error, OverflowError):
        parser.exit(1, "Pilot stopped. Review authorization, manifest, budget and sanitized checkpoint status.\n")


if __name__ == "__main__":
    main()
