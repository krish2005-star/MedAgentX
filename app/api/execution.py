"""Single-process bounded scheduling and retention for synchronous workflows."""

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Condition, Thread
from time import monotonic
from typing import Callable
from uuid import UUID, uuid4

from app.report.schemas import ClinicalReport
from app.report.patient import PatientIntake, patient_report

from .errors import ApiProblem, record_event, unknown_run
from .schemas import Capacity, Limits, RunStatus
from .workflow import Submission, WorkflowResult


@dataclass
class _Record:
    status: RunStatus
    request_id: UUID
    submitted: float
    report: ClinicalReport | None = field(default=None, repr=False)
    intake: PatientIntake | None = field(default=None, repr=False)
    patient_notice: str | None = None
    patient_context: tuple[list[str], dict[str, str]] | None = field(default=None, repr=False)
    on_finish: Callable | None = field(default=None, repr=False)


class ExecutionManager:
    def __init__(self, limits: Limits, execute: Callable[[UUID, Submission], WorkflowResult], *, clock=monotonic):
        self.limits = limits
        self.execute = execute
        self.clock = clock
        self._condition = Condition()
        self._pending: OrderedDict[UUID, Submission] = OrderedDict()
        self._records: dict[UUID, _Record] = {}
        self._finished: OrderedDict[UUID, float] = OrderedDict()
        self._running = 0
        self._accepting = True
        self._workers = [
            Thread(target=self._work, name=f"medagentx-worker-{index + 1}")
            for index in range(limits.max_concurrent_runs)
        ]
        for worker in self._workers:
            worker.start()

    @property
    def accepting(self):
        with self._condition:
            return self._accepting

    def _prune(self):
        now = self.clock()
        while self._finished:
            run_id, expires = next(iter(self._finished.items()))
            if now < expires and len(self._finished) <= self.limits.max_retained_runs:
                break
            del self._finished[run_id]
            del self._records[run_id]

    def _capacity(self):
        return Capacity(running=self._running, queued=len(self._pending), retained=len(self._finished))

    def submit(self, submission: Submission, request_id: UUID, *, on_finish=None) -> RunStatus:
        with self._condition:
            self._prune()
            if not self._accepting:
                raise ApiProblem(503, "execution_unavailable", "The execution workers are stopping.")
            if self._running + len(self._pending) >= self.limits.max_concurrent_runs + self.limits.max_queued_runs:
                raise ApiProblem(429, "queue_full", "All execution slots and waiting positions are occupied.", retry_after=1)
            run_id = uuid4()
            status = RunStatus(
                run_id=run_id, execution_mode=submission.mode, configuration=submission.options, state="queued",
                submitted_at=datetime.now(timezone.utc), estimated_max_model_attempts=submission.estimated_attempts,
            )
            self._records[run_id] = _Record(status, request_id, self.clock(), intake=submission.intake, on_finish=on_finish)
            self._pending[run_id] = submission
            record_event("run_queued", run_id=str(run_id), request_id=str(request_id), mode=submission.mode,
                         **self._capacity().model_dump())
            self._condition.notify()
            return status

    def _lookup(self, run_id):
        self._prune()
        if run_id not in self._records:
            raise unknown_run()
        return self._records[run_id]

    def status(self, run_id: UUID) -> RunStatus:
        with self._condition:
            return self._lookup(run_id).status

    def report(self, run_id: UUID) -> ClinicalReport:
        with self._condition:
            record = self._lookup(run_id)
            if record.report is not None:
                return record.report
            if record.status.state == "failed":
                raise ApiProblem(409, "run_failed", "Execution failed before a validated report was available.")
            raise ApiProblem(409, "report_pending", "The report is still pending.", retry_after=1)

    def patient_report(self, run_id: UUID):
        with self._condition:
            record = self._lookup(run_id)
            if record.intake is None:
                raise unknown_run()
            return patient_report(self.report(run_id), record.intake, record.status.submitted_at,
                                  notice=record.patient_notice, local_context=record.patient_context)

    def delete(self, run_id: UUID):
        with self._condition:
            record = self._lookup(run_id)
            if record.status.state == "running":
                raise ApiProblem(409, "run_active", "The run is active and cannot be deleted.")
            self._pending.pop(run_id, None)
            self._finished.pop(run_id, None)
            del self._records[run_id]
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._accepting = False
            for run_id in self._pending:
                del self._records[run_id]
            self._pending.clear()
            self._condition.notify_all()
        for worker in self._workers:
            worker.join()
        with self._condition:
            self._records.clear()
            self._finished.clear()

    def _work(self):
        while True:
            with self._condition:
                while self._accepting and not self._pending:
                    self._prune()
                    expiry = next(iter(self._finished.values()), None)
                    wait = max(0, expiry - self.clock()) if expiry is not None else None
                    self._condition.wait(timeout=wait)
                if not self._accepting:
                    return
                run_id, submission = self._pending.popitem(last=False)
                record = self._records[run_id]
                started = self.clock()
                self._running += 1
                record.status = record.status.model_copy(update={
                    "state": "running", "started_at": datetime.now(timezone.utc),
                    "queue_wait_seconds": max(0, started - record.submitted),
                })
            try:
                outcome = self.execute(run_id, submission)
            except Exception:
                # Unexpected exceptions may contain private request or provider content.
                outcome = None
            finally:
                del submission
            self._finish(run_id, record, outcome, started)
            # Keep idle worker frames from retaining an expired or deleted report.
            del record, outcome

    def _finish(self, run_id, record, outcome, started):
        with self._condition:
            now = self.clock()
            completed_at = datetime.now(timezone.utc)
            expires_at = completed_at + timedelta(seconds=self.limits.retention_seconds)
            report = outcome.report if outcome else None
            summary = outcome.summary if outcome else None
            error_code = None if report else "workflow_execution_error"
            if report is not None and report.validation_status == "failed":
                error_code = "report_validation_failed"
            record.status = record.status.model_copy(update={
                "state": "completed" if outcome else "failed", "completed_at": completed_at, "expires_at": expires_at,
                "worker_duration_seconds": max(0, now - started), "report_available": report is not None,
                "report_status": report.status if report else None, "workflow": summary, "error_code": error_code,
            })
            record.report = report
            if outcome:
                record.patient_notice = outcome.patient_notice
                record.patient_context = outcome.patient_context
            if record.on_finish:
                try:
                    projection = patient_report(report, record.intake, record.status.submitted_at,
                                                notice=record.patient_notice, local_context=record.patient_context) if report else None
                    record.on_finish(record.status, report, projection)
                except Exception:
                    record.status = record.status.model_copy(update={"state": "failed", "report_available": False,
                        "report_status": None, "error_code": "report_persistence_failed"})
                    record.report = None
                    try:
                        record.on_finish(record.status, None, None)
                    except Exception:
                        pass
            self._running -= 1
            self._finished[run_id] = now + self.limits.retention_seconds
            self._prune()
            self._condition.notify_all()
            record_event(
                "run_finished", run_id=str(run_id), request_id=str(record.request_id), mode=record.status.execution_mode,
                state=record.status.state, report_status=record.status.report_status, error_code=error_code,
                queue_wait_seconds=record.status.queue_wait_seconds, worker_duration_seconds=record.status.worker_duration_seconds,
                workflow_latency_seconds=summary.latency_seconds if summary else None,
                report_latency_seconds=summary.report_latency_seconds if summary else None,
                model_attempt_count=summary.model_attempt_count if summary else None,
                usage=summary.usage.model_dump() if summary else None, **self._capacity().model_dump(),
            )
