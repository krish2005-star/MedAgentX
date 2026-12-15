"""Optional terminal LangGraph node. Report content stays out of execution metadata."""

from langgraph.runtime import Runtime

from app.state import RunContext, workflow_status

from .assembly import assemble_report


def report_agent(state, runtime: Runtime[RunContext]):
    run = runtime.context
    if run is None or not run.report_enabled:
        return {}
    report = assemble_report(state, run, workflow_status(state))
    run.report_metadata = {
        "schema_version": report.schema_version,
        "report_id": report.report_id,
        "status": report.status,
        "validation_status": report.validation_status,
        "source": report.source,
        "content_sha256": report.content_sha256,
        "latency_seconds": report.reproducibility.report_latency_seconds,
        "provider_attempts": report.reproducibility.added_provider_attempts,
    }
    return {"report": report}
