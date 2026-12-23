"""FastAPI application factory and local HTTP routes."""

import asyncio
import os
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID

from fastapi import Body, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware

from app.main import run_planner
from app.report.render import render_markdown
from app.report.patient import PatientIntake, PatientReport, safety_warning
from app.report.pdf import render_patient_pdf
from app.report.schemas import ClinicalReport

from .archive import Archive, ArchivedAssessment
from .config import ApiSettings, load_api_settings
from .errors import ApiProblem, problem_response
from .execution import ExecutionManager
from .middleware import HttpBoundary
from .schemas import (ApiError, Capabilities, Liveness, Readiness, RunRequest, RunStatus,
                      SampleCase, Specialist, ValidationDetail)
from .workflow import WorkflowService, specialists

API_PREFIX = "/api/v1"
RUNS = API_PREFIX + "/runs"
REQUEST_EXAMPLE = {"execution_mode": "mock", "sample_case_id": "case_002", "profile": "advanced-research"}
ERROR_DESCRIPTIONS = {
    400: "Invalid HTTP request",
    403: "Access or execution mode disabled",
    404: "Unknown or expired run",
    408: "Request body deadline exceeded",
    409: "Report pending or run cannot be deleted",
    413: "Request body or case too large",
    415: "Submit JSON",
    422: "Invalid submission or policy combination",
    429: "Queue full",
    500: "Unexpected execution or server error",
    503: "Local configuration or dependency unavailable",
}


def _errors(*statuses):
    return {status: {"model": ApiError, "description": ERROR_DESCRIPTIONS[status]} for status in statuses}


def _error(request, problem, details=None):
    request.state.error_code = problem.code
    return problem_response(problem, request.state.request_id, details)


def _openapi_page(app: FastAPI) -> str:
    sections = []
    for path, operations in app.openapi()["paths"].items():
        for method, operation in operations.items():
            label = escape(operation.get("summary", ""))
            sections.append(f"<li><code>{escape(method.upper())} {escape(path)}</code> · {label}</li>")
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MedAgentX API v1</title>"
        "<main><h1>MedAgentX API v1</h1><p>Local clinical decision support research prototype.</p>"
        "<p><a href='/openapi.json'>OpenAPI schema and examples</a></p>"
        f"<h2>Endpoints</h2><ul>{''.join(sections)}</ul></main></html>"
    )


def create_app(settings: ApiSettings | None = None, *, runner=run_planner, research_retrieval=None,
               local_patient=None, portal_root: Path | None = None) -> FastAPI:
    """Create the API. Local files and worker threads are initialized in the lifespan."""
    config_valid = True
    if settings is None:
        try:
            settings = load_api_settings()
        except ValidationError:
            settings = ApiSettings()
            config_valid = False

    if portal_root is None and (portal_env := os.environ.get("MEDAGENTX_PORTAL_ROOT")):
        portal_root = Path(portal_env)
    if portal_root is not None:
        settings = settings.model_copy(update={"enable_live": False, "enable_patient_demo": False})
        from .portal.store import Store

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with TemporaryDirectory(prefix="medagentx-api-") as work:
            service = WorkflowService(settings, Path(work), config_valid=config_valid, runner=runner,
                                      research_retrieval=research_retrieval, local_patient=local_patient)
            if portal_root is not None:
                app.state.portal = Store(portal_root)
            manager = ExecutionManager(settings.limits(), service.execute)
            app.state.workflow = service
            app.state.manager = manager
            try:
                yield
            finally:
                if local_patient is not None:
                    local_patient.cancel()
                await asyncio.to_thread(manager.close)

    app = FastAPI(title="MedAgentX local research API", version="1.0.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None, redirect_slashes=False)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
                       expose_headers=["Location", "Retry-After", "X-Request-ID"])
    app.add_middleware(HttpBoundary, settings=settings, portal=portal_root is not None)
    if portal_root is not None:
        from .portal.routes import router
        app.include_router(router)

    @app.exception_handler(ApiProblem)
    async def api_problem_handler(request, problem):
        return _error(request, problem)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request, exc):
        allowed = {"body", "path", "query", "run_id", *RunRequest.model_fields}
        details = [
            ValidationDetail(location=[piece for piece in error["loc"] if isinstance(piece, int) or piece in allowed],
                             code=error["type"])
            for error in exc.errors()[:10]
        ]
        return _error(request, ApiProblem(422, "invalid_request", "Request fields do not match the API schema."), details)

    @app.exception_handler(HTTPException)
    async def http_error_handler(request, exc):
        if exc.status_code == 404:
            return _error(request, ApiProblem(404, "not_found", "The requested endpoint is unknown."))
        if exc.status_code == 405:
            response = _error(request, ApiProblem(405, "method_not_allowed", "The HTTP method is not supported."))
            if exc.headers and "Allow" in exc.headers:
                response.headers["Allow"] = exc.headers["Allow"]
            return response
        return _error(request, ApiProblem(exc.status_code, "http_error", "The HTTP request could not be completed."))

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/docs", status_code=307)

    @app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
    async def docs():
        return HTMLResponse(_openapi_page(app), headers={"Content-Security-Policy": "default-src 'none'"})

    @app.get("/health/live", tags=["Health"])
    async def liveness() -> Liveness:
        return Liveness()

    @app.get("/health/ready", tags=["Health"], responses={503: {"model": Readiness, "description": "API unavailable"}})
    async def readiness(response: Response) -> Readiness:
        receipt = app.state.workflow.readiness(app.state.manager.accepting)
        if not receipt.ready:
            response.status_code = 503
        return receipt

    @app.get(API_PREFIX + "/capabilities", tags=["Discovery"])
    async def capabilities() -> Capabilities:
        return app.state.workflow.capabilities(app.state.manager.accepting)

    @app.get(API_PREFIX + "/specialists", tags=["Discovery"])
    async def list_specialists() -> list[Specialist]:
        return specialists()

    @app.get(API_PREFIX + "/sample-cases", tags=["Discovery"])
    async def sample_cases() -> list[SampleCase]:
        return list(app.state.workflow.samples.values())

    @app.post(RUNS, status_code=202, tags=["Runs"], responses={
        **_errors(400, 403, 408, 413, 415, 422, 429, 500, 503),
        202: {
            "description": "Queued for execution",
            "headers": {"Location": {"schema": {"type": "string"}, "description": "Poll this relative URL"}},
            "content": {"application/json": {"example": RunStatus(
                run_id=UUID("47df4179-752c-4f24-bfed-fd513059789a"), execution_mode="mock",
                submitted_at="2026-12-13T12:00:00Z", state="queued", estimated_max_model_attempts=25,
                configuration={"profile": "advanced-research", "retrieval": "combined",
                               "consensus": "adaptive", "critic": "refine"},
            ).model_dump(mode="json")}},
        },
    })
    async def submit_run(request: Request, response: Response, body: Annotated[
        RunRequest, Body(openapi_examples={"synthetic": {"summary": "Controlled synthetic run", "value": REQUEST_EXAMPLE}})
    ]) -> RunStatus:
        submission = app.state.workflow.prepare(body)
        status = app.state.manager.submit(submission, request.state.request_id)
        request.state.run_id = str(status.run_id)
        response.headers["Location"] = f"{RUNS}/{status.run_id}"
        return status

    @app.post(API_PREFIX + "/patient-assessments/safety", tags=["Patient"])
    async def patient_safety(body: PatientIntake) -> dict[str, str | None]:
        return {"urgent_warning": safety_warning(body.case_text(), body.warning_signs)}

    @app.post(API_PREFIX + "/patient-assessments", status_code=202, tags=["Patient"],
              responses=_errors(403, 413, 422, 429, 503))
    async def submit_patient_case(request: Request, response: Response, body: PatientIntake) -> RunStatus:
        submission = app.state.workflow.prepare_patient(body)
        status = app.state.manager.submit(submission, request.state.request_id)
        request.state.run_id = str(status.run_id)
        response.headers["Location"] = f"{RUNS}/{status.run_id}"
        return status

    @app.post(API_PREFIX + "/patient-assessments/offline", status_code=202, tags=["Patient"],
              responses=_errors(413, 422, 429, 503))
    async def submit_offline_patient(request: Request, response: Response, body: PatientIntake,
                                     replay: bool = False) -> RunStatus:
        submission = app.state.workflow.prepare_offline_patient(body, replay)
        status = app.state.manager.submit(submission, request.state.request_id)
        request.state.run_id = str(status.run_id)
        response.headers["Location"] = f"{RUNS}/{status.run_id}"
        return status

    @app.post(API_PREFIX + "/patient-assessments/local", status_code=202, tags=["Patient"],
              responses=_errors(403, 413, 422, 429, 503))
    async def submit_local_patient(request: Request, response: Response, body: PatientIntake) -> RunStatus:
        submission = await asyncio.to_thread(app.state.workflow.prepare_local_patient, body)
        status = app.state.manager.submit(submission, request.state.request_id)
        request.state.run_id = str(status.run_id)
        response.headers["Location"] = f"{RUNS}/{status.run_id}"
        return status

    @app.get(RUNS + "/{run_id}/patient-report", tags=["Patient"], responses=_errors(404, 409, 422))
    async def get_patient_report(run_id: UUID) -> PatientReport:
        return app.state.manager.patient_report(run_id)

    @app.get(RUNS + "/{run_id}/patient-report/pdf", tags=["Patient"], response_class=Response,
             responses={**_errors(404, 409, 422), 200: {"content": {"application/pdf": {}}}})
    async def get_patient_pdf(run_id: UUID):
        report = app.state.manager.patient_report(run_id)
        content = await asyncio.to_thread(render_patient_pdf, report)
        return Response(content, media_type="application/pdf",
                        headers={"Content-Disposition": "attachment; filename=medagentx-medical-assessment.pdf"})

    @app.get(RUNS + "/{run_id}", tags=["Runs"], responses=_errors(404, 422))
    async def run_status(run_id: UUID, request: Request) -> RunStatus:
        request.state.run_id = str(run_id)
        return app.state.manager.status(run_id)

    @app.get(RUNS + "/{run_id}/report", tags=["Reports"], responses=_errors(404, 409, 422))
    async def report_json(run_id: UUID, request: Request) -> ClinicalReport:
        request.state.run_id = str(run_id)
        return app.state.manager.report(run_id)

    @app.get(RUNS + "/{run_id}/report/markdown", tags=["Reports"], response_class=Response,
             responses={**_errors(404, 409, 422), 200: {"content": {"text/markdown": {"schema": {"type": "string"}}}}})
    async def report_markdown(run_id: UUID, request: Request):
        request.state.run_id = str(run_id)
        report = app.state.manager.report(run_id)
        return Response(await asyncio.to_thread(render_markdown, report), media_type="text/markdown")

    @app.delete(RUNS + "/{run_id}", status_code=204, tags=["Runs"], responses=_errors(404, 409, 422))
    async def delete_run(run_id: UUID, request: Request) -> Response:
        request.state.run_id = str(run_id)
        app.state.manager.delete(run_id)
        return Response(status_code=204)

    archive = Archive(Path(os.environ.get("MEDAGENTX_ARCHIVE_PATH",
                                         Path(__file__).resolve().parents[2] / ".medagentx" / "history.sqlite3")))
    history = API_PREFIX + "/history"

    @app.get(history, tags=["History"], responses=_errors(503))
    def assessment_history() -> list[ArchivedAssessment]:
        return archive.list()

    @app.post(history + "/{run_id}", tags=["History"], responses=_errors(404, 409, 422, 503))
    def save_assessment(run_id: UUID) -> ArchivedAssessment:
        manager = app.state.manager
        return archive.save(manager.status(run_id), manager.report(run_id), app.state.workflow.samples)

    @app.get(history + "/{run_id}/markdown", tags=["History"], response_class=Response, responses=_errors(404, 503))
    def saved_markdown(run_id: UUID) -> Response:
        return Response(render_markdown(archive.get(run_id).report), media_type="text/markdown")

    @app.delete(history + "/{run_id}", status_code=204, tags=["History"], responses=_errors(503))
    def delete_saved_assessment(run_id: UUID) -> Response:
        archive.delete(run_id)
        return Response(status_code=204)

    return app
