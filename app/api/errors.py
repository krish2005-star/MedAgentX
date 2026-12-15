"""Safe transport errors and operational logging."""

import json
import logging
from uuid import UUID

from starlette.responses import JSONResponse

from .schemas import ApiError, ValidationDetail

LOGGER = logging.getLogger("uvicorn.error.medagentx")


class ApiProblem(Exception):
    def __init__(self, status: int, code: str, message: str, *, retry_after: int | None = None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after


def problem_response(problem: ApiProblem, request_id: UUID, details: list[ValidationDetail] | None = None):
    payload = ApiError(code=problem.code, message=problem.message, request_id=request_id, details=details or [])
    headers = {"Retry-After": str(problem.retry_after)} if problem.retry_after is not None else None
    return JSONResponse(payload.model_dump(mode="json"), status_code=problem.status, headers=headers)


def record_event(event: str, **fields):
    LOGGER.info("%s", json.dumps({"event": event, **fields}, separators=(",", ":")))


def unknown_run():
    return ApiProblem(404, "unknown_run", "The run is unknown or is no longer retained.")
