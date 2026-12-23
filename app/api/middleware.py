"""Loopback HTTP boundary, bounded body streaming and body-free request logs."""

import asyncio
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders

from .config import LOCAL_HOSTS, ApiSettings
from .portal.documents import MAX_UPLOAD, TYPES
from .errors import ApiProblem, problem_response, record_event


class HttpBoundary:
    def __init__(self, app, *, settings: ApiSettings, portal=False):
        self.app = app
        self.settings = settings
        self.portal = portal

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4()
        scope.setdefault("state", {})["request_id"] = request_id
        started = monotonic()
        response_started = False

        async def emit(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = str(request_id)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                route = scope.get("route")
                endpoint = getattr(route, "path", None) or scope["state"].get("boundary_endpoint", "unmatched")
                record_event("http_request", request_id=str(request_id), endpoint=endpoint, method=scope["method"]
                             if scope["method"] in ("GET", "POST", "DELETE", "OPTIONS", "HEAD") else "OTHER",
                             status=message["status"], api_latency_seconds=monotonic() - started,
                             run_id=scope["state"].get("run_id"), error_code=scope["state"].get("error_code"))
            await send(message)

        try:
            self._check_headers(scope)
            if scope["method"] == "POST":
                body = await self._read_body(receive, self._body_limit(scope))

                async def replay():
                    nonlocal body
                    if body is None:
                        return await receive()
                    current, body = body, None
                    return {"type": "http.request", "body": current, "more_body": False}
            else:
                replay = receive
            await self.app(scope, replay, emit)
        except ApiProblem as problem:
            if response_started:
                raise
            await self._send_error(scope, receive, emit, problem, request_id)
        except Exception:
            if response_started:
                raise
            await self._send_error(scope, receive, emit,
                                   ApiProblem(500, "internal_error", "The request could not be completed."), request_id)

    async def _send_error(self, scope, receive, send, problem, request_id):
        scope["state"]["error_code"] = problem.code
        response = problem_response(problem, request_id)
        origin = Headers(scope=scope).get("origin")
        if origin in self.settings.cors_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Expose-Headers"] = "Location, Retry-After, X-Request-ID"
            response.headers["Vary"] = "Origin"
        await response(scope, receive, send)

    def _body_limit(self, scope):
        if self.portal and scope["path"] == "/api/v1/portal/documents":
            return MAX_UPLOAD
        return self.settings.max_body_bytes

    def _check_headers(self, scope):
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        try:
            authority = urlsplit("//" + host)
            local = (authority.hostname in LOCAL_HOSTS and not authority.username and not authority.password
                     and not authority.path and not authority.query and not authority.fragment and authority.port != 0)
        except ValueError:
            local = False
        if not local:
            raise ApiProblem(400, "invalid_host", "The API accepts loopback hostnames only.")
        origin = headers.get("origin")
        if origin is not None and origin not in self.settings.cors_origins and origin != f"{scope['scheme']}://{host}":
            raise ApiProblem(403, "origin_not_allowed", "The browser origin is not enabled.")
        if self.portal:
            if scope["path"].startswith("/api/v1/") and not scope["path"].startswith("/api/v1/portal/"):
                raise ApiProblem(404, "not_found", "This endpoint is unavailable in the patient portal.")
            if scope["method"] in ("POST", "DELETE") and headers.get("sec-fetch-site") == "cross-site":
                raise ApiProblem(403, "origin_not_allowed", "The browser origin is not enabled.")
        if scope["method"] == "OPTIONS" and "access-control-request-method" in headers:
            method = headers["access-control-request-method"]
            custom_headers = {name.strip().lower() for name in headers.get("access-control-request-headers", "").split(",")} - {""}
            if method not in ("GET", "POST", "DELETE") or custom_headers - {
                "accept", "accept-language", "content-language", "content-type"
            }:
                raise ApiProblem(400, "invalid_preflight", "The browser requested an unsupported method or header.")
        if scope["method"] == "POST":
            scope["state"]["boundary_endpoint"] = "/api/v1/runs" if scope["path"] == "/api/v1/runs" else "unmatched"
            media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            upload = self.portal and scope["path"] == "/api/v1/portal/documents"
            if media_type not in (TYPES if upload else {"application/json"}):
                raise ApiProblem(415, "unsupported_media_type", "Unsupported submission content type.")
            length = headers.get("content-length")
            if length is not None:
                if not length.isascii() or not length.isdigit() or len(length) > 20:
                    raise ApiProblem(400, "invalid_content_length", "The request has an invalid length.")
                if int(length) > self._body_limit(scope):
                    raise ApiProblem(413, "body_too_large", "The request body exceeds the server size limit.")

    async def _read_body(self, receive, limit=None):
        if limit is None:
            limit = self.settings.max_body_bytes
        body = bytearray()
        try:
            async with asyncio.timeout(self.settings.body_timeout_seconds):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        raise ApiProblem(400, "request_disconnected", "The request ended before submission.")
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > limit:
                        raise ApiProblem(413, "body_too_large", "The request body exceeds the server size limit.")
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        return bytes(body)
        except TimeoutError:
            raise ApiProblem(408, "request_timeout", "The request body did not arrive in time.") from None
