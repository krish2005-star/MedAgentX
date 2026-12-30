"""CPU-only, pinned llama.cpp generation via a private Unix-domain socket."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from threading import Event, Timer
from time import monotonic, sleep

import httpx

from .local_policy import stage_limits
from .local_wire import CompactSpecialistOutput, SPECIALIST_OUTPUT_CAP
from .local_constraints import ConstrainedOutput, grammar
from .gemini import LocalModelError, ModelResponse, _reject_json_constant, _unique_json_object

ROOT = Path(__file__).resolve().parents[1]
INSTALL = ROOT / ".medagentx/phase13a-3"
MODEL = "Qwen3-4B-Q4_K_M"
MODEL_REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
MODEL_SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
RUNTIME_REVISION = "5a23695d5a78d2000a674fe54e5c4ecdff0a7089"
RUNTIME_SHA = "412ae78f5d9bab82f727e82bb5119b7f8f4efac7d3d29c20053a3d99f971e2a6"
RUNTIME_NAME = "llama-b8787"
ARCHIVE = f"{RUNTIME_NAME}-bin-ubuntu-x64.tar.gz"
SERVER_SHA = "415e483af981489a1c6a30e1b5ca47c9b52af48d31f6a28b357d27327706ddae"
TEMPLATE_SHA = "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361"
MAX_RESPONSE_BYTES = 65_536
DIAGNOSTICS_VERSION = "d-custom-private-response-diagnostics-v1"
DIAGNOSTIC_RESPONSE_BYTES = 12_288
DIAGNOSTIC_DISPATCH_LIMIT = 9
REFINEMENT_DIAGNOSTIC_DISPATCH_LIMIT = 17
OUTPUT_CAPS = {"planner": 768, "consensus": 1536, "critic_answer": 1536,
               "critic_compare": 1536, "critic_refine_1": 1024, "critic_recheck_1": 768}
NONTHINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "seed": 17}


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def structured_diagnostics(payload, schema, stop, produced, cap):
    """Retain only counters and recognized schema keys, never completion text."""
    fields = schema.model_fields
    decoder = json.JSONDecoder()
    last = None
    index = len(payload) - len(payload.lstrip())
    if payload[index:index + 1] == "{":
        index += 1
        while index < len(payload):
            index += len(payload[index:]) - len(payload[index:].lstrip())
            try:
                key, end = decoder.raw_decode(payload, index)
                colon = re.match(r"\s*:\s*", payload[end:])
                if not isinstance(key, str) or colon is None:
                    break
                _, end = decoder.raw_decode(payload, end + colon.end())
            except (ValueError, RecursionError):
                break
            last = key if key in fields else last
            delimiter = re.match(r"\s*,\s*", payload[end:])
            if not delimiter:
                break
            index = end + delimiter.end()
    state = "complete"
    position = None
    try:
        strict_json(payload)
    except json.JSONDecodeError as error:
        position = error.pos
        state = ("incomplete_or_invalid_at_cap" if stop == "limit" else "invalid")
    except (ValueError, RecursionError):
        state = "invalid"
    repeated_tail = any(len(payload) >= 3 * width and
                        payload[-width:] == payload[-2 * width:-width] == payload[-3 * width:-2 * width]
                        for width in range(16, 129))
    return {
        "native_stop": stop if stop in ("eos", "word", "limit") else None,
        "generated_tokens": produced, "output_cap_reached": produced == cap,
        "last_completed_top_level_field": last, "parser_error_character": position,
        "json_state": state, "repeated_tail_detected": repeated_tail,
    }


@dataclass(frozen=True)
class LocalLimits:
    context: int = 16_384
    request_input: int = 12_288
    request_output: int = 1536
    workflow_input: int = 120_000
    workflow_output: int = 16_384
    calls: int = 13
    threads: int = 6
    startup_seconds: int = 120
    minimum_available_kib: int = 8 * 1024 * 1024

    def __post_init__(self):
        for value, lower, upper in ((self.context, 512, 16_384), (self.request_input, 1, 12_288),
                                    (self.request_output, 1, 1536), (self.workflow_input, 1, 208_896),
                                    (self.workflow_output, 1, 20_224), (self.calls, 1, 17),
                                    (self.threads, 1, 8), (self.startup_seconds, 1, 120)):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("Invalid local resource limit.")
        if (self.request_input + self.request_output > self.context
                or type(self.minimum_available_kib) is not int or self.minimum_available_kib < 8 * 1024 * 1024):
            raise ValueError("Invalid local context or memory reservation.")


def _private_install(root):
    if root.is_symlink() or not root.is_dir() or root.stat().st_mode & 0o077 or root.stat().st_uid != os.getuid():
        raise LocalModelError("local_runtime")


def verify_install(root):
    _private_install(root)
    model = root / f"{MODEL}.gguf"
    archive = root / ARCHIVE
    runtime = root / "runtime" / RUNTIME_NAME
    if (any(path.is_symlink() for path in (model, archive, runtime, runtime.parent))
            or model.stat().st_size != 2_497_280_256 or archive.stat().st_size != 32_371_189
            or digest_file(model) != MODEL_SHA or digest_file(archive) != RUNTIME_SHA):
        raise LocalModelError("local_integrity")
    with tarfile.open(archive) as pinned:
        members = {Path(item.name).name: item for item in pinned.getmembers() if item.name != "."}
        if set(members) != {path.name for path in runtime.iterdir()}:
            raise LocalModelError("local_integrity")
        for name, item in members.items():
            path = runtime / name
            if item.issym():
                valid = path.is_symlink() and os.readlink(path) == item.linkname
            else:
                with pinned.extractfile(item) as original:
                    valid = (item.isfile() and not path.is_symlink() and path.is_file()
                             and path.stat().st_size == item.size
                             and digest_file(path) == file_digest(original, "sha256").hexdigest())
            if not valid:
                raise LocalModelError("local_integrity")
    return model, runtime


def _available_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


def _process_rss(pid):
    """Return the largest member's RSS and high-water mark in the private process tree."""
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return 0, 0
    values = {line.split(":")[0]: int(line.split()[1]) for line in status
              if line.startswith(("VmRSS:", "VmHWM:"))}
    rss, peak = values.get("VmRSS", 0), values.get("VmHWM", 0)
    for child in children:
        sub_rss, sub_peak = _process_rss(int(child))
        rss, peak = max(rss, sub_rss), max(peak, sub_peak)
    return rss, peak


def strict_json(value):
    return json.loads(value, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant)


def _finite_metric(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _schema_fingerprint(schema):
    schema_json = json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":"))
    return sha256(schema_json.encode()).hexdigest()


class PrivateResponseDiagnostics:
    """Bounded owner-only synthetic-run diagnostics, separate from reports and logs."""

    def __init__(self, directory, *, capture_raw=False, max_dispatches=DIAGNOSTIC_DISPATCH_LIMIT,
                 max_response_bytes=DIAGNOSTIC_RESPONSE_BYTES):
        self.directory = Path(directory)
        self.capture_raw = capture_raw
        self.max_dispatches = max_dispatches
        self.max_response_bytes = max_response_bytes
        self.count = 0
        self.last_dispatch_id = None
        self.pending = {}
        if (type(capture_raw) is not bool or type(max_dispatches) is not int
                or not 1 <= max_dispatches <= REFINEMENT_DIAGNOSTIC_DISPATCH_LIMIT
                or type(max_response_bytes) is not int or not 1 <= max_response_bytes <= DIAGNOSTIC_RESPONSE_BYTES):
            raise ValueError("Invalid private response diagnostics limits.")
        self.directory.mkdir(mode=0o700, parents=False, exist_ok=False)
        metadata = self.directory.lstat()
        if (not self.directory.is_dir() or self.directory.is_symlink()
                or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077):
            raise LocalModelError("local_integrity")

    def _write(self, name, data):
        path = self.directory / name
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())

    def begin(self, *, stage, schema_sha256, cap):
        if self.count >= self.max_dispatches:
            raise LocalModelError("local_budget")
        self.count += 1
        dispatch_id = f"dispatch-{self.count:02d}"
        self.last_dispatch_id = dispatch_id
        self.pending[dispatch_id] = {"stage": stage, "schema_sha256": schema_sha256, "cap": cap}
        return dispatch_id

    def response(self, dispatch_id, *, raw, termination, stop, truncated, produced, json_state):
        pending = self.pending.pop(dispatch_id)
        raw_bytes = raw.encode("utf-8", "replace")
        event = {
            "diagnostics_version": DIAGNOSTICS_VERSION,
            "dispatch_id": dispatch_id, **pending,
            "response_length_bytes": len(raw_bytes),
            "response_length_characters": len(raw),
            "output_tokens": produced,
            "native_stop_type": stop if stop in ("eos", "word", "limit") else None,
            "native_truncated": truncated if type(truncated) is bool else None,
            "termination_reason": termination,
            "json_state": json_state,
            "raw_capture_enabled": self.capture_raw,
        }
        if self.capture_raw:
            captured = raw_bytes[:self.max_response_bytes]
            event["raw_file"] = f"{dispatch_id}.raw"
            event["raw_captured_bytes"] = len(captured)
            event["raw_truncated"] = len(captured) != len(raw_bytes)
            self._write(event["raw_file"], captured)
        self._write(f"{dispatch_id}.json", json.dumps(event, sort_keys=True, separators=(",", ":")).encode())
        return dispatch_id

    def failure(self, dispatch_id, termination, *, partial=""):
        pending = self.pending.pop(dispatch_id, None)
        if pending is None:
            return
        partial_bytes = partial.encode("utf-8", "replace")
        event = {
            "diagnostics_version": DIAGNOSTICS_VERSION,
            "dispatch_id": dispatch_id, **pending,
            "response_length_bytes": len(partial_bytes),
            "response_length_characters": len(partial),
            "termination_reason": termination,
            "json_state": "partial_stream" if partial else "not_returned",
            "raw_capture_enabled": self.capture_raw,
        }
        if self.capture_raw and partial:
            captured = partial_bytes[:self.max_response_bytes]
            event["raw_file"] = f"{dispatch_id}.raw"
            event["raw_captured_bytes"] = len(captured)
            event["raw_truncated"] = len(captured) != len(partial_bytes)
            self._write(event["raw_file"], captured)
        self._write(f"{dispatch_id}.json", json.dumps(event, sort_keys=True, separators=(",", ":")).encode())

    def validation_failure(self, *, stage, schema_sha256, category, locations):
        if self.last_dispatch_id is None:
            return
        event = {
            "diagnostics_version": DIAGNOSTICS_VERSION,
            "dispatch_id": self.last_dispatch_id,
            "stage": stage,
            "schema_sha256": schema_sha256,
            "validation_category": category,
            "error_locations": locations[:32],
        }
        self._write(f"{self.last_dispatch_id}.validation.json",
                    json.dumps(event, sort_keys=True, separators=(",", ":")).encode())


class LocalRuntime:
    def __init__(self, limits=LocalLimits(), *, root=INSTALL, optimized=False, qualification=False,
                 constrained=False, diagnostics: PrivateResponseDiagnostics | None = None):
        if qualification and not optimized:
            raise ValueError("Qualification requires an optimized local runtime.")
        if constrained and not qualification:
            raise ValueError("Constrained decoding requires the local qualification runtime.")
        self.limits = limits
        self.optimized = optimized
        self.qualification = qualification
        self.constrained = constrained
        self.diagnostics = diagnostics
        self.last_dispatch = False
        self.last_partial_response = ""
        self.root = root
        self.process = None
        self.client = None
        self.directory = None
        self.lock = None
        self.load_seconds = None
        self.peak_rss_kib = 0
        self.boot_available_kib = None
        self.template_sha256 = None
        self.input_reserved = self.output_reserved = self.dispatched = 0
        self.last_metrics = {}
        self.history = []
        self.cancelled = Event()

    model_id = MODEL
    model_revision = MODEL_REVISION

    def _verified_install(self):
        return verify_install(self.root)

    def _worker_started(self):
        pass

    def __enter__(self):
        try:
            _private_install(self.root)
            fd = os.open(self.root / "worker.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            self.lock = os.fdopen(fd, "rb")
            try:
                flock(self.lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                raise LocalModelError("local_busy") from None
            model, runtime = self._verified_install()
            self.boot_available_kib = _available_kib()
            if self.boot_available_kib < self.limits.minimum_available_kib:
                raise LocalModelError("local_memory")
            if self.cancelled.is_set():
                raise LocalModelError("local_cancelled")
            self._start(model, runtime)
            return self
        except BaseException:
            self.close()
            raise

    def _worker_command(self, model, runtime):
        bwrap = Path("/usr/bin/bwrap")
        if not bwrap.is_file():
            raise LocalModelError("local_isolation")
        return [str(bwrap), "--die-with-parent", "--unshare-user", "--unshare-net", "--unshare-pid",
                "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--dev", "/dev",
                "--proc", "/proc", "--ro-bind", str(runtime), "/engine", "--ro-bind", str(model), "/model.gguf",
                "--bind", self.directory.name, "/socket", "--chdir", "/engine",
                "/engine/llama-server", "--offline", "--host", "/socket/llm.sock", "--model", "/model.gguf",
                "--alias", self.model_id, "--n-gpu-layers", "0", "--ctx-size", str(self.limits.context), "--parallel", "1",
                "--threads", str(self.limits.threads), "--threads-batch", str(self.limits.threads),
                "--batch-size", "256", "--ubatch-size", "128", "--no-context-shift", "--jinja",
                "--no-webui", "--log-disable"]

    def _spawn(self, args):
        return subprocess.Popen(args, env={"LANG": "C.UTF-8", "PATH": "/usr/bin", "HOME": "/nonexistent",
                                                   "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)

    def _socket_directory(self):
        return TemporaryDirectory(prefix="medagentx-llm-")

    def _startup_remaining(self, started):
        return self.limits.startup_seconds - (monotonic() - started)

    def _start(self, model, runtime):
        self.directory = self._socket_directory()
        socket_name = Path(self.directory.name) / "llm.sock"
        started = monotonic()
        self.process = self._spawn(self._worker_command(model, runtime))
        self._worker_started()
        if self.cancelled.is_set():
            self.kill()
            raise LocalModelError("local_cancelled")
        transport = httpx.HTTPTransport(uds=str(socket_name), retries=0, trust_env=False)
        self.client = httpx.Client(base_url="http://localhost", transport=transport, trust_env=False,
                                   follow_redirects=False)
        while self.process.poll() is None and self._startup_remaining(started) > 0:
            try:
                if self.client.get("/health", timeout=min(0.25, self._startup_remaining(started)) if self.qualification else 0.25).is_success:
                    if self.qualification:
                        self._startup_remaining(started)
                    self.load_seconds = monotonic() - started
                    break
            except httpx.RequestError:
                pass
            sleep(0.05)
        if self.load_seconds is None:
            raise LocalModelError("local_runtime")
        props = self.client.get("/props", timeout=min(2, self._startup_remaining(started)) if self.qualification else 2)
        props.raise_for_status()
        data = props.json()
        if (data.get("total_slots") != 1 or data.get("default_generation_settings", {}).get("n_ctx") != self.limits.context
                or not isinstance(data.get("chat_template"), str) or not data["chat_template"]):
            raise LocalModelError("local_integrity")
        self.template_sha256 = sha256(data["chat_template"].encode()).hexdigest()
        if self.template_sha256 != TEMPLATE_SHA:
            raise LocalModelError("local_integrity")
        if self.qualification:
            self._startup_remaining(started)
        self._sample_memory()

    def _sample_memory(self):
        if self.process is not None:
            _, peak = _process_rss(self.process.pid)
            self.peak_rss_kib = max(self.peak_rss_kib, peak)

    def kill(self):
        if self.process is not None and self.process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)

    def cancel(self):
        self.cancelled.set()
        self.kill()

    def close(self):
        self._sample_memory()
        self.kill()
        if self.process is not None:
            self.process.wait(timeout=5)
            self.process = None
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def __exit__(self, *args):
        self.close()

    def provenance(self):
        result = {"model_id": self.model_id, "model_revision": self.model_revision, "quantization": "Q4_K_M",
                "model_sha256": MODEL_SHA, "runtime_version": "b8787", "runtime_revision": RUNTIME_REVISION,
                "runtime_archive_sha256": RUNTIME_SHA, "runtime_server_sha256": SERVER_SHA,
                "template_sha256": self.template_sha256, "load_latency_seconds": self.load_seconds,
                "peak_resident_kib": self.peak_rss_kib, "available_before_load_kib": self.boot_available_kib,
                "context_tokens": self.limits.context, "threads": self.limits.threads,
                "workflow_generation_defaults": {**NONTHINKING_SAMPLING, "enable_thinking": False},
                "dispatches": self.dispatched, "attempts": list(self.history),
                "input_tokens_reserved": self.input_reserved, "output_tokens_reserved": self.output_reserved}
        if self.diagnostics is not None:
            result["response_diagnostics"] = {
                "version": DIAGNOSTICS_VERSION,
                "dispatches_recorded": self.diagnostics.count,
                "raw_capture_enabled": self.diagnostics.capture_raw,
            }
        return result

    def _post(self, path, body, deadline):
        response = self.client.post(path, json=body, timeout=max(0.001, deadline - monotonic()))
        response.raise_for_status()
        return response.json()

    @contextmanager
    def _deadline(self, seconds):
        if self.cancelled.is_set():
            raise LocalModelError("local_cancelled")
        if self.process is None or self.process.poll() is not None:
            raise LocalModelError("local_runtime")
        if _available_kib() < 1024 * 1024:
            self.kill()
            raise LocalModelError("local_memory")
        expired = Event()

        def abort():
            expired.set()
            self.kill()

        timer = Timer(seconds, abort)
        timer.start()
        try:
            yield monotonic() + seconds
        except (httpx.HTTPError, OSError, LocalModelError) as error:
            if expired.is_set():
                raise LocalModelError("local_timeout") from None
            if self.cancelled.is_set():
                raise LocalModelError("local_cancelled") from None
            if isinstance(error, LocalModelError):
                raise
            self.kill()
            raise LocalModelError("local_runtime") from None
        finally:
            timer.cancel()
            timer.join()
        if expired.is_set():
            raise LocalModelError("local_timeout")
        if self.cancelled.is_set():
            raise LocalModelError("local_cancelled")

    def _tokens(self, prompt, thinking, deadline):
        template = self._post("/apply-template", {"messages": [{"role": "user", "content": prompt}],
                                                 "chat_template_kwargs": {"enable_thinking": thinking}}, deadline)
        rendered = template.get("prompt")
        if not isinstance(rendered, str):
            raise LocalModelError("local_integrity")
        tokenized = self._post("/tokenize", {"content": rendered, "add_special": False,
                                            "parse_special": True}, deadline)
        tokens = tokenized.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
            raise LocalModelError("local_integrity")
        return tokens, rendered

    def __call__(self, request):
        self.last_dispatch = False
        if self.diagnostics is not None:
            self.diagnostics.last_dispatch_id = None
        if request.model != self.model_id or request.wire_guard is not None:
            raise LocalModelError("local_integrity")
        stage = request.stage
        if stage.startswith("consensus_reassessment_"):
            cap = OUTPUT_CAPS["consensus"]
        elif stage.startswith("critic_reverification_"):
            cap = OUTPUT_CAPS.get(stage.removeprefix("critic_reverification_"), 1024)
        else:
            cap = 768 if stage.startswith("debate_") else OUTPUT_CAPS.get(stage, 1024)
        cap = min(cap, self.limits.request_output, request.max_output_tokens or self.limits.request_output)
        if self.optimized:
            input_limit, output_limit, time_limit = stage_limits(request.stage, qualification=self.qualification)
            if issubclass(request.schema, CompactSpecialistOutput):
                output_limit = SPECIALIST_OUTPUT_CAP
            return self.generate(request.prompt, request.schema, min(cap, output_limit),
                                 min(request.timeout, time_limit), input_limit=input_limit, stage=request.stage)
        return self.generate(request.prompt, request.schema, cap, request.timeout, stage=request.stage)

    def _admit_encoded_request(self, count, cap, deadline):
        """Hook for a separately authorized whole-attempt reservation."""

    def _budget_usage(self):
        return self.dispatched, self.input_reserved, self.output_reserved

    def generate(self, prompt, schema, cap, seconds, *, thinking=False, input_limit=None, stage="unknown"):
        self.last_dispatch = False
        if (not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 131_072
                or type(cap) is not int or not 1 <= cap <= self.limits.request_output):
            raise LocalModelError("local_context")
        started = monotonic()
        self.last_metrics = {}
        with self._deadline(seconds) as deadline:
            tokens, _ = self._tokens(prompt, thinking, deadline)
            count = len(tokens)
            self.last_metrics = {"application_template_and_tokenize_seconds": monotonic() - started}
            if count > min(self.limits.request_input, input_limit or self.limits.request_input) or count + cap > self.limits.context:
                raise LocalModelError("local_context")
            calls, used_input, used_output = self._budget_usage()
            if (calls >= self.limits.calls or used_input + count > self.limits.workflow_input
                    or used_output + cap > self.limits.workflow_output):
                raise LocalModelError("local_budget")
            args = {**NONTHINKING_SAMPLING, "prompt": tokens, "stream": True, "n_predict": cap,
                    "cache_prompt": False}
            if thinking:
                args.update(temperature=0.6, top_p=0.95)
            schema_sha256 = _schema_fingerprint(schema) if schema is not None else None
            if schema is not None and self.constrained and issubclass(schema, ConstrainedOutput):
                args["grammar"] = grammar(schema)
                self.last_metrics["grammar_sha256"] = sha256(args["grammar"].encode()).hexdigest()
            elif schema is not None:
                args["json_schema"] = schema.model_json_schema()
            if self.qualification:
                self._qualification_evidence(encoded_request_sha256=sha256(json.dumps(args, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
            self._admit_encoded_request(count, cap, deadline)
            self.dispatched += 1
            self.last_dispatch = True
            self.input_reserved += count
            self.output_reserved += cap
            diagnostic_id = (self.diagnostics.begin(stage=stage, schema_sha256=schema_sha256, cap=cap)
                             if self.diagnostics is not None and schema is not None else None)
            try:
                payload, final, first = self._completion(args, deadline, cap)
            except LocalModelError as error:
                if diagnostic_id is not None:
                    self.diagnostics.failure(diagnostic_id, str(error), partial=self.last_partial_response)
                self.last_partial_response = ""
                raise
            self.last_partial_response = ""
            if self.qualification:
                self._qualification_evidence(response=payload, terminal={key: final.get(key) for key in ("stop", "stop_type", "truncated", "tokens_evaluated", "tokens_predicted")})
        self._sample_memory()
        produced = final.get("tokens_predicted")
        if (type(produced) is not int or not 0 <= produced <= cap or final.get("tokens_evaluated") != count):
            self.kill()
            raise LocalModelError("local_integrity")
        timings = final.get("timings", {})
        if not isinstance(timings, dict):
            timings = {}
        self.last_metrics = {**self.last_metrics, "input_tokens": count, "output_tokens": produced,
                             "first_token_seconds": first - started if first is not None else None,
                             "elapsed_seconds": monotonic() - started, "peak_resident_kib": self.peak_rss_kib,
                             **{key: _finite_metric(timings.get(key)) for key in
                                ("prompt_per_second", "predicted_per_second", "prompt_ms", "predicted_ms")}}
        self.history.append(self.last_metrics)
        usage = {"input_tokens": count, "output_tokens": produced, "total_tokens": count + produced}
        stop = final.get("stop_type")
        raw_response = payload
        if self.qualification and schema is not None:
            self.last_metrics["structured_diagnostics"] = structured_diagnostics(payload, schema, stop, produced, cap)
        finished = stop in ("eos", "word") and final.get("truncated") is False and bool(payload.strip())
        if not thinking and ("<think>" in payload or "</think>" in payload):
            finished = False
        json_state = "not_applicable"
        if schema is not None and finished:
            try:
                payload = strict_json(payload)
                json_state = "valid_json"
            except (ValueError, RecursionError):
                finished = False
                json_state = "invalid_json"
        elif schema is not None:
            json_state = "incomplete_or_invalid"
        if self.diagnostics is not None and schema is not None:
            termination = ("token_limit" if stop == "limit" else "truncated" if final.get("truncated") is True
                           else "complete" if finished else "invalid_or_incomplete")
            self.diagnostics.response(diagnostic_id, raw=raw_response, termination=termination, stop=stop,
                                      truncated=final.get("truncated"), produced=produced, json_state=json_state)
        return ModelResponse(payload if finished else None, usage, self.model_revision, invalid=not finished,
                             finish_reason="STOP" if finished else "MAX_TOKENS" if stop == "limit" else None)

    def record_validation_failure(self, *, stage, schema, category, locations):
        if self.diagnostics is not None:
            self.diagnostics.validation_failure(stage=stage, schema_sha256=_schema_fingerprint(schema),
                                                category=category, locations=locations)

    def _qualification_evidence(self, **fields):
        pass

    def _completion(self, args, deadline, cap):
        chunks, first, final, length = [], None, None, 0
        self.last_partial_response = ""
        with self.client.stream("POST", "/completion", json=args, timeout=max(0.001, deadline - monotonic())) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                try:
                    event = strict_json(line[6:])
                except (ValueError, RecursionError):
                    if self.qualification:
                        self._qualification_evidence(malformed_terminal=line[6:][:min(MAX_RESPONSE_BYTES, cap * 128)])
                    self.kill()
                    raise LocalModelError("local_integrity") from None
                if not isinstance(event, dict):
                    self.kill()
                    raise LocalModelError("local_integrity")
                content = event.get("content", "")
                if not isinstance(content, str) or event.get("error") or final is not None:
                    raise LocalModelError("local_integrity")
                if content:
                    first = first or monotonic()
                    length += len(content.encode())
                    if length > min(MAX_RESPONSE_BYTES, cap * 128):
                        self.last_partial_response = "".join(chunks)
                        self.kill()
                        raise LocalModelError("local_integrity")
                    chunks.append(content)
                    self.last_partial_response = "".join(chunks)
                    if self.qualification:
                        self._qualification_evidence(response="".join(chunks))
                if event.get("stop") is True:
                    final = event
                    if self.qualification:
                        self._qualification_evidence(terminal={key: event.get(key) for key in ("stop", "stop_type", "truncated", "tokens_evaluated", "tokens_predicted")})
        if final is None:
            self.kill()
            raise LocalModelError("local_runtime")
        return "".join(chunks), final, first
