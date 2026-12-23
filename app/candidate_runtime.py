"""Explicit research-only adapter for the sealed Qwen3-8B candidate."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import os
import signal
from time import monotonic
from types import SimpleNamespace

from .gemini import LocalModelError
from .local_llm import INSTALL, ROOT, RUNTIME_SHA, LocalLimits, LocalRuntime, _available_kib, digest_file, verify_install
from .qualification_approval import consume, validate
from .qualification_cgroup import new_service_unit, runtime_directory
from .qualification_service import supervised_service
from .qualification_watchdog import Watchdog, aggregate_rss, identity, user_pids

MODEL = "Qwen3-8B-Q4_K_M"
REVISION = "7c41481f57cb95916b40956ab2f0b139b296d974"
MODEL_SHA = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
ARTIFACT = ROOT / ".medagentx/phase13b/candidates/qwen3-8b/Qwen3-8B-Q4_K_M.gguf"
DOCS = ROOT / "local-docs/phase-13b-1"
CONFIG_SHA = "c82f7337707cd52a732f7cece14d8930fd6163713bc74a6e19720a90a92bc6fe"
GIB = 1024**2
ADMISSION = 11 * GIB
AVAILABLE_FLOOR = 3 * GIB // 2
RSS_CEILING = 11 * GIB
STAGE_POLICY = {
    "startup": (1, 1, 120),  # LocalLimits requires positive values. generate blocks all startup dispatch.
    "smoke": (2, 512, 360),
    "standalone": (12, 7744, 2800),
    "rehearsal": (8, 4352, 1800),
}


def verify_candidate():
    if digest_file(DOCS / "candidate.json") != CONFIG_SHA:
        raise LocalModelError("local_integrity")
    if ARTIFACT.is_symlink() or ARTIFACT.stat().st_size != 5_027_783_488 or digest_file(ARTIFACT) != MODEL_SHA:
        raise LocalModelError("local_integrity")
    _, runtime = verify_install(INSTALL)
    return ARTIFACT, runtime


@dataclass(frozen=True)
class CandidateAuthorization:
    path: Path
    trusted_sha256: str
    bindings: dict[str, str]
    attempt_id: str
    consumed_directory: Path
    attempt_deadline: float


class CandidateRuntime(LocalRuntime):
    """Shared native engine with a separate fixed identity and tighter guard.

    The supervised worker lives for the attempt. LocalLimits apply to each
    admitted stage or rehearsal window while counters retain whole-attempt usage.
    """
    model_id = MODEL
    model_revision = REVISION

    def __init__(self, *, stage, authorization=None):
        self.authorization = authorization
        self.service = None
        self._service_unit = None
        self.stage = stage
        if stage not in STAGE_POLICY:
            raise ValueError("Unknown qualification stage")
        calls, output, self.stage_seconds = STAGE_POLICY[stage]
        super().__init__(LocalLimits(calls=calls, workflow_output=output,
                                     minimum_available_kib=ADMISSION),
                         optimized=True, qualification=True, constrained=True)
        self.watchdog = None
        self.worker_identity = None
        self.started = None
        self.call_deadline = None
        self.startup_done = False
        self._controller = None
        self._window = (stage, None)
        self._window_deadline = None
        self._window_start = (0, 0, 0)
        self.windows = []

    def bind_attempt(self, controller):
        if self._controller is not None or self.started is not None or self.stage != "startup":
            raise LocalModelError("local_qualification_transition")
        self._controller = controller

    def advance_attempt(self, controller, stage, rehearsal=None, *, deadline=None):
        next_window = {
            ("startup", None): ("smoke", None),
            ("smoke", None): ("standalone", None),
            ("standalone", None): ("rehearsal", 0),
            ("rehearsal", 0): ("rehearsal", 1),
        }.get(self._window)
        if (controller is not self._controller or self._controller is None
                or next_window != (stage, rehearsal) or self._window not in controller._passed
                or not self.startup_done or self.service is None or self.call_deadline is not None
                or self.process.poll() is not None):
            raise LocalModelError("local_qualification_transition")
        used_calls, _, _ = self._budget_usage()
        if used_calls not in {"startup": (0,), "smoke": (2,), "standalone": (12,),
                              "rehearsal": (6, 7, 8)}[self.stage]:
            raise LocalModelError("local_qualification_transition")
        self.watchdog.check()
        now = monotonic()
        if now >= self._end():
            raise LocalModelError("local_timeout")
        calls, output, seconds = STAGE_POLICY[stage]
        deadline = min(now + seconds, controller.deadline if deadline is None else deadline,
                       self.authorization.attempt_deadline)
        if deadline <= now:
            raise LocalModelError("local_timeout")
        self.stage = stage
        self._window = next_window
        self._window_start = super()._budget_usage()
        self._window_deadline = deadline
        self.limits = replace(self.limits, calls=calls, workflow_output=output)
        self.windows.append({"stage": stage, "rehearsal": rehearsal, "first_dispatch": self.dispatched})

    def _budget_usage(self):
        return tuple(total - start for total, start in zip(super()._budget_usage(), self._window_start, strict=True))

    def __enter__(self):
        grant = self.authorization
        if grant is None:
            raise LocalModelError("local_qualification_not_authorized")
        if self.stage != "startup":
            raise LocalModelError("local_qualification_transition")
        self.started = monotonic()
        self.startup_deadline = min(self.started + 120, grant.attempt_deadline,
                                    self._controller.deadline if self._controller else grant.attempt_deadline)
        if (not self.started < grant.attempt_deadline <= self.started + 6880
                or any(grant.bindings.get(key) != expected for key, expected in (
                    ("model", MODEL_SHA), ("runtime", RUNTIME_SHA), ("configuration", CONFIG_SHA)
                ))):
            raise LocalModelError("local_qualification_not_authorized")
        approval = validate(grant.path, grant.trusted_sha256, grant.bindings, grant.attempt_id)
        consume(grant.consumed_directory, approval, grant.attempt_id)
        return super().__enter__()

    def _verified_install(self):
        result = verify_candidate()
        self._startup_remaining(self.started)
        return result

    def _socket_directory(self):
        self._service_unit = new_service_unit()
        return SimpleNamespace(name=str(runtime_directory(self._service_unit)))

    def _startup_remaining(self, started):
        remaining = self.startup_deadline - monotonic()
        if remaining <= 0:
            raise LocalModelError("local_timeout")
        return remaining

    def _spawn(self, args):
        self._startup_remaining(self.started)
        service = supervised_service(
            ["/usr/bin/env", "-i", "LANG=C.UTF-8", "PATH=/usr/bin", "HOME=/nonexistent",
             "CUDA_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1", *args],
            attempt_deadline=self.authorization.attempt_deadline,
            unit=self._service_unit, startup_deadline=self.startup_deadline,
            watchdog_deadline=lambda: self.authorization.attempt_deadline if self.startup_done else self.startup_deadline,
        )
        launcher, self.watchdog = service.__enter__()
        self.service = service
        return launcher

    def _end(self):
        startup = self.stage_seconds if self.startup_done else min(120, self.stage_seconds)
        deadline = self._window_deadline if self._window_deadline is not None else self.started + startup
        if self.authorization is not None:
            deadline = min(deadline, self.authorization.attempt_deadline)
        return min(deadline, self.call_deadline) if self.call_deadline is not None else deadline

    def _worker_started(self):
        if self.service is not None:
            return
        self.worker_identity = identity(self.process.pid)
        if self.worker_identity.session != self.process.pid:
            raise LocalModelError("local_isolation")
        controller = identity(os.getpid())
        self.watchdog = Watchdog(lambda: (aggregate_rss(self.worker_identity, controller), _available_kib()),
                                 self.kill, self._end, rss_limit=RSS_CEILING,
                                 available_floor=AVAILABLE_FLOOR, interval=0.25)
        self.watchdog.thread.start()

    def _admit_encoded_request(self, count, cap, deadline):
        # EncodedTransport installs the durable reservation hook for each call.
        raise LocalModelError("local_qualification_not_authorized")

    def _start(self, model, runtime):
        super()._start(model, runtime)
        self._startup_remaining(self.started)
        self.watchdog.check()
        self.startup_done = True

    def kill(self):
        if self.service is not None:
            self.watchdog.terminate()
            return
        if self.process is None:
            return
        try:
            current = identity(self.process.pid)
            if current.session == current.pid and (
                self.worker_identity is None or current.start == self.worker_identity.start
            ):
                os.killpg(current.session, signal.SIGKILL)
            elif self.worker_identity is None and self.process.poll() is None:
                self.process.kill()
        except (ProcessLookupError, FileNotFoundError):
            self._kill_orphaned_session()

    def _kill_orphaned_session(self):
        # A live member retains the old session ID after the leader exits.
        # Pin each matching member with a pidfd and recheck identity before signaling.
        root = self.worker_identity
        if root is None:
            return
        for pid in user_pids():
            try:
                member = identity(pid)
                if member.session != root.session or member.start < root.start:
                    continue
                fd = os.pidfd_open(pid)
                try:
                    current = identity(pid)
                    try:
                        leader = identity(root.pid)
                    except FileNotFoundError:
                        leader = None
                    if leader is not None and leader.start != root.start:
                        return
                    if (current.start, current.session) == (member.start, member.session):
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                finally:
                    os.close(fd)
            except (ProcessLookupError, FileNotFoundError):
                continue

    @contextmanager
    def _deadline(self, seconds):
        self.watchdog.check()
        remaining = self._end() - monotonic()
        if remaining <= 0:
            raise LocalModelError("local_timeout")
        with super()._deadline(min(seconds, remaining)) as deadline:
            yield deadline
        self.watchdog.check()

    def generate(self, prompt, schema, cap, seconds, *, thinking=False, input_limit=None):
        if self.stage == "startup" or thinking or not self.startup_done:
            raise LocalModelError("local_integrity")
        if self.stage == "smoke" and (cap > 256 or input_limit is None or input_limit > 768
                                    or seconds > (60, 90)[min(self._budget_usage()[0], 1)]):
            raise LocalModelError("local_budget")
        if self._controller is not None and (self.dispatched >= 30 or self.output_reserved + cap > 16960):
            raise LocalModelError("local_budget")
        self.call_deadline = monotonic() + seconds
        try:
            result = super().generate(prompt, schema, cap, seconds, thinking=False, input_limit=input_limit)
            self.watchdog.check()
            return result
        finally:
            self.call_deadline = None

    def close(self):
        if self._service_unit is not None:
            # The systemd service owns this directory through RuntimeDirectory.
            self.directory = None
        if self.service is not None:
            try:
                self.service.__exit__(None, None, None)
            finally:
                self.service = self.process = None
                super().close()
            return
        try:
            super().close()
            self._kill_orphaned_session()
        finally:
            if self.watchdog is not None:
                self.watchdog.close()

    def provenance(self):
        result = super().provenance()
        result.update(model_sha256=MODEL_SHA, stage=self.stage, windows=list(self.windows))
        if self.watchdog is not None:
            result.update(peak_sampled_aggregate_rss_kib=self.watchdog.peak_rss,
                          minimum_available_kib=self.watchdog.minimum_available,
                          watchdog_failure=self.watchdog.failure)
        return result
