"""Linux resource guard for the isolated qualification worker session."""
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from .gemini import LocalModelError


@dataclass(frozen=True)
class Identity:
    pid: int
    session: int
    start: int
    state: str


def identity(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return Identity(pid, int(fields[3]), int(fields[19]), fields[0])


def resident(pid):
    for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            value, unit = line.split()[1:]
            if unit == "kB" and int(value) >= 0:
                return int(value)
    raise ValueError("Missing resident memory")


def user_pids():
    for path in Path("/proc").iterdir():
        try:
            if path.name.isdecimal() and path.stat().st_uid == os.getuid():
                yield int(path.name)
        except FileNotFoundError:
            continue


def aggregate_rss(root, controller, pids=None):
    """Sum unique live processes in the private worker session plus its controller."""
    current = identity(root.pid)
    if (current.start, current.session) != (root.start, root.session) or root.pid != root.session:
        raise ValueError("Worker session identity changed")
    if pids is None:
        pids = user_pids()
    total = 0
    for pid in set(pids) | {controller.pid, root.pid}:
        try:
            before = identity(pid)
            if before.session != root.session and pid != controller.pid:
                continue
            if pid == controller.pid and before.start != controller.start:
                raise ValueError("Controller identity changed")
            if before.state in ("Z", "X"):
                continue
            rss = resident(pid)
            after = identity(pid)
            if before.start != after.start or before.session != after.session:
                raise ValueError("Process identity changed during memory sample")
            total += rss
        except FileNotFoundError:
            if pid in (controller.pid, root.pid):
                raise
            # A live same-PID process with unavailable RSS is an unsafe sample.
            try:
                identity(pid)
            except FileNotFoundError:
                continue
            raise
    return total


class Watchdog:
    def __init__(self, sample, terminate, deadline, *, rss_limit, available_floor, interval):
        self.sample, self.terminate, self.deadline = sample, terminate, deadline
        self.rss_limit, self.available_floor, self.interval = rss_limit, available_floor, interval
        self.failure = None
        self.peak_rss = 0
        self.minimum_available = None
        self.stop = Event()
        self.thread = Thread(target=self._run, daemon=True)

    def check(self):
        if self.failure:
            raise LocalModelError(self.failure)
        if monotonic() >= self.deadline():
            raise LocalModelError("local_timeout")

    def _run(self):
        while not self.stop.is_set():
            try:
                self.check()
                rss, available = self.sample()
                self.peak_rss = max(self.peak_rss, rss)
                self.minimum_available = min(self.minimum_available, available) if self.minimum_available is not None else available
                if rss > self.rss_limit or available < self.available_floor:
                    raise LocalModelError("local_memory")
            except LocalModelError as error:
                self.failure = str(error)
            except (OSError, ValueError, IndexError):
                self.failure = "local_integrity"
            if self.failure:
                self.terminate()
                return
            self.stop.wait(min(self.interval, max(0, self.deadline() - monotonic())))

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                self.terminate()
                raise LocalModelError("local_timeout")
