"""Build a bounded user-service launch and sample its dedicated workload cgroup."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
from secrets import token_hex

from .qualification_watchdog import identity, resident

CGROUP = Path("/sys/fs/cgroup")
MAX_ATTEMPT_SECONDS = 6880


def runtime_directory(unit):
    if not re.fullmatch(r"medagentx-qualification-[a-f0-9]{16}\.service", unit):
        raise ValueError("Invalid qualification unit name")
    return Path("/run/user") / str(os.getuid()) / unit.removesuffix(".service")


def new_service_unit():
    return f"medagentx-qualification-{token_hex(8)}.service"


def service_command(unit, seconds, argv):
    folder = runtime_directory(unit)
    if type(seconds) is not int or not 1 <= seconds <= MAX_ATTEMPT_SECONDS:
        raise ValueError("Invalid qualification lifetime")
    if not argv or not Path(argv[0]).is_absolute():
        raise ValueError("Expected an absolute worker executable")
    return ["/usr/bin/systemd-run", "--user", "--quiet", "--wait", "--collect", f"--unit={unit}",
            "--property=Type=exec", "--property=KillMode=control-group",
            "--property=TimeoutStopSec=2s", f"--property=RuntimeMaxSec={seconds}s",
            "--property=NoNewPrivileges=yes", "--property=MemorySwapMax=0",
            f"--property=RuntimeDirectory={folder.name}", "--property=RuntimeDirectoryMode=0700",
            "--property=RuntimeDirectoryPreserve=no", "--", *argv]


@dataclass(frozen=True)
class WorkloadSample:
    rss_kib: int
    processes: int
    memory_current_bytes: int
    memory_peak_bytes: int
    swap_current_bytes: int


def membership(path):
    if not path.is_dir():
        raise ValueError("Workload cgroup unavailable")
    files = [path / "cgroup.procs", *path.glob("**/*/cgroup.procs")]
    return {int(pid) for file in files for pid in file.read_text().split()}


def sample_workload(control_group, unit, *, root=CGROUP):
    if not control_group.startswith("/") or Path(control_group).name != unit:
        raise ValueError("Unexpected workload cgroup")
    path = (root / control_group.lstrip("/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Workload outside cgroup hierarchy")
    pids = membership(path)
    sizes = {}
    for pid in pids:
        try:
            before = identity(pid)
            if before.state in ("Z", "X"):
                continue
            size = resident(pid)
            after = identity(pid)
        except FileNotFoundError:
            if pid in membership(path):
                raise ValueError("Live workload process could not be sampled")
            continue
        if before.start != after.start:
            raise ValueError("Workload PID identity changed")
        sizes[pid] = size
    if not membership(path) <= pids:
        raise ValueError("Workload changed during memory sample")
    return WorkloadSample(sum(sizes.values()), len(sizes),
                          *(int((path / name).read_text()) for name in
                            ("memory.current", "memory.peak", "memory.swap.current")))


def check_swap(sample, approved_ceiling_bytes):
    """A caller must supply an independently approved workload swap ceiling."""
    if type(approved_ceiling_bytes) is not int or approved_ceiling_bytes < 0:
        raise ValueError("Explicit workload swap policy required")
    if sample.swap_current_bytes > approved_ceiling_bytes:
        raise ValueError("Workload swap ceiling exceeded")


def verify_zero_swap(control_group, unit, *, root=CGROUP):
    """Fail closed if the dedicated workload does not have an effective zero ceiling."""
    snapshot = sample_workload(control_group, unit, root=root)
    ceiling = (root / control_group.lstrip("/") / "memory.swap.max").read_text().strip()
    if ceiling != "0":
        raise ValueError("Workload swap ceiling is not zero")
    check_swap(snapshot, 0)
    return snapshot
