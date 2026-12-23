"""Prepared private service launch boundary; no executable native entry point."""
from contextlib import contextmanager
from pathlib import Path
import json
import math
import os
import stat
import subprocess
import sys
from time import monotonic, sleep

from .qualification_cgroup import CGROUP, new_service_unit, runtime_directory, service_command, verify_zero_swap
from .qualification_watchdog import Watchdog, resident
from .local_llm import _available_kib

GIB_KIB = 1024**2
ADMISSION = 11 * GIB_KIB
FLOOR = 3 * GIB_KIB // 2


@contextmanager
def supervised_service(argv, *, attempt_deadline, admit=_available_kib, admission_floor=ADMISSION, unit=None, startup_deadline=None, watchdog_deadline=None):
    """Open a private service, confirm policy, monitor it, then release its payload.

    The caller must already hold the consumed attempt authorization. The optional
    injected sampler supports offline tests and can never lower the admission floor.
    """
    startup = min(attempt_deadline, monotonic()+120) if startup_deadline is None else min(attempt_deadline, startup_deadline)
    if monotonic() >= startup:
        raise ValueError("Startup deadline expired")
    if admission_floor < ADMISSION or admit() < admission_floor:
        raise ValueError("Insufficient headless memory")
    # Reserve time for the configured service stop grace.
    lifetime = math.floor(attempt_deadline - monotonic()) - 2
    unit = unit or new_service_unit()
    folder = runtime_directory(unit)
    if folder.exists() or folder.is_symlink():
        raise ValueError("Workload runtime directory already exists")
    bootstrap = [
        sys.executable, str(Path(__file__).with_name("qualification_bootstrap.py")), unit, str(folder),
        json.dumps(argv),
    ]
    launcher = subprocess.Popen(service_command(unit, lifetime, bootstrap),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    watcher = None
    group = None

    def stop():
        subprocess.run(["/usr/bin/systemctl","--user","stop",unit],timeout=5,check=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

    try:
        while not (folder/"ready").exists():
            if launcher.poll() is not None or monotonic() >= startup:
                raise ValueError("Contained bootstrap failed")
            sleep(.025)
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
            raise ValueError("Workload runtime directory is not private")
        group = (folder/"ready").read_text()
        actual = subprocess.check_output(["/usr/bin/systemctl","--user","show","--value","-p",
                                          "ControlGroup",unit],text=True,timeout=2).strip()
        if group != actual:
            raise ValueError("Service membership changed")

        def checked_sample():
            return verify_zero_swap(group,unit).rss_kib + resident(os.getpid()), admit()

        rss, available = checked_sample()
        if rss > ADMISSION or available < admission_floor:
            raise ValueError("Contained workload admission failed")
        watcher=Watchdog(checked_sample,stop,watchdog_deadline or (lambda:attempt_deadline),
                         rss_limit=ADMISSION,available_floor=FLOOR,interval=.25)
        watcher.thread.start()
        watcher.check()
        if monotonic() >= startup:
            raise ValueError("Startup deadline expired")
        (folder/"release").touch(exist_ok=False)
        yield launcher, watcher
        watcher.check()
    finally:
        try:
            if watcher is not None:
                watcher.close()
        finally:
            try:
                if group is None or (CGROUP/group.lstrip("/")).exists():
                    stop()
            finally:
                if launcher.poll() is None:
                    launcher.kill()
                launcher.wait(timeout=3)
        if group is not None and (CGROUP/group.lstrip("/")).exists():
            raise ValueError("Workload cgroup persists after stop")
        if folder.exists() or folder.is_symlink():
            raise ValueError("Workload runtime directory persists after stop")
