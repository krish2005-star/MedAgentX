"""Small systemd-contained pre-exec barrier for the qualification service."""
import json
from os import execv, getpid
from pathlib import Path
import sys
from time import monotonic, sleep


def main(unit, directory, arguments):
    folder = Path(directory)
    group = Path("/proc/self/cgroup").read_text().strip().split(":",2)[2]
    if Path(group).name != unit:
        raise SystemExit("Unexpected workload membership")
    path = Path("/sys/fs/cgroup")/group.lstrip("/")
    if ((path/"memory.swap.max").read_text().strip() != "0" or
        int((path/"memory.swap.current").read_text()) != 0 or
        str(getpid()) not in (path/"cgroup.procs").read_text().split()):
        raise SystemExit("Workload policy is not effective")
    (folder/"membership").write_text(group)
    (folder/"membership").rename(folder/"ready")
    stop = monotonic()+120
    while not (folder/"release").exists():
        if monotonic() >= stop:
            raise SystemExit("Controller did not release workload")
        sleep(.025)
    argv=json.loads(arguments)
    execv(argv[0],argv)


if __name__ == "__main__":
    main(*sys.argv[1:])
