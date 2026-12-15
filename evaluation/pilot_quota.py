"""Host-local request accounting for the single Gemini research project."""

from datetime import datetime
from pathlib import Path
from time import time
from zoneinfo import ZoneInfo

PILOT_MODEL = "gemini-3.5-flash-lite"
MAX_RPM = 10
MAX_RPD = 400
PILOT_DIRECTORY = Path(__file__).resolve().parents[1] / ".medagentx" / "pilot"
QUOTA_DATABASE = PILOT_DIRECTORY / "project-quota.sqlite"


def quota_day(timestamp=None):
    return datetime.fromtimestamp(
        time() if timestamp is None else timestamp, ZoneInfo("America/Los_Angeles")
    ).date().isoformat()


def quota_snapshot(project_requests_used, required_requests):
    if type(project_requests_used) is not int or not 0 <= project_requests_used <= MAX_RPD - required_requests:
        raise ValueError("Confirmed project requests used leave insufficient daily pilot headroom.")
    return {"date_pacific": quota_day(), "project_requests_used": project_requests_used, "rpd": MAX_RPD}


def attach_quota(db, path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=True)
    db.execute("ATTACH DATABASE ? AS quota", (str(path),))
    db.execute("""
        CREATE TABLE IF NOT EXISTS quota.reservations (
            id INTEGER PRIMARY KEY, date_pacific TEXT NOT NULL, reserved_at REAL NOT NULL
        )
    """)
    db.execute("CREATE TABLE IF NOT EXISTS quota.stage_claims (stage TEXT PRIMARY KEY)")
