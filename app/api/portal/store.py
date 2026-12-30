"""Private local SQLite storage and server-side account sessions."""
from contextlib import contextmanager
from hashlib import scrypt, sha256
from hmac import compare_digest
import os
from pathlib import Path
import secrets
import sqlite3
from time import time
from threading import BoundedSemaphore

SESSION_SECONDS = 8 * 3600
RESET_SECONDS = 20 * 60
_hash_slots = BoundedSemaphore(2)


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def password_hash(password: str, salt=None) -> str:
    salt = secrets.token_hex(16) if salt is None else salt
    with _hash_slots:
        key = scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**17, r=8, p=1, maxmem=256*1024**2)
    return salt + ":" + key.hex()


def password_matches(password: str, encoded: str) -> bool:
    return compare_digest(password_hash(password, encoded.split(":")[0]), encoded)


class Store:
    def __init__(self, root: Path):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
            raise ValueError("Portal directory must be private and owner-controlled")
        self.path = root / "portal.sqlite"
        fd = os.open(self.path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR | os.O_NONBLOCK, 0o600)
        os.close(fd)
        if not self.path.is_file() or self.path.stat().st_uid != os.getuid() or self.path.stat().st_mode & 0o077:
            raise ValueError("Portal database must be private")
        self.root = root
        self.dummy = "0"*32 + ":" + "0"*128
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL, password TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'patient'
                    CHECK(role IN ('patient','clinician')));
                CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS resets (token TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS throttle (bucket TEXT PRIMARY KEY, hits INTEGER NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    kind TEXT NOT NULL, title TEXT NOT NULL, created REAL NOT NULL, state TEXT NOT NULL,
                    media TEXT, data BLOB, extracted TEXT, corrected TEXT, report TEXT, patient TEXT);
                CREATE INDEX IF NOT EXISTS records_owner ON records(owner, created);
                CREATE TABLE IF NOT EXISTS assessment_shares (
                    record_id TEXT NOT NULL, patient_id TEXT NOT NULL, clinician_id TEXT NOT NULL,
                    shared_at REAL NOT NULL, revoked_at REAL,
                    PRIMARY KEY(record_id, clinician_id));
                CREATE INDEX IF NOT EXISTS active_shares_clinician
                    ON assessment_shares(clinician_id, revoked_at, shared_at);
                CREATE TABLE IF NOT EXISTS clinician_reviews (
                    id TEXT PRIMARY KEY, record_id TEXT NOT NULL, patient_id TEXT NOT NULL,
                    clinician_id TEXT NOT NULL, created REAL NOT NULL, observations TEXT NOT NULL,
                    requested_information TEXT NOT NULL, suggested_investigations TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS clinician_reviews_record
                    ON clinician_reviews(record_id, created);
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(accounts)")}
            if "role" not in columns:
                db.execute("ALTER TABLE accounts ADD COLUMN role TEXT NOT NULL DEFAULT 'patient'")
            db.execute("UPDATE records SET state='interrupted' WHERE state='pending'")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rate(self, bucket, limit, seconds):
        now = time()
        with self.db() as db:
            db.execute("DELETE FROM throttle WHERE expires<=?", (now,))
            row = db.execute("""INSERT INTO throttle VALUES (?,1,?)
                ON CONFLICT(bucket) DO UPDATE SET hits=hits+1 RETURNING hits""", (digest(bucket), now+seconds)).fetchone()
            return row[0] <= limit

    def account(self, cookie):
        if not cookie or len(cookie) != 43:
            return None
        with self.db() as db:
            return db.execute("""SELECT a.* FROM sessions s JOIN accounts a ON s.owner=a.id
                WHERE s.token=? AND s.expires>?""", (digest(cookie), time())).fetchone()

    def session(self, owner, expected_password=None, previous=None):
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if expected_password is not None and not db.execute(
                "SELECT 1 FROM accounts WHERE id=? AND password=?", (owner, expected_password)
            ).fetchone():
                return None
            db.execute("DELETE FROM sessions WHERE expires<=? OR token=?", (time(), digest(previous or "")))
            db.execute("INSERT INTO sessions VALUES (?,?,?)", (digest(token), owner, time()+SESSION_SECONDS))
        return token

    def record(self, owner, identifier):
        with self.db() as db:
            return db.execute("SELECT * FROM records WHERE owner=? AND id=?", (owner, identifier)).fetchone()

    def insert(self, identifier, owner, kind, title, state, media=None, content=None, extracted=None):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            count = db.execute("SELECT count(*) FROM records WHERE owner=?", (owner,)).fetchone()[0]
            if count >= 50:
                return False
            db.execute("""INSERT INTO records(id,owner,kind,title,created,state,media,data,extracted)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                       (identifier, owner, kind, title, time(), state, media, content, extracted))
            return True
