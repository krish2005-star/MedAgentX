"""Verification and atomic consumption primitives for future native authorization."""
from hashlib import sha256
from hmac import compare_digest
import json
import os
from pathlib import Path
import re
import stat


REQUIRED_BINDINGS = frozenset({"model", "runtime", "configuration", "benchmark", "evaluator",
                               "rehearsals", "proposal", "implementation", "resources"})


def validate(path, trusted_sha256, bindings, attempt_id):
    if set(bindings) != REQUIRED_BINDINGS or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in bindings.values()
    ):
        raise ValueError("Incomplete qualification bindings")
    if not re.fullmatch(r"[0-9a-f]{32}",attempt_id):
        raise ValueError("Invalid attempt identity")
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as stream:
        info=os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Approval must be private and owner-controlled")
        raw=stream.read(16385)
    actual=sha256(raw).hexdigest()
    if len(raw)>16384 or not compare_digest(actual,trusted_sha256):
        raise ValueError("Approval fingerprint mismatch")
    if json.loads(raw)!={"status":"approved","mode":"native_non_clinical","attempt_id":attempt_id,"bindings":bindings}:
        raise ValueError("Approval scope mismatch")
    return actual


def consume(directory, approval_sha256, attempt_id):
    if not re.fullmatch(r"[0-9a-f]{64}",approval_sha256) or not re.fullmatch(r"[0-9a-f]{32}",attempt_id):
        raise ValueError("Invalid approval identity")
    path=Path(directory)
    with os.fdopen(os.open(path/approval_sha256,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"w") as marker:
        marker.write(attempt_id+"\n")
        marker.flush()
        os.fsync(marker.fileno())
    fd=os.open(path,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
