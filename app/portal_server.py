"""Uvicorn factory for the authenticated local patient portal."""

import os
from pathlib import Path

from .api.config import load_api_settings
from .api.main import create_app


def create_portal_app():
    portal_root = Path(os.environ["MEDAGENTX_PORTAL_ROOT"]).expanduser().resolve()
    settings = load_api_settings().model_copy(update={"enable_live": False, "enable_patient_demo": False})
    approval_file = os.environ.get("MEDAGENTX_LOCAL_APPROVAL_FILE")
    approval_sha256 = os.environ.get("MEDAGENTX_LOCAL_APPROVAL_SHA256")
    if bool(approval_file) != bool(approval_sha256):
        raise RuntimeError("Approved-local mode requires both an approval file and its SHA-256.")
    local_patient = None
    if approval_file:
        from .local_patient import LocalPatientPilot

        local_patient = LocalPatientPilot(Path(approval_file).expanduser().resolve(), approval_sha256)
        if not local_patient.available():
            raise RuntimeError("The supplied local approval is invalid, expired, consumed, or unavailable.")
    return create_app(settings, local_patient=local_patient, portal_root=portal_root)
