import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_public_modules_import_without_client_construction_or_files(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "PLANNER_MODEL", "SPECIALIST_MODEL"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(root)
    code = """
import json
import socket
from unittest.mock import patch

with (
    patch("langchain_google_genai.ChatGoogleGenerativeAI", side_effect=AssertionError("model construction")),
    patch("dotenv.dotenv_values", side_effect=AssertionError("dotenv read")),
    patch.object(socket.socket, "connect", side_effect=AssertionError("socket connection")),
    patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS lookup")),
    patch.object(json, "load", side_effect=AssertionError("fixture read")),
):
    import app.main
    import app.report.demo
    from app.api.main import create_app
    create_app()
    import evaluation.report
    import test_gemini
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("marker", ["unit", "integration", "live"])
def test_suite_markers_are_registered(pytestconfig, marker):
    assert any(entry.startswith(f"{marker}:") for entry in pytestconfig.getini("markers"))
