"""Bounded local text extraction. Documents are solely reviewable data."""
from pathlib import Path
from subprocess import DEVNULL, TimeoutExpired, run
import sys
from tempfile import TemporaryDirectory

MAX_UPLOAD = 5 * 1024**2
MAX_TEXT = 24_000
TYPES = {"application/pdf": ("pdf", b"%PDF-"), "image/png": ("png", b"\x89PNG\r\n\x1a\n"),
         "image/jpeg": ("jpg", b"\xff\xd8\xff")}
# The isolated helper sets limits before exec. preexec_fn is unsafe in a threaded server.
_LIMITS = """
import os, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (768*1024**2,)*2)
resource.setrlimit(resource.RLIMIT_CPU, (8,8))
resource.setrlimit(resource.RLIMIT_FSIZE, (4*1024**2,)*2)
os.execv(sys.argv[1], sys.argv[1:])
"""


def _tool(directory, name, *args):
    cmd = [sys.executable, "-c", _LIMITS, "/usr/bin/bwrap", "--unshare-all", "--die-with-parent",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
           "--bind", str(directory), "/work", "--chdir", "/work", "--proc", "/proc", "--dev", "/dev",
           "/usr/bin/" + name, *args]
    return run(cmd, stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL, timeout=10,
               env={"PATH":"/usr/bin","LANG":"C.UTF-8","OMP_THREAD_LIMIT":"1","HOME":"/nonexistent"}).returncode == 0


def extract(content, media):
    suffix, magic = TYPES[media]
    if not content.startswith(magic):
        raise ValueError("File contents do not match the selected document type.")
    with TemporaryDirectory(prefix="medagentx-portal-") as temp:
        directory = Path(temp)
        filename = "input." + suffix
        (directory / filename).write_bytes(content)
        try:
            if suffix == "pdf":
                if not _tool(directory, "pdftotext", "-f", "1", "-l", "5", filename, "text.txt"):
                    return "failed", ""
                with (directory / "text.txt").open("rb") as stream:
                    text = stream.read(MAX_TEXT+1)
                if text.strip():
                    return "text_review_required", text[:MAX_TEXT].decode(errors="replace")
                if not _tool(directory, "pdftoppm", "-f", "1", "-l", "1", "-scale-to", "1600",
                             "-singlefile", "-png", filename, "page"):
                    return "failed", ""
                filename = "page.png"
            if not _tool(directory, "tesseract", filename, "ocr", "-l", "eng"):
                return "failed", ""
            with (directory / "ocr.txt").open("rb") as stream:
                text = stream.read(MAX_TEXT).decode(errors="replace")
            return ("ocr_review_required", text) if text.strip() else ("unreadable", "")
        except (OSError, TimeoutExpired):
            return "failed", ""
