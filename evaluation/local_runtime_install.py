"""Reinstall the pinned CPU runtime from already acquired files, without a download."""
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from app.local_llm import (ARCHIVE, INSTALL, MODEL, MODEL_SHA, RUNTIME_NAME, RUNTIME_SHA,
                           _private_install, digest_file, verify_install)


def install():
    _private_install(INSTALL)
    target = INSTALL / "runtime"
    if target.exists() or target.is_symlink():
        verify_install(INSTALL)
        return
    model, archive = INSTALL / f"{MODEL}.gguf", INSTALL / ARCHIVE
    for path, size, digest in ((model, 2_497_280_256, MODEL_SHA), (archive, 32_371_189, RUNTIME_SHA)):
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size or digest_file(path) != digest:
            raise ValueError("The approved local artifact is missing or has changed.")
    with TemporaryDirectory(dir=INSTALL, prefix="runtime-install-") as staging:
        with tarfile.open(archive) as source:
            members = [item for item in source.getmembers() if item.name != "."]
            names = {item.name for item in members}
            if len(names) != len(members) or sum(item.size for item in members) > 300_000_000:
                raise ValueError("Unexpected runtime archive contents.")
            for item in members:
                parts = Path(item.name).parts
                if len(parts) != 2 or parts[0] != RUNTIME_NAME or parts[1] in (".", ".."):
                    raise ValueError("Unexpected runtime archive path.")
                if not item.isfile() and not (item.issym() and "/" not in item.linkname
                                              and f"{RUNTIME_NAME}/{item.linkname}" in names):
                    raise ValueError("Unexpected runtime archive member.")
            source.extractall(staging, members=members, filter="data")
        target.mkdir(mode=0o700)
        (Path(staging) / RUNTIME_NAME).rename(target / RUNTIME_NAME)
    verify_install(INSTALL)


if __name__ == "__main__":
    install()
    print("Pinned local CPU runtime and model verified.")
