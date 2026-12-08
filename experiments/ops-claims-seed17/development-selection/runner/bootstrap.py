"""Verify and extract the small input archive onto local scratch before imports."""

import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path


os.environ["SCREEN_STARTED_MONOTONIC"] = str(time.monotonic())
os.environ["HALO_CLAIMS_HF_HOME"] = "/tmp/halo-hf-cache"
os.environ["PYTHONUNBUFFERED"] = "1"
source = Path("/screen-package")
manifest = json.loads((source / "package.json").read_bytes())
destination = Path("/tmp/halo-screen-inputs")
destination.mkdir(mode=0o700)
archive = destination / "inputs.tar.gz"
shutil.copyfile(source / archive.name, archive)
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Input archive checksum mismatch")
with tarfile.open(archive, "r:gz") as bundle:
    bundle.extractall(destination, filter="data")
archive.unlink()
os.environ["PYTHONPATH"] = f"{destination / 'pilot'}:{destination / 'pilot/repo'}:{destination / 'runner'}"
os.execv(sys.executable, [sys.executable, str(destination / "runner/run_dev_comparison.py"), *sys.argv[1:]])
