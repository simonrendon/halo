# ruff: noqa: T201
"""Package the explicit development inputs and submit a bounded HF check or screen."""

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, Volume

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "hf-inputs-ray-async-cleanup"
SCREEN = ROOT.parents[2] / "combined-development/screen"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:2f429b0c33aa1839bf3c6d72ae60d30abb90e882463c6ff4ba128b72cb202927"
RUN_ID = "seed-17-development-selection-20261206-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package():
    manifest = json.loads((PILOT / "manifest.json").read_bytes())
    plan = json.loads((ROOT / "comparison-plan.json").read_bytes())
    destination = ROOT / "package"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="halo-dev-package-") as directory:
        work = Path(directory)
        files = [(PILOT / "manifest.json", "pilot/manifest.json")]
        for base, section, prefix in (
            (PILOT, "input_sha256", "pilot"),
            (PILOT / "repo", "source_files", "pilot/repo"),
        ):
            for name, expected in manifest[section].items():
                path = base / name
                if digest(path) != expected:
                    raise ValueError(f"Pinned input changed: {name}")
                files.append((path, f"{prefix}/{name}"))
        for domain, spec in plan["domains"].items():
            path = SCREEN / spec["file"]
            if digest(path) != spec["sha256"]:
                raise ValueError(f"Development input changed: {domain}")
            files.append((path, f"screen/{path.name}"))
            fixture = ROOT / f"reload-curve/evaluation-step120/{domain}/episodes.jsonl"
            files.append((fixture, f"fixtures/{domain}/episodes.jsonl"))
        files.append((ROOT / "comparison-plan.json", "comparison-plan.json"))
        files.extend(
            (path, str(path.relative_to(ROOT))) for path in sorted((ROOT / "config-fixtures").glob("*/config.json"))
        )
        files.extend((path, f"runner/{path.name}") for path in sorted((ROOT / "runner").glob("*.py")))
        inventory = {}
        for path, name in files:
            if ".env" in Path(name).parts or "holdout" in name.lower():
                raise ValueError("Disallowed file in development package")
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            inventory[name] = digest(target)
        archive = destination / "inputs.tar.gz"
        with (
            archive.open("wb") as output,
            gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=1, mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as bundle,
        ):
            for name in sorted(inventory):
                path = work / name
                entry = bundle.gettarinfo(str(path), arcname=name)
                entry.mtime = entry.uid = entry.gid = 0
                entry.uname = entry.gname = ""
                entry.mode = 0o644
                with path.open("rb") as stream:
                    bundle.addfile(entry, stream)
    shutil.copyfile(ROOT / "runner/bootstrap.py", destination / "bootstrap.py")
    info = {
        "archive_sha256": digest(archive),
        "archive_size": archive.stat().st_size,
        "bootstrap_sha256": digest(destination / "bootstrap.py"),
        "files": inventory,
    }
    (destination / "package.json").write_text(json.dumps(info, indent=2) + "\n")
    return destination, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("package", "cpu", "screen"))
    parser.add_argument("--attempt", default="v1")
    args = parser.parse_args()
    destination, info = package()
    print(json.dumps({key: info[key] for key in ("archive_sha256", "archive_size")}), flush=True)
    if args.phase == "package":
        return
    receipt = ROOT / f"hf-{args.phase}-{args.attempt}-job.json"
    if receipt.exists():
        raise RuntimeError("Receipt already exists; inspect the existing job")
    api = HfApi()
    if args.phase == "screen":
        cpu_receipts = list(ROOT.glob("hf-cpu-*-job.json"))
        passed = [
            json.loads(path.read_text())
            for path in cpu_receipts
            if json.loads(path.read_text()).get("passed_archive_sha256") == info["archive_sha256"]
        ]
        if not any(
            api.inspect_job(job_id=receipt["id"], namespace="simrendo").status.stage == "COMPLETED"
            for receipt in passed
        ):
            raise RuntimeError("This exact archive lacks a recorded successful CPU check")
        if list(api.list_bucket_tree("simrendo/halo-claims-checkpoints", prefix=RUN_ID, recursive=True)):
            raise RuntimeError("Development output prefix already exists")
        if any(
            job.status.stage in ("RUNNING", "STARTING", "SCHEDULING") for job in api.list_jobs(namespace="simrendo")
        ):
            raise RuntimeError("Another HF job is active")
    for bucket in ("simrendo/jobs-artifacts", "simrendo/halo-claims-checkpoints"):
        if not api.bucket_info(bucket).private:
            raise RuntimeError(f"Expected a private bucket: {bucket}")
    volume = api.sync_job_volume(
        destination,
        "/screen-package",
        remote_name=f"halo-dev-selection-{info['archive_sha256'][:12]}",
        namespace="simrendo",
        read_only=True,
    )
    volumes = [volume]
    command = ["python", "/screen-package/bootstrap.py", "--run-id", RUN_ID]
    secrets = {}
    if args.phase == "cpu":
        command.append("--check-only")
    else:
        volumes += [
            Volume(type="bucket", source="simrendo/halo-claims-base-model", mount_path="/base-model", read_only=True),
            Volume(
                type="bucket", source="simrendo/halo-claims-checkpoints", mount_path="/pilot-results", read_only=False
            ),
        ]
        secrets = {name: os.environ[name] for name in ("HF_TOKEN", "OPENROUTER_API_KEY")}
    flavor, timeout = ("cpu-basic", "10m") if args.phase == "cpu" else ("h200", "210m")
    spec = {
        "image": IMAGE,
        "command": command,
        "flavor": flavor,
        "timeout": timeout,
        "volumes": [dataclasses.asdict(volume) for volume in volumes],
        "secret_names": list(secrets),
        "archive_sha256": info["archive_sha256"],
        "run_id": RUN_ID,
    }
    (ROOT / f"hf-{args.phase}-{args.attempt}-spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    job = api.run_job(
        image=IMAGE,
        command=command,
        flavor=flavor,
        timeout=timeout,
        name=f"halo-dev-selection-{args.phase}-{args.attempt}",
        namespace="simrendo",
        volumes=volumes,
        secrets=secrets,
    )
    result = {
        "id": job.id,
        "url": job.url,
        "status": job.status.stage,
        "run_id": RUN_ID,
        "archive_sha256": info["archive_sha256"],
        "created_at": str(job.created_at),
    }
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
