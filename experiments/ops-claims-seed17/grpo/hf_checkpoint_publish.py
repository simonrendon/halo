"""Persist complete local checkpoints asynchronously to a private HF bucket."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from huggingface_hub import BucketFile, HfApi

PUBLISH_TIMEOUT_SECONDS = 15 * 60


def _publish(api, bucket, run_id, scratch, step, keep):
    started = time.monotonic()
    checkpoint = f"checkpoint-{step}"
    directory = scratch / "publish" / checkpoint
    prefix = f"{run_id}/checkpoints/{checkpoint}"
    marker = directory / "trainer_state.json"
    files = {
        f"{prefix}/{path.relative_to(directory).as_posix()}": path
        for path in directory.rglob("*")
        if path.is_file() and path != marker
    }
    api.batch_bucket_files(bucket, add=[(path, key) for key, path in files.items()])
    actual = {
        entry.path: entry.size
        for entry in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
        if isinstance(entry, BucketFile)
    }
    if actual != {key: path.stat().st_size for key, path in files.items()}:
        raise RuntimeError(
            f"Published checkpoint {step} failed the file-size validation"
        )
    api.batch_bucket_files(bucket, add=[(marker, f"{prefix}/trainer_state.json")])

    previous = sorted(
        int(path.stem.rsplit("-", 1)[1]) for path in scratch.glob("published-*.json")
    )
    if len(previous) >= keep:
        old = f"{run_id}/checkpoints/checkpoint-{previous[-keep]}"
        obsolete = [
            entry.path
            for entry in api.list_bucket_tree(bucket, prefix=old, recursive=True)
            if isinstance(entry, BucketFile)
        ]
        if obsolete:
            api.batch_bucket_files(bucket, delete=obsolete)

    temporary = scratch / f"published-{step}.tmp"
    temporary.write_text(json.dumps({"seconds": time.monotonic() - started}) + "\n")
    temporary.replace(scratch / f"published-{step}.json")
    shutil.rmtree(directory)


class CheckpointPublisher:
    def __init__(self, bucket, run_id, scratch, limit):
        self.bucket = bucket
        self.run_id = run_id
        self.scratch = scratch
        self.limit = limit
        self.submitted = set()
        self.pending = deque()
        self.process = None
        self.deadline = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def submit_completed(self):
        if self.process is not None:
            status = self.process.poll()
            if status is None and time.monotonic() >= self.deadline:
                raise TimeoutError("Checkpoint publication exceeded 15 minutes")
            if status:
                raise RuntimeError(
                    f"Checkpoint publication exited with status {status}"
                )
            if status == 0:
                self.process = None

        checkpoints = (self.scratch / "checkpoints").glob("checkpoint-*")
        for path in sorted(
            checkpoints, key=lambda path: int(path.name.rsplit("-", 1)[1])
        ):
            step = int(path.name.rsplit("-", 1)[1])
            if step in self.submitted or not (path / "trainer_state.json").is_file():
                continue
            staged = self.scratch / "publish" / path.name
            shutil.copytree(path, staged, copy_function=os.link)
            ledger = staged / "ops-claims-token-accounting"
            ledger.mkdir()
            for rank in range(4):
                name = f"rank-{rank}.jsonl"
                source = self.scratch / "checkpoints" / "token-accounting" / name
                with source.open() as lines, (ledger / name).open("w") as target:
                    for line in lines:
                        if not line.endswith("\n") or json.loads(line)["step"] > step:
                            break
                        target.write(line)
            self.submitted.add(step)
            self.pending.append(step)

        if self.process is None and self.pending:
            step = self.pending.popleft()
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    self.bucket,
                    self.run_id,
                    str(self.scratch),
                    str(step),
                    str(self.limit),
                ]
            )
            self.deadline = time.monotonic() + PUBLISH_TIMEOUT_SECONDS

    def finish(self):
        self.submit_completed()
        while self.process is not None or self.pending:
            time.sleep(2)
            self.submit_completed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bucket")
    parser.add_argument("run_id")
    parser.add_argument("scratch", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("limit", type=int)
    args = parser.parse_args()
    _publish(HfApi(), args.bucket, args.run_id, args.scratch, args.step, args.limit)
