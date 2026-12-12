# ruff: noqa: T201
"""Sync SFT inputs to simrendo/jobs-artifacts and launch 1-epoch Halo SFT on 1x H200."""

import json
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

HERE = Path(__file__).resolve().parent
SFT_JSONL = HERE.parents[1] / "runs/sft-refunds-train-20261204T012930Z/prepared/sft.jsonl"
ARTIFACTS_BUCKET = "simrendo/jobs-artifacts"
ARTIFACTS_PREFIX = "seed-17-sft-v1"


def main() -> None:
    if not SFT_JSONL.is_file():
        raise FileNotFoundError(SFT_JSONL)
    api = HfApi()
    print(f"Uploading sft.yaml, run_hf_sft.py, and {SFT_JSONL.name} to {ARTIFACTS_BUCKET}/{ARTIFACTS_PREFIX}...")
    api.batch_bucket_files(
        ARTIFACTS_BUCKET,
        add=[
            (HERE / "sft.yaml", f"{ARTIFACTS_PREFIX}/sft.yaml"),
            (HERE / "run_hf_sft.py", f"{ARTIFACTS_PREFIX}/run_hf_sft.py"),
            (SFT_JSONL, f"{ARTIFACTS_PREFIX}/sft.jsonl"),
        ],
    )
    job = api.run_job(
        image="cr.hf.co/simrendo/halo-trainer:pinned",
        command=["python", "/sft-inputs/run_hf_sft.py"],
        flavor="h200",
        timeout="45m",
        labels={"name": "halo-seed17-sft-v1"},
        secrets={"HF_TOKEN": get_token()},
        volumes=[
            Volume(
                type="bucket",
                source=ARTIFACTS_BUCKET,
                mount_path="/pilot",
                read_only=True,
                path="hf-inputs-ray-async-cleanup-outcome-r7",
            ),
            Volume(
                type="bucket",
                source=ARTIFACTS_BUCKET,
                mount_path="/sft-inputs",
                read_only=True,
                path=ARTIFACTS_PREFIX,
            ),
            Volume(
                type="bucket",
                source="simrendo/halo-claims-base-model",
                mount_path="/base-model",
                read_only=True,
            ),
            Volume(
                type="bucket",
                source="simrendo/halo-claims-checkpoints",
                mount_path="/pilot-results",
                read_only=False,
            ),
        ],
    )
    meta = {"id": job.id, "name": "halo-seed17-sft-v1", "url": job.url}
    (HERE / "hf-sft-v1-job.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
