# ruff: noqa: T201
"""Upload SFT dev-screen inputs and launch 1x H200 300-case eval for SFT checkpoints 82 and 164."""

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

HERE = Path(__file__).resolve().parent
DEV_SEL = HERE.parent / "seed-17-outcome/development-selection"
SCREEN = HERE.parents[1] / "combined-development/screen"
ARTIFACTS_BUCKET = "simrendo/jobs-artifacts"
ARTIFACTS_PREFIX = "seed-17-sft-v1-dev-screen"


def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Set OPENROUTER_API_KEY in your shell before running this launcher")
    api = HfApi()
    uploads = [
        (HERE / "run_hf_sft_dev_screen.py", f"{ARTIFACTS_PREFIX}/run_hf_sft_dev_screen.py"),
        (DEV_SEL / "runner/traced_eval.py", f"{ARTIFACTS_PREFIX}/traced_eval.py"),
        (SCREEN / "refunds-combined-dev.jsonl", f"{ARTIFACTS_PREFIX}/refunds-combined-dev.jsonl"),
        (SCREEN / "access-combined-dev.jsonl", f"{ARTIFACTS_PREFIX}/access-combined-dev.jsonl"),
    ]
    print(f"Uploading {len(uploads)} files to {ARTIFACTS_BUCKET}/{ARTIFACTS_PREFIX}...")
    api.batch_bucket_files(ARTIFACTS_BUCKET, add=uploads)
    job = api.run_job(
        image="cr.hf.co/simrendo/halo-trainer:pinned",
        command=["python", "/sft-screen/run_hf_sft_dev_screen.py"],
        flavor="h200",
        timeout="45m",
        labels={"name": "halo-seed17-sft-v1-dev-screen"},
        secrets={
            "HF_TOKEN": get_token(),
            "OPENROUTER_API_KEY": os.environ["OPENROUTER_API_KEY"],
        },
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
                mount_path="/sft-screen",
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
    meta = {"id": job.id, "name": "halo-seed17-sft-v1-dev-screen", "url": job.url}
    (HERE / "hf-sft-v1-dev-screen-job.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
