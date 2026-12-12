# ruff: noqa: T201
"""Upload sealed holdout inputs to private simrendo/jobs-artifacts and launch 1x H200 final holdout eval."""

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

HERE = Path(__file__).resolve().parent
DEV_ROOT = HERE.parents[1]
TRACED_EVAL = HERE.parents[2] / "halo/experiments/ops-claims-seed17/development-selection/runner/traced_eval.py"
HB02 = DEV_ROOT / "holdout-batch-02"
HB01 = DEV_ROOT / "holdout-batch-01"

ARTIFACTS_BUCKET = "simrendo/jobs-artifacts"
ARTIFACTS_PREFIX = "seed-17-holdout-eval-v1"


def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Set OPENROUTER_API_KEY in your shell before running this launcher")

    uploads = [
        (HERE / "run_hf_holdout.py", f"{ARTIFACTS_PREFIX}/run_hf_holdout.py"),
        (TRACED_EVAL, f"{ARTIFACTS_PREFIX}/traced_eval.py"),
        (HB02 / "cases.yaml", f"{ARTIFACTS_PREFIX}/holdout-batch-02-cases.yaml"),
        (HB02 / "grading.yaml", f"{ARTIFACTS_PREFIX}/holdout-batch-02-grading.yaml"),
        (HB01 / "cases.yaml", f"{ARTIFACTS_PREFIX}/holdout-batch-01-cases.yaml"),
        (HB01 / "grading.yaml", f"{ARTIFACTS_PREFIX}/holdout-batch-01-grading.yaml"),
    ]
    for local_path, _ in uploads:
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing required upload file: {local_path}")

    api = HfApi()
    print(f"Uploading {len(uploads)} files to private bucket {ARTIFACTS_BUCKET}/{ARTIFACTS_PREFIX}...")
    api.batch_bucket_files(ARTIFACTS_BUCKET, add=uploads)

    job = api.run_job(
        image="cr.hf.co/simrendo/halo-trainer:pinned",
        command=["python", "/holdout-inputs/run_hf_holdout.py"],
        flavor="h200",
        timeout="75m",
        labels={"name": "halo-seed17-holdout-eval-v1"},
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
                mount_path="/holdout-inputs",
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
    meta = {"id": job.id, "name": "halo-seed17-holdout-eval-v1", "url": job.url}
    (HERE / "hf-holdout-eval-v1-job.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
