# ruff: noqa: T201
"""Preflight Baseten Model API requester, upload runner, and launch 1x H200 second-requester check."""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token
from openai import OpenAI

HERE = Path(__file__).resolve().parent
ARTIFACTS_BUCKET = "simrendo/jobs-artifacts"
ARTIFACTS_PREFIX = "seed-17-holdout-eval-v1"
BASETEN_URL = "https://inference.baseten.co/v1"


def preflight_baseten(model: str) -> None:
    client = OpenAI(base_url=BASETEN_URL, api_key=os.environ["BASETEN_API_KEY"])
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK."}],
        max_tokens=16,
        temperature=0.0,
    )
    text = (resp.choices[0].message.content or "").strip()
    print(f"Baseten preflight OK ({model}): {text!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requester-model", default="zai-org/GLM-5.2")
    ap.add_argument("--limit", type=int, default=96)
    args = ap.parse_args()

    if not os.environ.get("BASETEN_API_KEY"):
        raise RuntimeError("Set BASETEN_API_KEY in your shell before running this launcher")

    preflight_baseten(args.requester_model)

    runner = HERE / "run_hf_holdout_baseten_req.py"
    if not runner.is_file():
        raise FileNotFoundError(f"Missing runner: {runner}")

    api = HfApi()
    print(f"Uploading {runner.name} to {ARTIFACTS_BUCKET}/{ARTIFACTS_PREFIX}...")
    api.batch_bucket_files(
        ARTIFACTS_BUCKET,
        add=[(runner, f"{ARTIFACTS_PREFIX}/{runner.name}")],
    )

    job = api.run_job(
        image="cr.hf.co/simrendo/halo-trainer:pinned",
        command=[
            "python",
            "/holdout-inputs/run_hf_holdout_baseten_req.py",
            "--requester-model",
            args.requester_model,
            "--limit",
            str(args.limit),
        ],
        flavor="h200",
        timeout="35m",
        labels={"name": "halo-seed17-holdout-baseten-req-v1"},
        secrets={
            "HF_TOKEN": get_token(),
            "BASETEN_API_KEY": os.environ["BASETEN_API_KEY"],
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
    meta = {
        "id": job.id,
        "name": "halo-seed17-holdout-baseten-req-v1",
        "url": job.url,
        "requester_model": args.requester_model,
        "limit_per_domain": args.limit,
    }
    (HERE / "hf-holdout-baseten-req-v1-job.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
