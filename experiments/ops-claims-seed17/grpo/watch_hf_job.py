# ruff: noqa: T201
"""Poll a Hugging Face Job every minute and report changes only."""

import argparse
import time

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namespace")
    parser.add_argument("job_id")
    parser.add_argument("--timeout", type=int, default=5 * 60 * 60)
    args = parser.parse_args()

    api = HfApi()
    deadline = time.monotonic() + args.timeout
    terminal = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}
    previous_stage = None
    while time.monotonic() < deadline:
        job = api.inspect_job(job_id=args.job_id, namespace=args.namespace)
        stage = getattr(job.status.stage, "value", job.status.stage)
        if stage != previous_stage:
            print(stage, flush=True)
            previous_stage = stage
        if stage in terminal:
            return 0 if stage == "COMPLETED" else 1
        time.sleep(max(0, min(60, deadline - time.monotonic())))

    print("Monitoring timed out. The remote job can still be inspected by ID.", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
