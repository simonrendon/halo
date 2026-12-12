# ruff: noqa: T201
"""Run 1-epoch Halo LoRA SFT on 1x H200 with local NVMe staging and HF bucket publish."""

import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "/pilot")
os.environ.setdefault("HALO_CLAIMS_HF_HOME", "/tmp/halo-hf-cache")

import run_hf_registered as reg
import seed17_runtime as runtime
from huggingface_hub import BucketFile, HfApi
from ruamel.yaml import YAML

SFT_INPUTS = Path("/sft-inputs")
RUN_ID = "seed-17-sft-v1"
BUCKET = "simrendo/halo-claims-checkpoints"
EXPECTED_STEPS = (82, 164)


def publish_dir(api: HfApi, local_dir: Path, bucket_prefix: str) -> float:
    started = time.monotonic()
    files = {
        f"{bucket_prefix}/{p.relative_to(local_dir).as_posix()}": p
        for p in sorted(local_dir.rglob("*"))
        if p.is_file()
    }
    api.batch_bucket_files(BUCKET, add=[(p, k) for k, p in files.items()])
    actual = {
        e.path: e.size
        for e in api.list_bucket_tree(BUCKET, prefix=bucket_prefix, recursive=True)
        if isinstance(e, BucketFile)
    }
    expected = {k: p.stat().st_size for k, p in files.items()}
    if actual != expected:
        raise RuntimeError(f"Bucket upload verification failed for {bucket_prefix}")
    return time.monotonic() - started


def main() -> None:
    started = time.monotonic()
    out = runtime.RESULTS / RUN_ID
    out.mkdir(mode=0o700, exist_ok=True)

    reg.mount_pinned_model()
    runtime.hardware_preflight(1)

    shutil.copyfile(SFT_INPUTS / "sft.jsonl", Path("/tmp/sft.jsonl"))
    sft_sha = hashlib.sha256(Path("/tmp/sft.jsonl").read_bytes()).hexdigest()
    print(f"Staged /tmp/sft.jsonl (sha256={sft_sha})", flush=True)

    scratch = Path("/tmp/sft-scratch")
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "checkpoints").mkdir(parents=True, exist_ok=True)

    yaml = YAML(typ="safe")
    config = yaml.load((SFT_INPUTS / "sft.yaml").read_text())
    config["dataset"] = "/tmp/sft.jsonl"
    config["output_dir"] = str(scratch / "checkpoints")
    train_yaml = scratch / "train.yaml"
    with train_yaml.open("w") as handle:
        yaml.dump(config, handle)
    shutil.copyfile(train_yaml, out / "train.yaml")

    train_started = time.monotonic()
    log_path = out / "trainer.log"
    with runtime.managed_process(
        [sys.executable, "scripts/training/sft.py", str(train_yaml)],
        runtime.runtime_env(),
        log_path,
    ) as child:
        with log_path.open() as read:
            while child.poll() is None:
                chunk = read.read()
                if chunk:
                    print(chunk, end="", flush=True)
                time.sleep(5)
            chunk = read.read()
            if chunk:
                print(chunk, end="", flush=True)
        if child.returncode:
            raise RuntimeError(f"Halo SFT exited with code {child.returncode}")
    train_seconds = time.monotonic() - train_started
    print(f"Halo SFT completed in {train_seconds / 60:.1f} min", flush=True)

    api = HfApi()
    checkpoints_summary = {}
    for step in EXPECTED_STEPS:
        ckpt = scratch / "checkpoints" / f"checkpoint-{step}"
        state = json.loads((ckpt / "trainer_state.json").read_text())
        if state.get("global_step") != step:
            raise ValueError(f"Expected global_step={step}, got {state.get('global_step')}")
        updates = [r for r in state["log_history"] if "loss" in r]
        if not updates or any(not math.isfinite(r["loss"]) for r in updates):
            raise ValueError(f"Non-finite or missing loss in checkpoint-{step}")
        weights = runtime.manifest_weights(ckpt)
        pub_s = publish_dir(api, ckpt, f"{RUN_ID}/checkpoints/checkpoint-{step}")
        print(f"Published checkpoint-{step} in {pub_s:.1f}s", flush=True)
        checkpoints_summary[str(step)] = {
            "global_step": step,
            "weights_sha256": runtime.weights_fingerprint(ckpt),
            "files": weights,
            "publish_seconds": round(pub_s, 1),
            "last_loss": updates[-1]["loss"],
            "last_grad_norm": updates[-1].get("grad_norm"),
        }

    summary = {
        "run_id": RUN_ID,
        "sft_dataset_sha256": sft_sha,
        "train_seconds": round(train_seconds, 1),
        "total_elapsed_seconds": round(time.monotonic() - started, 1),
        "checkpoints": checkpoints_summary,
    }
    runtime.write_json(out / "sft-summary.json", summary)
    print("SFT_RUN_COMPLETE=" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
