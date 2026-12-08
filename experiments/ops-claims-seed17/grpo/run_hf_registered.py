"""Run the released seed-17 arm in the pinned Halo Jobs image."""

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import BucketFile, HfApi, snapshot_download

os.environ.setdefault("HALO_CLAIMS_HF_HOME", "/tmp/halo-hf-cache")

import seed17_runtime as runtime
from hf_checkpoint_publish import CheckpointPublisher
from hf_rollout_bundle import configure as configure_rollout_bundle


def stage_model(api, bucket):
    info = api.model_info(runtime.MODEL, revision=runtime.REVISION, files_metadata=True)
    if info.sha != runtime.REVISION:
        raise ValueError("The Hub resolved a different base-model revision")
    prefix = f"{runtime.REVISION}/snapshot"
    expected = {f"{prefix}/{entry.rfilename}": entry.size for entry in info.siblings}
    with TemporaryDirectory(prefix="halo-base-") as directory:
        local = Path(
            snapshot_download(
                runtime.MODEL, revision=runtime.REVISION, local_dir=directory
            )
        )
        upload = [(local / Path(key).relative_to(prefix), key) for key in expected]
        if {key: path.stat().st_size for path, key in upload} != expected:
            raise ValueError(
                "The downloaded model did not match the pinned Hub inventory"
            )
        api.batch_bucket_files(bucket, add=upload)
    actual = {
        entry.path: entry.size
        for entry in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
        if isinstance(entry, BucketFile)
    }
    if actual != expected:
        raise RuntimeError("The staged model did not match the pinned Hub inventory")
    manifest = {"model": runtime.MODEL, "revision": runtime.REVISION, "files": expected}
    api.batch_bucket_files(
        bucket, add=[(json.dumps(manifest).encode(), f"{runtime.REVISION}/ready.json")]
    )
    print(f"Staged and verified {runtime.MODEL}@{runtime.REVISION}", flush=True)


def mount_pinned_model(root=Path("/base-model")):
    started = time.monotonic()
    manifest = json.loads((root / runtime.REVISION / "ready.json").read_bytes())
    if (manifest["model"], manifest["revision"]) != (runtime.MODEL, runtime.REVISION):
        raise ValueError("The mounted checkpoint does not match the pinned model")
    if not manifest["files"] or any(
        (root / name).stat().st_size != size for name, size in manifest["files"].items()
    ):
        raise ValueError("The mounted model inventory is incomplete")
    cache = runtime.HF / "hub" / f"models--{runtime.MODEL.replace('/', '--')}"
    snapshot = cache / "snapshots" / runtime.REVISION
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    prefix = Path(runtime.REVISION) / "snapshot"
    inventory = {}
    for name, size in manifest["files"].items():
        relative = Path(name).relative_to(prefix)
        if ".." in relative.parts or relative == Path("."):
            raise ValueError("Invalid mounted model inventory path")
        inventory[relative] = size

    if snapshot.exists() and not snapshot.is_symlink():
        if any(
            (snapshot / name).is_symlink()
            or not (snapshot / name).is_file()
            or (snapshot / name).stat().st_size != size
            for name, size in inventory.items()
        ):
            raise ValueError("The existing local model snapshot is incomplete")
    else:
        total = sum(inventory.values())
        if shutil.disk_usage(snapshot.parent).free < total + 1024**3:
            raise RuntimeError("Insufficient local scratch for the pinned model")
        print(f"Copying {total / 1024**3:.2f} GiB of pinned model to {snapshot}", flush=True)
        # Copy once, sequentially, before starting any vLLM or trainer readers.
        # Never expose a partial snapshot or retain links back into the FUSE mount.
        with TemporaryDirectory(prefix=".model-stage-", dir=snapshot.parent) as work:
            staged = Path(work) / "snapshot"
            staged.mkdir()
            for name, size in inventory.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / prefix / name, target)
                if target.stat().st_size != size:
                    raise ValueError(f"The copied model file is incomplete: {name}")
                print(f"Staged {name} ({size / 1024**3:.2f} GiB)", flush=True)
            if snapshot.is_symlink():
                snapshot.unlink()
            staged.replace(snapshot)
    (cache / "refs").mkdir(exist_ok=True)
    (cache / "refs/main").write_text(runtime.REVISION)
    snapshot_download(
        runtime.MODEL,
        revision=runtime.REVISION,
        cache_dir=runtime.HF / "hub",
        local_files_only=True,
    )
    print(f"Local pinned model ready in {time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("preflight", "prestage", "rollout-preflight", "train", "reload"),
    )
    parser.add_argument("--run-id", default="seed-17-registered-v1-outcome")
    parser.add_argument(
        "--bucket", help="Private Hugging Face bucket in namespace/name format"
    )
    parser.add_argument(
        "--rollout-tp1", action="store_true", help="Use four single-GPU rollout servers"
    )
    parser.add_argument(
        "--rollout-bundle",
        action="store_true",
        help="Load the pinned vLLM runtime from the private mount",
    )
    parser.add_argument("--shared-ray", action="store_true", help="Use one preflighted CPU-only Ray cluster")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or not args.run_id.startswith("seed-17-"):
        parser.error("Use a seed-17 run ID with no directory components")

    if args.phase == "train" and args.shared_ray:
        from hf_ray_bootstrap import shared_ray

        if int(os.environ["HF_JOB_TIMEOUT"]) > 210 * 60 or os.environ.get("HF_JOB_GPU_COUNT") != "8":
            raise ValueError("Shared Ray training requires eight GPUs and at most 210 minutes")
        with shared_ray(runtime, args.run_id) as address:
            os.environ["HALO_CLAIMS_RAY_ADDRESS"] = address
            run(args)
    else:
        run(args)


def run(args):
    if args.phase == "preflight":
        if args.rollout_bundle:
            mount_pinned_model()
            configure_rollout_bundle(runtime)
        print(f"CPU preflight passed for {runtime.preflight()}", flush=True)
        return
    if args.phase == "prestage":
        if not args.bucket:
            parser.error("prestage requires --bucket")
        stage_model(HfApi(), args.bucket)
        return

    manifest = runtime.verify_inputs()
    if manifest.get("release_tag") != "ops-claims-registered-v1":
        raise ValueError("Expected staged inputs from the registered release")
    if args.phase == "rollout-preflight":
        mount_pinned_model()
        if args.rollout_bundle:
            configure_rollout_bundle(runtime)
        runtime.gpu_preflight()
        print("Pinned TP=1 rollout preflight passed", flush=True)
        return
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("The Jobs OpenRouter secret is missing")
    if args.phase == "reload":
        mount_pinned_model()
        if args.rollout_bundle:
            configure_rollout_bundle(runtime)
        summaries = runtime.reload_and_evaluate(args.run_id)
        print(f"Development reload checked for {', '.join(summaries)}", flush=True)
        return

    if not args.bucket:
        parser.error("train requires the private checkpoint --bucket")
    timeout = int(os.environ["HF_JOB_TIMEOUT"])
    if timeout > 210 * 60:
        raise ValueError("The registered training job has a 210-minute compute budget")
    if os.environ.get("HF_JOB_GPU_COUNT") != "8":
        raise ValueError("The registered run requires eight Hopper GPUs on one node")

    api = HfApi()
    job = api.inspect_job(
        job_id=os.environ["HF_JOB_ID"], namespace=os.environ["HF_JOB_OWNER"]
    )
    if job.started_at is None:
        raise RuntimeError("Hugging Face did not report the job start time")
    start = time.monotonic() - max(
        0, (datetime.now(timezone.utc) - job.started_at).total_seconds()
    )
    os.environ["HALO_CLAIMS_GATE_START"] = str(start)
    mount_pinned_model()
    if args.rollout_bundle:
        configure_rollout_bundle(runtime)
    remaining = timeout - int(time.monotonic() - start) - 120
    if remaining <= 180 * 60:
        raise RuntimeError(
            "Less than three hours remain after preparing the registered job"
        )
    config = json.loads((runtime.ROOT / "outcome.yaml").read_bytes())
    with (
        TemporaryDirectory(prefix="halo-registered-") as scratch,
        CheckpointPublisher(
            args.bucket, args.run_id, Path(scratch), config["save_total_limit"]
        ) as publisher,
    ):
        summary = runtime.train(
            args.run_id,
            remaining,
            publisher=publisher,
            rollout_tp=1 if args.rollout_tp1 else 2,
        )
    print(
        f"Recorded step {summary['global_step']} with "
        f"{summary['token_accounting']['loss_mask_tokens_total']} loss-mask tokens "
        f"({'complete' if summary['timing_gate']['continue_training'] else 'stopped at timing gate'})",
        flush=True,
    )


if __name__ == "__main__":
    main()
