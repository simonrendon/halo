#!/usr/bin/env python3
"""Warm-start Halo calibrated GRPO from merged sft-82 weights on an 8-GPU node (Baseten or HF Jobs).

1. Ensures `/pilot` (registered inputs + Halo runtime helpers + `refunds/hf` dataset) is present,
   downloading from `simrendo/jobs-artifacts/hf-inputs-ray-async-cleanup-outcome-r7` via `HfApi`
   when running off-HF (e.g., Baseten).
2. Stages `seed-17-sft-v1/checkpoints/checkpoint-82` locally to `/tmp/sft-82-init` (verifying its
   exact weights SHA-256 `0ecfef5e...`).
3. Starts 4 vLLM rollout servers on GPUs 4-7 and a bounded shared Ray head, trains on GPUs 0-3
   with `calibrated-grpo-from-sft82.yaml` (`calibration_weight=0.5`, `tool_error_penalty=0.15`,
   `beta=0.015`, `lr=2e-6`, `max_steps=90`, `save_steps=15`), and publishes every completed
   checkpoint + `training-summary.json` back to `simrendo/halo-claims-checkpoints`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import BucketFile, HfApi
from ruamel.yaml import YAML

ARTIFACTS_BUCKET = "simrendo/jobs-artifacts"
PILOT_PREFIX = "hf-inputs-ray-async-cleanup-outcome-r7"
CHECKPOINTS_BUCKET = "simrendo/halo-claims-checkpoints"
SFT_SOURCE = "seed-17-sft-v1/checkpoints/checkpoint-82"
SFT_EXPECTED_SHA256 = "0ecfef5e83caa565a76701d26d2ad9dd5225667b5f0c3c64287e9d66c9e9ab03"
RUN_ID = os.environ.get("HALO_CAL_GRPO_RUN_ID", "seed-17-sft82-calibrated-grpo-v1")
PILOT_DIR = Path(os.environ.get("HALO_PILOT_DIR", "/pilot"))
CONFIG_PATH = Path(
    os.environ.get(
        "HALO_CAL_GRPO_CONFIG",
        str(Path(__file__).resolve().parent / "calibrated-grpo-from-sft82.yaml"),
    )
)
LOCAL_SFT_INIT = Path("/tmp/sft-82-init")

os.environ.setdefault("HALO_CLAIMS_HF_HOME", "/tmp/halo-hf-cache")


def download_bucket_prefix(
    api: HfApi,
    bucket: str,
    prefix: str,
    dst: Path,
    *,
    skip_fn=None,
) -> None:
    """Download all files under `prefix` in a private HF bucket to `dst` using HfApi."""
    started = time.monotonic()
    entries = [
        e
        for e in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
        if isinstance(e, BucketFile)
    ]
    prefix_slash = prefix.rstrip("/") + "/"
    pairs: list[tuple[str, Path]] = []
    total_bytes = 0
    for e in entries:
        rel = e.path[len(prefix_slash) :] if e.path.startswith(prefix_slash) else e.path
        if skip_fn and skip_fn(rel):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        pairs.append((e.path, target))
        total_bytes += getattr(e, "size", 0) or 0
    if not pairs:
        raise FileNotFoundError(f"No files found in hf://buckets/{bucket}/{prefix}")
    print(
        f"Downloading {len(pairs)} files ({total_bytes / (1024**3):.2f} GiB) "
        f"from {bucket}/{prefix} -> {dst}",
        flush=True,
    )
    api.download_bucket_files(bucket, pairs)
    print(f"Downloaded {prefix} in {time.monotonic() - started:.1f}s", flush=True)


def ensure_pilot_inputs(api: HfApi) -> None:
    """Ensure `/pilot` has the registered Halo helpers and `refunds/hf` dataset."""
    if (PILOT_DIR / "seed17_runtime.py").is_file() and (PILOT_DIR / "refunds" / "hf").is_dir():
        print(f"Using pre-staged pilot inputs at {PILOT_DIR}", flush=True)
        return
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    download_bucket_prefix(api, ARTIFACTS_BUCKET, PILOT_PREFIX, PILOT_DIR)


def stage_sft82_local(api: HfApi, runtime, dst: Path) -> str:
    """Stage merged sft-82 weights locally from mounted bucket or HfApi and verify SHA-256."""
    started = time.monotonic()
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)

    mounted_src = runtime.RESULTS / SFT_SOURCE
    if mounted_src.is_dir():
        files = [
            p
            for p in sorted(mounted_src.iterdir())
            if p.is_file() and not p.name.startswith("optimizer") and p.suffix != ".pt"
        ]
        total_gb = sum(p.stat().st_size for p in files) / (1024**3)
        print(f"Staging {len(files)} sft-82 files ({total_gb:.2f} GiB) from mounted bucket", flush=True)

        def _copy(p: Path) -> None:
            shutil.copyfile(p, dst / p.name)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_copy, files))
    else:
        download_bucket_prefix(
            api,
            CHECKPOINTS_BUCKET,
            SFT_SOURCE,
            dst,
            skip_fn=lambda rel: rel.startswith("optimizer") or rel.endswith(".pt") or "/" in rel,
        )

    fingerprint = runtime.weights_fingerprint(dst)
    if fingerprint != SFT_EXPECTED_SHA256:
        raise ValueError(
            f"sft-82 weights SHA-256 mismatch: got {fingerprint}, expected {SFT_EXPECTED_SHA256}"
        )
    print(f"Staged & verified sft-82 ({fingerprint[:12]}...) in {time.monotonic() - started:.1f}s", flush=True)
    return fingerprint


def resolve_train_budget_seconds(start_mono: float) -> int:
    """Compute clean training budget leaving 300s to flush completed checkpoints."""
    raw_timeout = os.environ.get("HALO_TRAIN_BUDGET_SECONDS") or os.environ.get("HF_JOB_TIMEOUT")
    total_budget = int(raw_timeout) if raw_timeout else 7200
    return max(300, total_budget - int(time.monotonic() - start_mono) - 300)


def main() -> None:
    start = time.monotonic()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY secret is missing")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN secret is missing (required for HF bucket sync)")
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Missing calibrated GRPO config: {CONFIG_PATH}")

    api = HfApi()
    ensure_pilot_inputs(api)

    if str(PILOT_DIR) not in sys.path:
        sys.path.insert(0, str(PILOT_DIR))

    import hf_ray_bootstrap as ray_boot
    import seed17_runtime as runtime
    from hf_checkpoint_publish import CheckpointPublisher
    from hf_rollout_bundle import configure as configure_rollout_bundle

    @contextmanager
    def shared_ray_head_only(out: Path):
        shutil.rmtree(ray_boot.WORK, ignore_errors=True)
        shutil.rmtree(ray_boot.RAY_ROOT, ignore_errors=True)
        ray_boot.WORK.mkdir(parents=True, exist_ok=True)
        ray_boot.RAY_ROOT.mkdir(parents=True, exist_ok=True)
        env = {**runtime.runtime_env(), **ray_boot.RAY_LIMITS, "CUDA_VISIBLE_DEVICES": ""}
        head_log = out / "ray-head.log"
        with runtime.managed_process(
            [sys.executable, str(PILOT_DIR / "hf_ray_bootstrap.py"), "head"], env, head_log
        ) as proc:
            deadline = time.monotonic() + 120
            ready = ray_boot.WORK / "ready.json"
            while not ready.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(f"Shared Ray head exited with code {proc.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared Ray head did not become ready in 120s")
                time.sleep(1)
            info = json.loads(ready.read_text())
            print(f"Shared Ray head ready: {json.dumps(info)}", flush=True)
            os.environ.update(ray_boot.RAY_LIMITS)
            os.environ["HALO_CLAIMS_RAY_ADDRESS"] = info["address"]
            yield info["address"]

    out_base = runtime.RESULTS if runtime.RESULTS.is_dir() else Path("/tmp/halo-results")
    out = out_base / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HALO_CLAIMS_GATE_START", None)

    with shared_ray_head_only(out):
        sft_sha = stage_sft82_local(api, runtime, LOCAL_SFT_INIT)
        configure_rollout_bundle(runtime)

        yaml = YAML(typ="safe")
        args = yaml.load(CONFIG_PATH.read_text())
        args["model_name_or_path"] = str(LOCAL_SFT_INIT)
        args["dataset"] = str(PILOT_DIR / "refunds" / "hf")
        args["ray_address"] = os.environ["HALO_CLAIMS_RAY_ADDRESS"]

        rollout_layout = [(8000 + i, str(4 + i)) for i in range(4)]
        args["rollout_sync_topology"] = "per_server"
        args["rollout_server_configs"] = [
            {"url": f"http://localhost:{port}", "group_port": 51216 + idx}
            for idx, (port, _) in enumerate(rollout_layout)
        ]

        with (
            TemporaryDirectory(prefix="halo-cal-grpo-") as scratch_str,
            CheckpointPublisher(
                CHECKPOINTS_BUCKET, RUN_ID, Path(scratch_str), args["save_total_limit"]
            ) as publisher,
        ):
            working = Path(scratch_str)
            ckpt_dir = working / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            args["output_dir"] = str(ckpt_dir)

            with (out / "train.yaml").open("w") as handle:
                yaml.dump(args, handle)

            runtime.hardware_preflight(8)
            with ExitStack() as processes:
                servers = []
                for port, gpu in rollout_layout:
                    flags = runtime.serving_args(str(LOCAL_SFT_INIT), port, 1, training=True)
                    env = {
                        **runtime.runtime_env(rollout=True),
                        "CUDA_VISIBLE_DEVICES": gpu,
                        "VLLM_SERVER_DEV_MODE": "1",
                    }
                    proc = processes.enter_context(
                        runtime.managed_process(
                            runtime.rollout_command(flags), env, out / f"vllm-{port}.log"
                        )
                    )
                    servers.append((port, proc))
                runtime.wait_for_servers(servers)
                runtime.write_json(
                    out / "replica-preflight.json",
                    runtime.verify_rollout_replicas(port for port, _ in servers),
                )

                command = [
                    "torchrun",
                    "--standalone",
                    "--nproc_per_node=4",
                    str(PILOT_DIR / "account_grpo_tokens.py"),
                    str(out / "train.yaml"),
                ]
                train_budget = resolve_train_budget_seconds(start)
                stopped_by_budget = False
                try:
                    runtime.run_training_command(
                        command,
                        out,
                        train_budget,
                        publisher=publisher,
                        gate_deadline=float("inf"),
                    )
                except TimeoutError:
                    stopped_by_budget = True
                    print("Reached clean budget stop; flushing completed checkpoints.", flush=True)

            publisher.finish()
            completed = sorted(
                (int(p.name.rsplit("-", 1)[1]), p)
                for p in ckpt_dir.glob("checkpoint-*")
                if (p / "trainer_state.json").is_file()
            )
            if not completed:
                raise RuntimeError("No completed checkpoints were produced")
            final_step, checkpoint = completed[-1]
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            weights = runtime.manifest_weights(checkpoint)
            summary = {
                "run_id": RUN_ID,
                "warm_start_from": SFT_SOURCE,
                "warm_start_weights_sha256": sft_sha,
                "checkpoint": str(out / "checkpoints" / checkpoint.name),
                "files": weights,
                "global_step": state["global_step"],
                "max_steps": args["max_steps"],
                "stopped_by_budget": stopped_by_budget,
                "elapsed_seconds": round(time.monotonic() - start, 1),
                "log_history": state["log_history"],
            }
            for receipt in working.glob("published-*.json"):
                shutil.copyfile(receipt, out / receipt.name)
            shutil.copytree(ckpt_dir / "token-accounting", out / "token-accounting", dirs_exist_ok=True)
            runtime.write_json(out / "training-summary.json", summary)

            # Always persist metadata receipts to the HF bucket (required when running on Baseten).
            upload_items = [
                (out / "training-summary.json", f"{RUN_ID}/training-summary.json"),
                (out / "train.yaml", f"{RUN_ID}/train.yaml"),
                (out / "replica-preflight.json", f"{RUN_ID}/replica-preflight.json"),
            ]
            api.batch_bucket_files(CHECKPOINTS_BUCKET, add=upload_items)
            print(
                f"Calibrated GRPO finished at step {state['global_step']} "
                f"({'budget stop' if stopped_by_budget else 'complete'}) "
                f"in {(time.monotonic() - start) / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
