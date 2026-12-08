"""Resume registered seed-17 GRPO from r7 checkpoint-30 on h200x8 up to step 150."""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, "/pilot")
os.environ.setdefault("HALO_CLAIMS_HF_HOME", "/tmp/halo-hf-cache")

from huggingface_hub import HfApi
from ruamel.yaml import YAML

import hf_ray_bootstrap as ray_boot
import run_hf_registered as reg
import seed17_runtime as runtime
from hf_checkpoint_publish import CheckpointPublisher
from hf_rollout_bundle import configure as configure_rollout_bundle


@contextmanager
def shared_ray_head_only(out: Path):
    """Start the bounded shared Ray head without re-running the 157s 128-actor probe."""
    shutil.rmtree(ray_boot.WORK, ignore_errors=True)
    shutil.rmtree(ray_boot.RAY_ROOT, ignore_errors=True)
    ray_boot.WORK.mkdir(parents=True, exist_ok=True)
    ray_boot.RAY_ROOT.mkdir(parents=True, exist_ok=True)
    env = {**runtime.runtime_env(), **ray_boot.RAY_LIMITS, "CUDA_VISIBLE_DEVICES": ""}
    head_log = out / "ray-head.log"
    with runtime.managed_process(
        [sys.executable, "/pilot/hf_ray_bootstrap.py", "head"], env, head_log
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
        print(f"Shared Ray head ready (fast resume): {json.dumps(info)}", flush=True)
        os.environ.update(ray_boot.RAY_LIMITS)
        os.environ["HALO_CLAIMS_RAY_ADDRESS"] = info["address"]
        yield info["address"]


def stage_resume_checkpoint_local(src: Path, dst: Path) -> None:
    """Copy resume adapter, optimizer shards, scheduler, RNG, and state (skipping 42GB merged weights)."""
    started = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for p in sorted(src.rglob("*"))
        if p.is_file() and not (p.parent == src and p.name.startswith("model-") and p.name.endswith(".safetensors"))
    ]
    total_gb = sum(p.stat().st_size for p in files) / (1024**3)
    print(f"Staging {len(files)} resume-state files ({total_gb:.2f} GiB) from {src} to {dst}", flush=True)

    def _copy(p: Path) -> None:
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_copy, files))
    print(f"Local resume checkpoint-30 staged in {time.monotonic() - started:.1f}s", flush=True)


def seed_token_accounting(resume_ckpt: Path, working_ckpt_dir: Path) -> None:
    src_dir = resume_ckpt / "ops-claims-token-accounting"
    dst_dir = working_ckpt_dir / "token-accounting"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for rank in range(4):
        name = f"rank-{rank}.jsonl"
        shutil.copyfile(src_dir / name, dst_dir / name)
    print("Seeded per-rank token-accounting ledgers for steps 1-30", flush=True)


def main() -> None:
    source_run_id = "seed-17-registered-v1-outcome-r7"
    run_id = "seed-17-registered-v1-outcome-r8-resume30"
    bucket = "simrendo/halo-claims-checkpoints"

    manifest = runtime.verify_inputs()
    if manifest.get("release_tag") != "ops-claims-registered-v1":
        raise ValueError("Expected staged inputs from the registered release")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY secret is missing")
    if os.environ.get("HF_JOB_GPU_COUNT") != "8":
        raise ValueError("Requires eight Hopper GPUs on one node")

    timeout = int(os.environ["HF_JOB_TIMEOUT"])
    api = HfApi()
    job = api.inspect_job(
        job_id=os.environ["HF_JOB_ID"], namespace=os.environ["HF_JOB_OWNER"]
    )
    start = time.monotonic() - max(
        0.0,
        (datetime.now(timezone.utc) - job.started_at).total_seconds()
        if job.started_at
        else 0.0,
    )
    os.environ.pop("HALO_CLAIMS_GATE_START", None)

    out = runtime.RESULTS / run_id
    out.mkdir(mode=0o700, exist_ok=True)

    with shared_ray_head_only(out):
        reg.mount_pinned_model()
        configure_rollout_bundle(runtime)

        src_ckpt = runtime.RESULTS / source_run_id / "checkpoints" / "checkpoint-30"
        resume_local = Path("/tmp/resume-source/checkpoint-30")
        stage_resume_checkpoint_local(src_ckpt, resume_local)

        yaml = YAML(typ="safe")
        args = yaml.load((runtime.ROOT / "outcome.yaml").read_text())
        args["eval_on_start"] = False
        args["resume_from_checkpoint"] = str(resume_local)
        args["ray_address"] = os.environ["HALO_CLAIMS_RAY_ADDRESS"]

        rollout_layout = [(8000 + i, str(4 + i)) for i in range(4)]
        args["rollout_sync_topology"] = "per_server"
        args["rollout_server_configs"] = [
            {"url": f"http://localhost:{port}", "group_port": 51216 + idx}
            for idx, (port, _) in enumerate(rollout_layout)
        ]

        with (
            TemporaryDirectory(prefix="halo-resume30-") as scratch_str,
            CheckpointPublisher(bucket, run_id, Path(scratch_str), args["save_total_limit"]) as publisher,
        ):
            working = Path(scratch_str)
            ckpt_dir = working / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            seed_token_accounting(resume_local, ckpt_dir)

            args["output_dir"] = str(ckpt_dir)
            with (out / "train.yaml").open("w") as handle:
                yaml.dump(args, handle)
            shutil.copyfile(runtime.ROOT / "manifest.json", out / "input-manifest.json")

            runtime.hardware_preflight(8)
            with ExitStack() as processes:
                servers = []
                for port, gpu in rollout_layout:
                    flags = runtime.serving_args(runtime.MODEL, port, 1, training=True)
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
                    str(runtime.ROOT / "account_grpo_tokens.py"),
                    str(out / "train.yaml"),
                ]
                # Leave 300s before HF hard timeout to flush the latest completed checkpoint cleanly.
                train_budget = max(60, timeout - int(time.monotonic() - start) - 300)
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
                (
                    int(p.name.rsplit("-", 1)[1]),
                    p,
                )
                for p in ckpt_dir.glob("checkpoint-*")
                if (p / "trainer_state.json").is_file()
            )
            if not completed:
                raise RuntimeError("No completed checkpoints were produced during resume")
            final_step, checkpoint = completed[-1]
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            weights = runtime.manifest_weights(checkpoint)
            summary = {
                "resumed_from": f"{source_run_id}/checkpoints/checkpoint-30",
                "checkpoint": str(out / "checkpoints" / checkpoint.name),
                "files": weights,
                "global_step": state["global_step"],
                "stopped_by_budget": stopped_by_budget,
                "elapsed_seconds": time.monotonic() - start,
                "log_history": state["log_history"],
            }
            if state["global_step"] == args["max_steps"]:
                summary["token_accounting"] = runtime.report_token_accounting(working, args)
            for receipt in working.glob("published-*.json"):
                shutil.copyfile(receipt, out / receipt.name)
            shutil.copytree(ckpt_dir / "token-accounting", out / "token-accounting", dirs_exist_ok=True)
            runtime.write_json(out / "training-summary.json", summary)
            print(
                f"Resume finished at step {state['global_step']} "
                f"({'budget stop' if stopped_by_budget else 'complete'}) "
                f"in {(time.monotonic() - start) / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
