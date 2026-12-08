"""Reload and evaluate r7 checkpoint-30 on 1x H200 with local NVMe weight staging."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/pilot")
os.environ.setdefault("HALO_CLAIMS_HF_HOME", "/tmp/halo-hf-cache")

import seed17_runtime as runtime
from hf_rollout_bundle import configure as configure_rollout_bundle


def stage_checkpoint_local(src: Path, dst: Path) -> None:
    started = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for p in sorted(src.iterdir())
        if p.is_file() and not p.name.startswith("optimizer") and not p.name.endswith(".pt")
    ]
    total_gb = sum(p.stat().st_size for p in files) / (1024**3)
    print(f"Staging {len(files)} inference files ({total_gb:.2f} GiB) to {dst}", flush=True)

    def _copy(p: Path) -> None:
        shutil.copyfile(p, dst / p.name)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_copy, files))
    print(f"Local checkpoint-30 staged in {time.monotonic() - started:.1f}s", flush=True)


def main() -> None:
    run_id = "seed-17-registered-v1-outcome-r7"
    step = 30
    runtime.verify_inputs()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY secret is missing")

    configure_rollout_bundle(runtime)
    out = runtime.RESULTS / run_id
    src_ckpt = out / "checkpoints" / f"checkpoint-{step}"
    state = json.loads((src_ckpt / "trainer_state.json").read_bytes())
    if state.get("global_step") != step:
        raise ValueError(f"Expected global_step={step}, found {state.get('global_step')}")

    local_ckpt = Path(f"/tmp/checkpoint-{step}")
    stage_checkpoint_local(src_ckpt, local_ckpt)

    config = json.loads((runtime.ROOT / "outcome.yaml").read_text())
    environment = config["environment_kwargs"]
    decision_mode = environment.get("decision_mode", "agent")

    flags = runtime.serving_args(str(local_ckpt), 8000, 1, training=False)
    env = {**runtime.runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "0"}
    eval_root = out / f"evaluation-step{step}"
    eval_root.mkdir(parents=True, exist_ok=True)

    with runtime.managed_process(
        runtime.rollout_command(flags), env, eval_root / "reload-vllm.log"
    ) as process:
        fingerprint = runtime.weights_fingerprint(local_ckpt)
        serving = {
            "runtime": "pinned Halo vLLM 0.32.0",
            "flags": flags,
            "dev_mode": False,
            "checkpoint_step": step,
            "checkpoint_sha256": fingerprint,
            "template_sha256": hashlib.sha256(
                (runtime.REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_bytes()
            ).hexdigest(),
        }
        serving_id = hashlib.sha256(
            json.dumps(serving, sort_keys=True).encode()
        ).hexdigest()
        runtime.write_json(eval_root / "reload-serving.json", serving)
        runtime.wait_for_servers([(8000, process)], timeout=300)
        print("vLLM server ready for checkpoint-30", flush=True)

        summaries = {}
        for domain in ("refunds", "access"):
            destination = eval_root / domain
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.environments.inference.eval_ops_arena",
                    "--environment",
                    "ops_claims",
                    "--domain",
                    domain,
                    "--data",
                    str(runtime.ROOT / f"{domain}-pilot-dev.jsonl"),
                    "--prompt",
                    environment["prompt"],
                    "--decision-mode",
                    decision_mode,
                    "--model",
                    runtime.MODEL,
                    "--checkpoint-id",
                    f"sha256:{fingerprint}",
                    "--serving-config-id",
                    f"sha256:{serving_id}",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--temperature",
                    "1.0",
                    "--max-tokens",
                    "4096",
                    "--extra-body",
                    '{"reasoning_effort":"low"}',
                    "--max-turns",
                    "20",
                    "--concurrency",
                    "8",
                    "--customer-backend",
                    "llm",
                    "--customer-model",
                    runtime.REQUESTER,
                    "--customer-base-url",
                    runtime.REQUESTER_URL,
                    "--out",
                    str(destination),
                ],
                cwd=runtime.REPO,
                env=runtime.runtime_env(),
                check=True,
                timeout=360,
            )
            summaries[domain] = json.loads((destination / "summary.json").read_text())[
                "overall"
            ]
        runtime.write_json(eval_root / "evaluation-summary.json", summaries)
        print("STEP30_EVAL_SUMMARY=" + json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
