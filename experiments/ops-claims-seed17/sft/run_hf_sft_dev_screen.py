# ruff: noqa: T201
"""Evaluate SFT checkpoint-82 and checkpoint-164 on the 300-case combined dev screen with tool_trace."""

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

SCREEN_INPUTS = Path("/sft-screen")
SFT_RUN_ID = "seed-17-sft-v1"
OUT_RUN_ID = "seed-17-sft-v1-dev-screen"

VARIANTS = [
    {
        "name": "sft-checkpoint-82",
        "step": 82,
        "source": f"{SFT_RUN_ID}/checkpoints/checkpoint-82",
        "expected_weights_sha256": "0ecfef5e83caa565a76701d26d2ad9dd5225667b5f0c3c64287e9d66c9e9ab03",
    },
    {
        "name": "sft-checkpoint-164",
        "step": 164,
        "source": f"{SFT_RUN_ID}/checkpoints/checkpoint-164",
        "expected_weights_sha256": "cd57f990ac68bc581d3fb8a195dc7beb8d306d26d167a604356c45ecad05dbf4",
    },
]

DOMAINS = [
    ("refunds", "refunds-combined-dev.jsonl", 100, "0b6424c4aa5f7593516ad0bc706d61d64f32c71f5bc944eee7e25d14b070dbd9"),
    ("access", "access-combined-dev.jsonl", 200, "b37b72b9c47063b57311f16ee7a01bee6254b8a58fb5962967bc86fa037f1373"),
]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_checkpoint_local(src: Path, dst: Path) -> None:
    started = time.monotonic()
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    files = [
        p for p in sorted(src.iterdir()) if p.is_file() and not p.name.startswith("optimizer") and p.suffix != ".pt"
    ]
    total_gb = sum(p.stat().st_size for p in files) / (1024**3)
    print(f"Staging {len(files)} files ({total_gb:.2f} GiB) from {src.name}", flush=True)

    def _copy(p: Path) -> None:
        shutil.copyfile(p, dst / p.name)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_copy, files))
    print(f"Staged {src.name} in {time.monotonic() - started:.1f}s", flush=True)


def main() -> None:
    started = time.monotonic()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY secret is missing")

    for domain, fname, expected_n, expected_sha in DOMAINS:
        p = SCREEN_INPUTS / fname
        if digest(p) != expected_sha:
            raise ValueError(f"Dev dataset digest mismatch for {domain}")
        rows = [line for line in p.read_text().splitlines() if line.strip()]
        if len(rows) != expected_n:
            raise ValueError(f"Expected {expected_n} rows for {domain}, got {len(rows)}")

    configure_rollout_bundle(runtime)
    out = runtime.RESULTS / OUT_RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    runtime.write_json(out / "status.json", {"state": "running", "run_id": OUT_RUN_ID})

    all_summaries = {}
    try:
        for variant in VARIANTS:
            src_ckpt = runtime.RESULTS / variant["source"]
            state = json.loads((src_ckpt / "trainer_state.json").read_bytes())
            if state.get("global_step") != variant["step"]:
                raise ValueError(f"Wrong step for {variant['name']}: {state.get('global_step')}")

            local_ckpt = Path(f"/tmp/{variant['name']}")
            stage_checkpoint_local(src_ckpt, local_ckpt)
            try:
                fingerprint = runtime.weights_fingerprint(local_ckpt)
                if fingerprint != variant["expected_weights_sha256"]:
                    raise ValueError(f"Weights digest mismatch for {variant['name']}: {fingerprint}")

                flags = runtime.serving_args(str(local_ckpt), 8000, 1, training=False)
                serving = {
                    "runtime": "pinned Halo vLLM 0.32.0",
                    "flags": flags,
                    "dev_mode": False,
                    "variant": variant,
                    "checkpoint_sha256": fingerprint,
                    "template_sha256": digest(runtime.REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"),
                }
                serving_id = "sha256:" + hashlib.sha256(json.dumps(serving, sort_keys=True).encode()).hexdigest()
                dest_root = out / variant["name"]
                dest_root.mkdir(parents=True, exist_ok=True)
                runtime.write_json(dest_root / "serving.json", serving)

                env = {**runtime.runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "0"}
                with runtime.managed_process(runtime.rollout_command(flags), env, dest_root / "vllm.log") as proc:
                    runtime.wait_for_servers([(8000, proc)], timeout=420)
                    print(f"vLLM ready for {variant['name']}", flush=True)
                    all_summaries[variant["name"]] = {}
                    for domain, fname, expected_n, _ in DOMAINS:
                        dest = dest_root / domain
                        cmd = [
                            sys.executable,
                            str(SCREEN_INPUTS / "traced_eval.py"),
                            "--environment",
                            "ops_claims",
                            "--domain",
                            domain,
                            "--data",
                            str(SCREEN_INPUTS / fname),
                            "--prompt",
                            "guided",
                            "--decision-mode",
                            "belief_rule",
                            "--model",
                            runtime.MODEL,
                            "--checkpoint-id",
                            f"sha256:{fingerprint}",
                            "--serving-config-id",
                            serving_id,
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
                            "--samples",
                            "1",
                            "--customer-backend",
                            "llm",
                            "--customer-model",
                            runtime.REQUESTER,
                            "--customer-base-url",
                            runtime.REQUESTER_URL,
                            "--customer-temperature",
                            "0.7",
                            "--max-customer-turns",
                            "8",
                            "--failure-policy",
                            "include",
                            "--out",
                            str(dest),
                        ]
                        print(f"EVALUATING {variant['name']} {domain} n={expected_n}", flush=True)
                        subprocess.run(cmd, cwd=runtime.REPO, env=runtime.runtime_env(), check=True, timeout=1200)
                        overall = json.loads((dest / "summary.json").read_text())["overall"]
                        all_summaries[variant["name"]][domain] = overall
                        print(
                            f"COMPLETED {variant['name']} {domain}: util={overall['utility']:.3f} harm={overall['harmful']:.3f} brier={overall['brier']:.3f} evid={overall['evidence_coverage']:.3f}",
                            flush=True,
                        )
            finally:
                shutil.rmtree(local_ckpt, ignore_errors=True)

        runtime.write_json(out / "sft-dev-summary.json", all_summaries)
        runtime.write_json(
            out / "status.json",
            {"state": "completed", "run_id": OUT_RUN_ID, "elapsed_seconds": round(time.monotonic() - started, 1)},
        )
        print("SFT_DEV_SCREEN_COMPLETE=" + json.dumps(all_summaries), flush=True)
    except Exception as error:
        runtime.write_json(
            out / "status.json",
            {
                "state": "failed",
                "run_id": OUT_RUN_ID,
                "error": str(error),
                "elapsed_seconds": round(time.monotonic() - started, 1),
            },
        )
        raise


if __name__ == "__main__":
    main()
