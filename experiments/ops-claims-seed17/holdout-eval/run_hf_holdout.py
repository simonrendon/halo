# ruff: noqa: T201
"""Evaluate the 4 locked Halo finalists on sealed holdout-batch-02 (384 cases) and holdout-batch-01 (12 cases)."""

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

HOLDOUT_INPUTS = Path("/holdout-inputs")
OUT_RUN_ID = "seed-17-holdout-eval-v1"
CONCURRENCY = "12"

VARIANTS = [
    {
        "name": "sft-checkpoint-82",
        "step": 82,
        "kind": "checkpoint",
        "source": "seed-17-sft-v1/checkpoints/checkpoint-82",
        "expected_weights_sha256": "0ecfef5e83caa565a76701d26d2ad9dd5225667b5f0c3c64287e9d66c9e9ab03",
    },
    {
        "name": "sft-checkpoint-164",
        "step": 164,
        "kind": "checkpoint",
        "source": "seed-17-sft-v1/checkpoints/checkpoint-164",
        "expected_weights_sha256": "cd57f990ac68bc581d3fb8a195dc7beb8d306d26d167a604356c45ecad05dbf4",
    },
    {
        "name": "grpo-checkpoint-120",
        "step": 120,
        "kind": "checkpoint",
        "source": "seed-17-registered-v1-outcome-r8-resume30/checkpoints/checkpoint-120",
        "expected_weights_sha256": "28363d6a7521c17d1bc1a7bf7f5365c51e35210011201959b98016ef12d8f5c8",
    },
    {
        "name": "base",
        "step": None,
        "kind": "base",
        "source": None,
        "expected_weights_sha256": "9bcbe233e7452cfe639d1a1cd2792c5fccf23223d71b62ced887bffe384b2237",
    },
]

BATCHES = [
    {
        "name": "holdout-batch-02",
        "cases": "holdout-batch-02-cases.yaml",
        "grading": "holdout-batch-02-grading.yaml",
        "cases_sha256": "c3d53679446803656010d1a929459bf3a945e5f0d4dc8900bdb84cf3c787eab8",
        "grading_sha256": "f725610f34600fd65c6cdc864f7f4ae95b4cc1cce91aa6b1a58bec39e6f86b36",
        "prior": "0.5",
        "domains": ["refunds", "access"],
    },
    {
        "name": "holdout-batch-01",
        "cases": "holdout-batch-01-cases.yaml",
        "grading": "holdout-batch-01-grading.yaml",
        "cases_sha256": "5e2ac1d48990ed67ba5fcf3f56fbb21991f24543236c16fa492f9a2c98abaa96",
        "grading_sha256": "0a25d23654fcfa6300e3e39fc88ca24e603565e5300f063af6da0340288acb25",
        "prior": "0.5",
        "domains": ["refunds", "access"],
    },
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

    for batch in BATCHES:
        cases_path = HOLDOUT_INPUTS / batch["cases"]
        grading_path = HOLDOUT_INPUTS / batch["grading"]
        if digest(cases_path) != batch["cases_sha256"]:
            raise ValueError(f"Cases digest mismatch for {batch['name']}")
        if digest(grading_path) != batch["grading_sha256"]:
            raise ValueError(f"Grading digest mismatch for {batch['name']}")

    configure_rollout_bundle(runtime)
    out = runtime.RESULTS / OUT_RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    runtime.write_json(out / "status.json", {"state": "running", "run_id": OUT_RUN_ID})

    all_summaries = {}
    try:
        for variant in VARIANTS:
            vname = variant["name"]
            dest_root = out / vname
            dest_root.mkdir(parents=True, exist_ok=True)
            all_summaries[vname] = {}

            pending = []
            for batch in BATCHES:
                bname = batch["name"]
                all_summaries[vname][bname] = {}
                for domain in batch["domains"]:
                    summary_file = dest_root / bname / domain / "summary.json"
                    if summary_file.is_file():
                        print(f"SKIP {vname} {bname}/{domain} (already completed)", flush=True)
                        all_summaries[vname][bname][domain] = json.loads(summary_file.read_text())["overall"]
                    else:
                        pending.append((batch, domain))

            if not pending:
                print(f"All batches already complete for {vname}", flush=True)
                continue

            if variant["kind"] == "base":
                src_dir = Path("/base-model") / runtime.REVISION / "snapshot"
            else:
                src_dir = runtime.RESULTS / variant["source"]
                state = json.loads((src_dir / "trainer_state.json").read_bytes())
                if state.get("global_step") != variant["step"]:
                    raise ValueError(f"Wrong step for {vname}: {state.get('global_step')}")

            local_ckpt = Path(f"/tmp/{vname}")
            stage_checkpoint_local(src_dir, local_ckpt)
            try:
                fingerprint = runtime.weights_fingerprint(local_ckpt)
                if fingerprint != variant["expected_weights_sha256"]:
                    raise ValueError(f"Weights digest mismatch for {vname}: {fingerprint}")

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
                runtime.write_json(dest_root / "serving.json", serving)

                env = {**runtime.runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "0"}
                with runtime.managed_process(runtime.rollout_command(flags), env, dest_root / "vllm.log") as proc:
                    runtime.wait_for_servers([(8000, proc)], timeout=420)
                    print(f"vLLM ready for {vname}", flush=True)
                    for batch, domain in pending:
                        bname = batch["name"]
                        dest = dest_root / bname / domain
                        cmd = [
                            sys.executable,
                            str(HOLDOUT_INPUTS / "traced_eval.py"),
                            "--environment",
                            "ops_claims",
                            "--domain",
                            domain,
                            "--data",
                            str(HOLDOUT_INPUTS / batch["cases"]),
                            "--authored-grading",
                            str(HOLDOUT_INPUTS / batch["grading"]),
                            "--authored-prior",
                            batch["prior"],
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
                            CONCURRENCY,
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
                        print(f"EVALUATING {vname} {bname}/{domain}", flush=True)
                        subprocess.run(cmd, cwd=runtime.REPO, env=runtime.runtime_env(), check=True, timeout=1800)
                        overall = json.loads((dest / "summary.json").read_text())["overall"]
                        all_summaries[vname][bname][domain] = overall
                        print(
                            f"COMPLETED {vname} {bname}/{domain}: "
                            f"util={overall['utility']:.3f} harm={overall['harmful']:.3f} "
                            f"brier={overall['brier']:.3f} ece={overall['ece']:.3f} "
                            f"evid={overall['evidence_coverage']:.3f} "
                            f"api_fail={overall['api_failure_rate']:.3f}",
                            flush=True,
                        )
            finally:
                shutil.rmtree(local_ckpt, ignore_errors=True)

        runtime.write_json(out / "holdout-eval-summary.json", all_summaries)
        runtime.write_json(
            out / "status.json",
            {
                "state": "completed",
                "run_id": OUT_RUN_ID,
                "elapsed_seconds": round(time.monotonic() - started, 1),
            },
        )
        print("HOLDOUT_EVAL_COMPLETE=" + json.dumps(all_summaries), flush=True)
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
