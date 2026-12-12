# ruff: noqa: T201
"""Run the four-arm development comparison without training or holdout access."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import seed17_runtime as runtime
from hf_ray_bootstrap import RAY_LIMITS
from hf_rollout_bundle import ROLLOUT_DIGEST, configure
from run_hf_registered import mount_pinned_model
from serving_identity import pin_inference_config, serving_flags

PACKAGE = Path(__file__).resolve().parent.parent
runtime.ROOT = PACKAGE / "pilot"
runtime.REPO = runtime.ROOT / "repo"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:2f429b0c33aa1839bf3c6d72ae60d30abb90e882463c6ff4ba128b72cb202927"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_plan():
    runtime.verify_inputs()
    plan = json.loads((PACKAGE / "comparison-plan.json").read_bytes())
    for domain, spec in plan["domains"].items():
        path = PACKAGE / "screen" / spec["file"]
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Development dataset digest mismatch: {domain}")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != spec["rows"]:
            raise ValueError(f"Development population mismatch: {domain}")
    return plan


def stage_checkpoint(variant):
    source = runtime.RESULTS / variant["source"]
    state = json.loads((source / "trainer_state.json").read_bytes())
    if state["global_step"] != variant["step"]:
        raise ValueError(f"Wrong checkpoint step for {variant['name']}")
    target = Path("/tmp/halo-dev-checkpoint")
    target.mkdir()
    files = [
        p for p in sorted(source.iterdir()) if p.is_file() and not p.name.startswith("optimizer") and p.suffix != ".pt"
    ]
    if shutil.disk_usage(target).free < sum(p.stat().st_size for p in files) + 1024**3:
        raise RuntimeError("Insufficient scratch for checkpoint staging")
    for path in files:
        shutil.copyfile(path, target / path.name)
        if path.stat().st_size != (target / path.name).stat().st_size:
            raise ValueError(f"Incomplete checkpoint copy: {path.name}")
    fingerprint = runtime.weights_fingerprint(target)
    if fingerprint != variant["expected_weights_sha256"]:
        raise ValueError(f"Checkpoint differs from saved reload receipt: {variant['name']}")
    return target, fingerprint


def remaining(started):
    seconds = int(205 * 60 - (time.monotonic() - started))
    if seconds < 1:
        raise TimeoutError("Development screen reached its 205-minute work limit")
    return seconds


def stop_work(signum, frame):
    raise TimeoutError("Development screen reached its process-wide 205-minute work limit")


def evaluate(plan, variant, fingerprint, destination, started):
    for domain, spec in plan["domains"].items():
        out = destination / domain
        command = [
            sys.executable,
            str(PACKAGE / "runner/traced_eval.py"),
            "--environment",
            "ops_claims",
            "--domain",
            domain,
            "--data",
            str(PACKAGE / "screen" / spec["file"]),
            "--prompt",
            "guided",
            "--decision-mode",
            "belief_rule",
            "--model",
            runtime.MODEL,
            "--checkpoint-id",
            f"sha256:{fingerprint}",
            "--serving-config-id",
            plan["common_serving_id"],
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
            str(out),
        ]
        write_json(out / "command.json", command)
        print(f"EVALUATING {variant['name']} {domain} n={spec['rows']}", flush=True)
        with (out / "eval.log").open("wb") as log:
            subprocess.run(
                command,
                cwd=runtime.REPO,
                env=runtime.runtime_env(),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=remaining(started),
            )
        print(f"COMPLETED {variant['name']} {domain}", flush=True)


def run_screen(plan, out, started):
    os.environ.update(RAY_LIMITS)
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Missing requester API credential")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], text=True
    )
    rows = devices.strip().splitlines()
    if len(rows) != 1 or "H200" not in rows[0] or int(rows[0].split(",")[1].split()[0]) < 68000:
        raise RuntimeError(f"Expected one free H200: {devices}")
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    if int(mem["MemAvailable"].split()[0]) < 64 * 1024**2:
        raise RuntimeError("Less than 64 GiB host RAM available")
    if shutil.disk_usage("/tmp").free < 160 * 1024**3:
        raise RuntimeError("Less than 160 GiB local scratch available")
    subprocess.run(["df", "-h", "/tmp"], check=True)
    subprocess.run(["free", "-h"], check=True)
    mount_pinned_model()
    base = runtime.hardware_preflight(1)
    configure(runtime)
    common_flags = serving_flags(runtime, "<local-weights>", base)
    serving = {
        "image": IMAGE,
        "rollout_image_digest": ROLLOUT_DIGEST,
        "flags": common_flags,
        "dev_mode": False,
        "gpu": devices.split(",")[0].strip(),
        "template_sha256": digest(runtime.REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"),
        "tool_parser_sha256": digest(runtime.VLLM_OPT / "gpt_oss_text_tool_parser.py"),
        "reasoning_parser_sha256": digest(runtime.VLLM_OPT / "gpt_oss_reasoning_parser.py"),
        "source_sha256": json.loads((runtime.ROOT / "manifest.json").read_bytes())["source_sha256"],
        "model_config_sha256": digest(base / "config.json"),
        "tokenizer_sha256": {path.name: digest(path) for path in base.glob("*token*.json")},
    }
    plan["common_serving_id"] = "sha256:" + hashlib.sha256(json.dumps(serving, sort_keys=True).encode()).hexdigest()
    write_json(out / "common-serving.json", serving)
    write_json(out / "comparison-plan.json", plan)
    base_fingerprint = runtime.weights_fingerprint(base)
    for variant in plan["variants"]:
        remaining(started)
        local, fingerprint = (base, base_fingerprint) if variant["name"] == "base" else stage_checkpoint(variant)
        sidecars = (
            pin_inference_config(base, local)
            if local != base
            else {"served_config_sha256": digest(base / "config.json")}
        )
        destination = out / variant["name"]
        flags = serving_flags(runtime, local, base)
        if flags[1:] != common_flags[1:]:
            raise ValueError("Serving configuration changed across variants")
        write_json(
            destination / "serving.json",
            {**serving, "flags": flags, "weights_sha256": fingerprint, "variant": variant, "sidecars": sidecars},
        )
        try:
            with runtime.managed_process(
                runtime.rollout_command(flags),
                {**runtime.runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "0"},
                destination / "vllm.log",
            ) as process:
                runtime.wait_for_servers([(8000, process)], timeout=min(600, remaining(started)))
                evaluate(plan, variant, fingerprint, destination, started)
        finally:
            if local != base:
                shutil.rmtree(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    plan = verify_plan()
    if args.check_only:
        subprocess.run(
            ["ruff", "check", "--isolated", "--select", "E,F", "--ignore", "E501", str(PACKAGE / "runner")], check=True
        )
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(PACKAGE / "runner"), "-p", "test_*.py", "-v"],
            cwd=runtime.REPO,
            env={**runtime.runtime_env(), "PYTHONPATH": f"{PACKAGE / 'runner'}:{runtime.REPO}"},
            check=True,
        )
        subprocess.run(
            [sys.executable, str(PACKAGE / "runner/integration_check.py")],
            cwd=runtime.REPO,
            env={**runtime.runtime_env(), "PYTHONPATH": f"{PACKAGE / 'runner'}:{runtime.REPO}"},
            check=True,
        )
        print("CPU_CHECK_PASSED", flush=True)
        return
    started = float(os.environ["SCREEN_STARTED_MONOTONIC"])
    signal.signal(signal.SIGALRM, stop_work)
    signal.alarm(remaining(started))
    out = runtime.RESULTS / args.run_id
    out.mkdir(exist_ok=False)
    write_json(out / "comparison-plan.json", plan)
    status = {"state": "running", "run_id": args.run_id}
    write_json(out / "status.json", status)
    try:
        run_screen(plan, out, started)
        status["state"] = "completed"
    except Exception as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.alarm(0)
        status["elapsed_seconds"] = time.monotonic() - started
        write_json(out / "status.json", status)
        subprocess.run(
            [sys.executable, str(PACKAGE / "runner/dev_report.py"), str(out)],
            cwd=runtime.REPO,
            env={**runtime.runtime_env(), "PYTHONPATH": f"{PACKAGE / 'runner'}:{runtime.REPO}"},
            check=True,
            timeout=120,
        )
    print("DEVELOPMENT_SCREEN_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
