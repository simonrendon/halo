#!/usr/bin/env python3
# ruff: noqa: PLC0415, T201
"""Run hosted ceiling baselines (Nebius gpt-oss-120b, Meta muse-spark-1.3, optional Baseten Model API)
on sealed holdout-batch-02 (384 cases) and holdout-batch-01 (12 cases) from your Mac ($0 HF GPU).

Uses the exact frozen Ops Claims evaluator (`eval_ops_arena.py`) + `traced_eval.py` and matched
Haiku requester (`anthropic/claude-haiku-5.5` via OpenRouter).

Example:
    python run_hosted_holdout.py
    python run_hosted_holdout.py --baseten-model deepseek-ai/DeepSeek-V3.2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path("/Users/simonrendon/workspace/halo-comp")
REPO = ROOT / "halo"
DEV_ROOT = ROOT / "ops-claims-development"
TRACED_DIR = REPO / "experiments" / "ops-claims-seed17" / "development-selection" / "runner"
DEFAULT_OUT = DEV_ROOT / "registered" / "holdout-eval" / "hosted-results"

REQUESTER_MODEL = "anthropic/claude-haiku-5.5"
REQUESTER_URL = "https://openrouter.ai/api/v1"
REQUESTER_KEY_ENV = "OPENROUTER_API_KEY"

BATCHES = [
    {
        "name": "holdout-batch-02",
        "cases": DEV_ROOT / "holdout-batch-02" / "cases.yaml",
        "grading": DEV_ROOT / "holdout-batch-02" / "grading.yaml",
        "cases_sha256": "c3d53679446803656010d1a929459bf3a945e5f0d4dc8900bdb84cf3c787eab8",
        "grading_sha256": "f725610f34600fd65c6cdc864f7f4ae95b4cc1cce91aa6b1a58bec39e6f86b36",
        "prior": "0.5",
        "domains": ["refunds", "access"],
    },
    {
        "name": "holdout-batch-01",
        "cases": DEV_ROOT / "holdout-batch-01" / "cases.yaml",
        "grading": DEV_ROOT / "holdout-batch-01" / "grading.yaml",
        "cases_sha256": "5e2ac1d48990ed67ba5fcf3f56fbb21991f24543236c16fa492f9a2c98abaa96",
        "grading_sha256": "0a25d23654fcfa6300e3e39fc88ca24e603565e5300f063af6da0340288acb25",
        "prior": "0.5",
        "domains": ["refunds", "access"],
    },
]

ARMS = {
    "gpt-oss-120b": {
        "model": "openai/gpt-oss-120b",
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "api_key_env": "NEBIUS_API_KEY",
        "extra_body": '{"reasoning_effort":"low"}',
        "provider": "nebius-token-factory",
        "temperature": 1.0,
        "max_tokens": 4096,
    },
    "muse-spark-1.3": {
        "model": "muse-spark-1.3",
        "base_url": "https://api.meta.ai/v1",
        "api_key_env": "MODEL_API_KEY",
        "extra_body": "",
        "provider": "meta-model-api",
        "temperature": 1.0,
        "max_tokens": 4096,
    },
}


def install_lightweight_halo_stub() -> None:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    if str(TRACED_DIR) not in sys.path:
        sys.path.insert(0, str(TRACED_DIR))
    if "halo" not in sys.modules:
        pkg = types.ModuleType("halo")
        pkg.__path__ = [str(REPO / "halo")]
        sys.modules["halo"] = pkg
    if "transformers" not in sys.modules:
        tf = types.ModuleType("transformers")
        tf.__path__ = []
        tf.AutoTokenizer = object
        sys.modules["transformers"] = tf
    if "halo.checkpoint.format" not in sys.modules:
        ckpt_pkg = types.ModuleType("halo.checkpoint")
        ckpt_pkg.__path__ = [str(REPO / "halo" / "checkpoint")]
        ckpt_fmt = types.ModuleType("halo.checkpoint.format")
        ckpt_fmt.DEFAULT_MAX_SHARD_SIZE = "5GB"
        sys.modules["halo.checkpoint"] = ckpt_pkg
        sys.modules["halo.checkpoint.format"] = ckpt_fmt


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_batches() -> None:
    for b in BATCHES:
        if sha256_file(b["cases"]) != b["cases_sha256"]:
            raise ValueError(f"Cases SHA-256 mismatch for {b['name']}")
        if sha256_file(b["grading"]) != b["grading_sha256"]:
            raise ValueError(f"Grading SHA-256 mismatch for {b['name']}")


def run_single(
    arm: dict,
    batch: dict,
    domain: str,
    dest: Path,
    *,
    concurrency: int,
    limit: int,
) -> dict:
    import traced_eval

    from scripts.environments.inference import eval_ops_arena as driver

    dest.mkdir(parents=True, exist_ok=True)
    extra_body = arm["extra_body"]

    serving_meta = {
        "provider": arm["provider"],
        "base_url": arm["base_url"],
        "model": arm["model"],
        "temperature": arm["temperature"],
        "max_tokens": arm["max_tokens"],
        "extra_body": json.loads(extra_body) if extra_body else None,
        "requester_model": REQUESTER_MODEL,
        "requester_url": REQUESTER_URL,
    }
    serving_id = "sha256:" + hashlib.sha256(json.dumps(serving_meta, sort_keys=True).encode()).hexdigest()
    checkpoint_id = f"hosted:{arm['provider']}:{arm['model']}"
    (dest / "serving.json").write_text(json.dumps(serving_meta, indent=2) + "\n")

    argv = [
        "traced_eval.py",
        "--environment",
        "ops_claims",
        "--domain",
        domain,
        "--data",
        str(batch["cases"]),
        "--authored-grading",
        str(batch["grading"]),
        "--authored-prior",
        batch["prior"],
        "--prompt",
        "guided",
        "--decision-mode",
        "belief_rule",
        "--model",
        arm["model"],
        "--checkpoint-id",
        checkpoint_id,
        "--serving-config-id",
        serving_id,
        "--base-url",
        arm["base_url"],
        "--api-key-env",
        arm["api_key_env"],
        "--temperature",
        str(arm["temperature"]),
        "--max-tokens",
        str(arm["max_tokens"]),
        "--max-turns",
        "20",
        "--concurrency",
        str(concurrency),
        "--samples",
        "1",
        "--customer-backend",
        "llm",
        "--customer-model",
        REQUESTER_MODEL,
        "--customer-base-url",
        REQUESTER_URL,
        "--customer-api-key-env",
        REQUESTER_KEY_ENV,
        "--customer-temperature",
        "0.7",
        "--max-customer-turns",
        "8",
        "--failure-policy",
        "include",
        "--out",
        str(dest),
    ]
    if extra_body:
        argv.extend(["--extra-body", extra_body])
    if limit > 0:
        argv.extend(["--limit", str(limit)])

    journal = dest / "completed-episodes-journal.jsonl"
    if journal.exists():
        journal.unlink()

    orig_run_episode = driver.run_episode
    orig_argv = sys.argv
    try:
        traced_eval.install_trace_capture(driver, journal)
        sys.argv = argv
        driver.main()
    finally:
        driver.run_episode = orig_run_episode
        sys.argv = orig_argv

    return json.loads((dest / "summary.json").read_text())["overall"]


def _fmt(val) -> str:
    return f"{val:.3f}" if isinstance(val, (int, float)) else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS.keys()),
        default=list(ARMS.keys()),
        help="Built-in hosted ceiling arms to evaluate (default: gpt-oss-120b muse-spark-1.3)",
    )
    ap.add_argument(
        "--baseten-model",
        default="",
        help="Optional Baseten Model API model ID (uses BASETEN_API_KEY + https://inference.baseten.co/v1)",
    )
    ap.add_argument(
        "--batches",
        nargs="+",
        choices=["holdout-batch-02", "holdout-batch-01"],
        default=["holdout-batch-02", "holdout-batch-01"],
    )
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    selected_arms = {k: ARMS[k] for k in args.arms}
    if args.baseten_model:
        slug = "baseten-" + args.baseten_model.split("/")[-1].lower().replace(" ", "-")
        selected_arms[slug] = {
            "model": args.baseten_model,
            "base_url": "https://inference.baseten.co/v1",
            "api_key_env": "BASETEN_API_KEY",
            "extra_body": "",
            "provider": "baseten-model-api",
            "temperature": 1.0,
            "max_tokens": 4096,
        }

    missing = []
    if not os.environ.get(REQUESTER_KEY_ENV):
        missing.append(REQUESTER_KEY_ENV)
    for arm in selected_arms.values():
        if not os.environ.get(arm["api_key_env"]):
            missing.append(arm["api_key_env"])
    if missing:
        raise SystemExit(f"Missing required environment variable(s): {', '.join(sorted(set(missing)))}")

    verify_batches()
    install_lightweight_halo_stub()

    out_root = args.out if args.limit == 0 else args.out / f"smoke-n{args.limit}"
    out_root.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    combined: dict = {}
    for arm_name, arm in selected_arms.items():
        combined[arm_name] = {}
        for batch in BATCHES:
            bname = batch["name"]
            if bname not in args.batches:
                continue
            combined[arm_name][bname] = {}
            for domain in batch["domains"]:
                dest = out_root / arm_name / bname / domain
                summary_path = dest / "summary.json"
                if summary_path.is_file() and not args.force:
                    existing = json.loads(summary_path.read_text())["overall"]
                    if existing.get("api_failure_rate", 1.0) < 1.0:
                        print(f"[SKIP] {arm_name} {bname}/{domain}", flush=True)
                        combined[arm_name][bname][domain] = existing
                        continue
                    print(f"[RETRY] {arm_name} {bname}/{domain} (previous run had 100% API failures)", flush=True)
                print(f"\n=== RUNNING {arm_name} ({arm['model']}) on {bname}/{domain} ===", flush=True)
                t0 = time.monotonic()
                overall = run_single(arm, batch, domain, dest, concurrency=args.concurrency, limit=args.limit)
                combined[arm_name][bname][domain] = overall
                print(
                    f"[DONE] {arm_name} {bname}/{domain} in {time.monotonic() - t0:.1f}s | "
                    f"util={_fmt(overall.get('utility'))} harm={_fmt(overall.get('harmful'))} "
                    f"brier={_fmt(overall.get('brier'))} ece={_fmt(overall.get('ece'))} "
                    f"evid={_fmt(overall.get('evidence_coverage'))} api_fail={_fmt(overall.get('api_failure_rate'))}",
                    flush=True,
                )

    summary_file = out_root / "hosted-holdout-summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "limit": args.limit,
                "arms": combined,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved combined hosted holdout summary to {summary_file}")


if __name__ == "__main__":
    main()
