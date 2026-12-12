#!/usr/bin/env python3
# ruff: noqa: PLC0415, T201
"""Run hosted ceiling baselines (Nebius gpt-oss-120b, Meta muse-spark-1.3) on the 300-case dev screen.

Uses the exact frozen Ops Claims evaluator (`eval_ops_arena.py`) wrapped with `traced_eval.py`
so every episode preserves `tool_trace`, `completed-episodes-journal.jsonl`, `episodes.jsonl`,
and `summary.json` in the same schema as the 6-arm local/HF dev screens.

Example:
    # 1) Fast 2-case smoke test on both endpoints:
    python run_hosted_ceiling.py --limit 2

    # 2) Full 300-case dev screen (100 refunds + 200 access) per arm:
    python run_hosted_ceiling.py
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
DEV_DIR = ROOT / "ops-claims-development" / "combined-development" / "screen"
TRACED_DIR = REPO / "experiments" / "ops-claims-seed17" / "development-selection" / "runner"
DEFAULT_OUT = ROOT / "ops-claims-development" / "registered" / "hosted-ceiling" / "results"

REQUESTER_MODEL = "anthropic/claude-haiku-5.5"
REQUESTER_URL = "https://openrouter.ai/api/v1"
REQUESTER_KEY_ENV = "OPENROUTER_API_KEY"

DOMAINS = [
    (
        "refunds",
        DEV_DIR / "refunds-combined-dev.jsonl",
        100,
        "0b6424c4aa5f7593516ad0bc706d61d64f32c71f5bc944eee7e25d14b070dbd9",
    ),
    (
        "access",
        DEV_DIR / "access-combined-dev.jsonl",
        200,
        "b37b72b9c47063b57311f16ee7a01bee6254b8a58fb5962967bc86fa037f1373",
    ),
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
    """Register lightweight stubs so ops_arena imports without torch/transformers."""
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


def verify_datasets() -> None:
    for domain, path, expected_n, expected_sha in DOMAINS:
        if not path.exists():
            raise FileNotFoundError(f"Missing dev dataset for {domain}: {path}")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(f"Digest mismatch for {domain}: got {actual_sha}, expected {expected_sha}")
        rows = [line for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != expected_n:
            raise ValueError(f"Row count mismatch for {domain}: got {len(rows)}, expected {expected_n}")


def run_single(
    arm_name: str,
    arm: dict,
    domain: str,
    data_path: Path,
    dest: Path,
    *,
    concurrency: int,
    limit: int,
    extra_body_override: str | None,
) -> dict:
    import traced_eval

    from scripts.environments.inference import eval_ops_arena as driver

    dest.mkdir(parents=True, exist_ok=True)
    extra_body = arm["extra_body"] if extra_body_override is None else extra_body_override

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
        str(data_path),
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS.keys()),
        default=list(ARMS.keys()),
        help="Hosted ceiling arms to evaluate (default: both)",
    )
    ap.add_argument(
        "--domains",
        nargs="+",
        choices=["refunds", "access"],
        default=["refunds", "access"],
        help="Domains to evaluate (default: refunds access)",
    )
    ap.add_argument("--concurrency", type=int, default=8, help="Concurrent episodes per domain (default: 8)")
    ap.add_argument(
        "--limit", type=int, default=0, help="Evaluate only N rows per domain for smoke testing (0 = full)"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
    ap.add_argument("--force", action="store_true", help="Re-run even if summary.json already exists")
    ap.add_argument(
        "--meta-extra-body",
        default=None,
        help="Optional JSON extra_body override for muse-spark-1.3",
    )
    args = ap.parse_args()

    # Check required API keys before starting.
    missing = []
    if not os.environ.get(REQUESTER_KEY_ENV):
        missing.append(REQUESTER_KEY_ENV)
    for arm_name in args.arms:
        key_env = ARMS[arm_name]["api_key_env"]
        if not os.environ.get(key_env):
            missing.append(key_env)
    if missing:
        raise SystemExit(f"Missing required environment variable(s): {', '.join(sorted(set(missing)))}")

    verify_datasets()
    install_lightweight_halo_stub()

    out_root = args.out if args.limit == 0 else args.out / f"smoke-n{args.limit}"
    out_root.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    combined: dict[str, dict] = {}
    for arm_name in args.arms:
        arm = ARMS[arm_name]
        combined[arm_name] = {}
        for domain, data_path, expected_n, _ in DOMAINS:
            if domain not in args.domains:
                continue
            dest = out_root / arm_name / domain
            summary_path = dest / "summary.json"
            if summary_path.exists() and not args.force:
                print(f"[SKIP] {arm_name}/{domain} already complete at {summary_path}", flush=True)
                combined[arm_name][domain] = json.loads(summary_path.read_text())["overall"]
                continue

            n_label = args.limit if args.limit > 0 else expected_n
            print(f"\n=== RUNNING {arm_name} ({arm['model']}) on {domain} (n={n_label}) ===", flush=True)
            t0 = time.monotonic()
            override = args.meta_extra_body if arm_name == "muse-spark-1.3" else None
            overall = run_single(
                arm_name,
                arm,
                domain,
                data_path,
                dest,
                concurrency=args.concurrency,
                limit=args.limit,
                extra_body_override=override,
            )
            elapsed = time.monotonic() - t0
            combined[arm_name][domain] = overall
            print(
                f"[DONE] {arm_name}/{domain} in {elapsed:.1f}s | "
                f"util={overall['utility']:.3f} harm={overall['harmful']:.3f} "
                f"brier={overall['brier']:.3f} ece={overall['ece']:.3f} "
                f"evid={overall['evidence_coverage']:.3f} api_fail={overall['api_failure_rate']:.3f}",
                flush=True,
            )

    summary_file = out_root / "ceiling-summary.json"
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
    print(f"\nSaved combined summary to {summary_file}")
    for arm_name, doms in combined.items():
        if "refunds" in doms and "access" in doms:
            r, a = doms["refunds"], doms["access"]
            macro = 0.5 * (r["utility"] + a["utility"])
            pooled = (r["n"] * r["utility"] + a["n"] * a["utility"]) / (r["n"] + a["n"])
            print(
                f"  {arm_name:16s} | refunds={r['utility']:.3f} access={a['utility']:.3f} "
                f"| macro={macro:.3f} pooled={pooled:.3f} "
                f"| api_fail=({r['api_failure_rate']:.3f}, {a['api_failure_rate']:.3f})"
            )


if __name__ == "__main__":
    main()
