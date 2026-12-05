#!/usr/bin/env python
"""Evaluate an OpenAI-compatible chat model on Ops Arena or Ops Claims (``--environment``).

    halo run eval-ops-arena --data data/ops_arena/eval.jsonl --base-url http://localhost:8000/v1 --model <id> \\
        --out results/ops_arena

Writes ``episodes.jsonl`` and ``summary.json``. ``--summarize-only <episodes.jsonl>`` re-reads saved episodes;
``--compare A.jsonl B.jsonl`` pairs two Ops Claims runs over the same cases; ``--records-baseline <train.jsonl>``
scores the no-LLM policies on ``--data``."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
from pathlib import Path

from openai import AsyncOpenAI
from ruamel.yaml import YAML

from halo.environments.tasks.ops_arena.agents import CUSTOMER_BACKENDS
from halo.environments.tasks.ops_arena.authored_claims import build_authored_rows
from halo.environments.tasks.ops_arena.claims import DECISION_MODES, DEFAULT_COSTS, DOMAINS, PRIOR_ABUSE, PROMPTS
from halo.environments.tasks.ops_arena.claims_baselines import fit_records_bayes, run_hybrid_episode
from halo.environments.tasks.ops_arena.claims_environment import OpsClaimsEnvironment
from halo.environments.tasks.ops_arena.environment import OpsArenaEnvironment
from halo.environments.tasks.ops_arena.evaluation import (
    compare_claims,
    content_hash,
    format_claims_summary,
    format_comparison,
    format_summary,
    offline_belief_rule,
    records_policy_report,
    run_episode,
    summarize,
    summarize_claims,
    validate_training_separation,
    verify_claims_run,
)
from scripts.cli_arguments import add_openai_base_url_arg

SUMMARIES = {"ops_arena": (summarize, format_summary), "ops_claims": (summarize_claims, format_claims_summary)}


def load_jsonl(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def with_replica(row: dict, k: int) -> dict:
    """``row`` as its ``k``-th repeat sample: the same case under a distinct scenario id."""
    if k == 0:
        return row
    case = json.loads(row["scenario"])
    case["scenario_id"] += f"-r{k}"
    return row | {"scenario": json.dumps(case)}


async def evaluate(args) -> None:
    dataset_sha256 = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    if args.authored_grading:
        yaml = YAML(typ="safe")
        rows = build_authored_rows(
            yaml.load(Path(args.data)), yaml.load(Path(args.authored_grading)), args.authored_prior
        )
        rows = [row for row in rows if row["family"].startswith(f"{args.domain}_")]
        dataset_sha256 = content_hash(
            [dataset_sha256, hashlib.sha256(Path(args.authored_grading).read_bytes()).hexdigest(), args.authored_prior]
        )
    else:
        rows = load_jsonl(args.data)
    source_rows = rows
    if args.families:
        rows = [r for r in rows if r["family"] in args.families.split(",")]
    if args.limit:
        random.Random(0).shuffle(rows)
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Evaluation selection contains no rows")
    selected_sha256 = content_hash(rows)
    slots = [(f"{i}:{k}", r, k) for i, r in enumerate(rows) for k in range(args.samples)]
    metadata = {
        "protocol_revision": "claims-evaluation-v2",
        "dataset_sha256": dataset_sha256,
        "selected_dataset_sha256": selected_sha256,
        "samples": args.samples,
        "expected_episodes": len(slots),
        "expected_keys_sha256": content_hash(sorted(key for key, _, _ in slots)),
        "checkpoint_id": args.checkpoint_id,
        "serving_config_id": args.serving_config_id,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_turns": args.max_turns,
        "extra_body": json.loads(args.extra_body) if args.extra_body else None,
        "customer_backend": args.customer_backend,
        "customer_model": args.customer_model,
        "customer_base_url": args.customer_base_url,
        "customer_temperature": args.customer_temperature,
        "max_customer_turns": args.max_customer_turns,
        "costs": list(DEFAULT_COSTS),
        "assessment_required": True,
        "treatment": {
            "prompt": args.prompt,
            "decision_mode": args.decision_mode,
            "method": "hybrid" if args.hybrid_baseline else "agent",
            "extraction_schema": "public_kind_v2" if args.hybrid_baseline else None,
            "training_sha256": hashlib.sha256(Path(args.hybrid_baseline).read_bytes()).hexdigest()
            if args.hybrid_baseline
            else None,
        },
    }
    fitted = None
    if args.hybrid_baseline:
        train = [json.loads(r["scenario"]) for r in load_jsonl(args.hybrid_baseline)]
        validate_training_separation(train, [json.loads(r["scenario"]) for r in source_rows])
        fitted = fit_records_bayes(train)

    customer = {
        "customer_backend": args.customer_backend,
        "customer_model": args.customer_model,
        "customer_base_url": args.customer_base_url,
        "customer_api_key_env": args.customer_api_key_env,
        "customer_temperature": args.customer_temperature,
        "max_customer_turns": args.max_customer_turns,
        "max_turns": args.max_turns,
    }
    if args.environment == "ops_claims":
        env = OpsClaimsEnvironment(
            domain=args.domain,
            prompt=args.prompt,
            decision_mode=args.decision_mode,
            allow_authored_cases=bool(args.authored_grading),
            **customer,
        )
    else:
        env = OpsArenaEnvironment(**customer)
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"), timeout=300)
    extra = json.loads(args.extra_body) if args.extra_body else None
    sem = asyncio.Semaphore(args.concurrency)
    episodes: list[dict] = []

    async def one(key, original, sample):
        row = with_replica(original, sample)
        async with sem:
            if fitted is None:
                episode = await run_episode(env, client, args.model, row, args.temperature, args.max_tokens, extra)
            else:
                episode = await run_hybrid_episode(
                    env, client, args.model, row, fitted, args.temperature, args.max_tokens, extra
                )
            episode.update(episode_key=key, case_sha256=content_hash(original), run_metadata=metadata)
            episodes.append(episode)
            if len(episodes) % 10 == 0:
                print(f"{len(episodes)}/{len(slots)} done", flush=True)

    await asyncio.gather(*(one(key, row, sample) for key, row, sample in slots))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.jsonl", "w") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep) + "\n")
    with open(out / "run.json", "w") as fh:
        json.dump(metadata, fh, indent=2)
    if args.environment == "ops_claims":
        verify_claims_run(episodes, failure_policy=args.failure_policy)
    summarize_fn, format_fn = SUMMARIES[args.environment]
    summary = summarize_fn(episodes)
    summary["config"] = {k: v for k, v in vars(args).items() if "key" not in k}
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(format_fn(summary))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--environment", default="ops_arena", choices=sorted(SUMMARIES), help="environment to evaluate")
    ap.add_argument("--data", help="eval.jsonl from prepare-ops-arena-dataset or prepare-ops-claims-dataset")
    ap.add_argument("--authored-grading", help="hidden grading YAML when --data is an authored Ops Claims YAML file")
    ap.add_argument("--authored-prior", type=float, default=PRIOR_ABUSE, help="public prior for the authored batch")
    ap.add_argument("--domain", choices=sorted(DOMAINS), help="ops_claims: the cases' domain (default: refunds)")
    ap.add_argument("--prompt", default="bare", choices=PROMPTS, help="ops_claims: system prompt variant")
    ap.add_argument(
        "--decision-mode", default="agent", choices=DECISION_MODES, help="ops_claims: who picks the action"
    )
    ap.add_argument("--samples", type=int, default=1, help="repeat samples per row, clustered as one case")
    add_openai_base_url_arg(ap, hyphen_alias=True)
    ap.add_argument("--model", help="served policy model ID for live evaluation")
    ap.add_argument("--checkpoint-id", default="", help="immutable served checkpoint revision or content digest")
    ap.add_argument("--serving-config-id", default="", help="digest of pinned serving image and launch configuration")
    ap.add_argument(
        "--failure-policy",
        choices=("reject", "include"),
        default="reject",
        help="reject API-failed runs, or explicitly include every failed episode slot",
    )
    ap.add_argument("--diagnostic-comparison", action="store_true", help="legacy intersection only; nonconfirmatory")
    ap.add_argument("--allow-checkpoint-change", action="store_true", help="explicit training-vs-control comparison")
    ap.add_argument(
        "--allow-requester-change", action="store_true", help="explicit requester treatment; budgets still matched"
    )
    ap.add_argument(
        "--offline-belief-rule",
        default="",
        metavar="EPISODES",
        help="rescore saved probabilities without new inference",
    )
    ap.add_argument("--hybrid-baseline", default="", metavar="TRAIN", help="fit Bayes on TRAIN; LLM extracts evidence")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="variable holding the policy endpoint's key")
    ap.add_argument("--customer-backend", default="scripted", choices=CUSTOMER_BACKENDS, help="requester simulator")
    ap.add_argument("--customer-model", help="served requester model ID for the llm backend")
    ap.add_argument("--customer-temperature", type=float, default=0.7, help="requester sampling temperature")
    ap.add_argument("--max-customer-turns", type=int, default=8, help="maximum requester replies per episode")
    add_openai_base_url_arg(ap, prefix="customer", default=None, hyphen_alias=True)
    ap.add_argument("--customer-api-key-env", default="OPENROUTER_API_KEY", help="variable holding the requester key")
    ap.add_argument("--temperature", type=float, default=1.0, help="policy sampling temperature")
    ap.add_argument("--max-tokens", type=int, default=4096, help="maximum policy generation tokens per turn")
    ap.add_argument("--max-turns", type=int, default=20, help="maximum policy turns per episode")
    ap.add_argument("--concurrency", type=int, default=16, help="maximum concurrent episodes")
    ap.add_argument("--limit", type=int, default=0, help="evaluate a seeded random subset of this many rows")
    ap.add_argument("--families", default="", help="comma-separated families to keep")
    ap.add_argument("--extra-body", default="", help='JSON for the API, e.g. \'{"reasoning_effort": "low"}\'')
    ap.add_argument("--out", default="results/ops_arena", help="directory for episodes and metrics")
    ap.add_argument("--summarize-only", default="", help="summarize a saved episodes.jsonl without new inference")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two Ops Claims episodes.jsonl files")
    ap.add_argument("--records-baseline", default="", help="Ops Claims train.jsonl to fit the records-only policy on")
    args = ap.parse_args()
    if args.authored_grading and (args.environment != "ops_claims" or args.records_baseline):
        ap.error("--authored-grading requires Ops Claims live evaluation")
    if args.authored_grading and not args.domain:
        ap.error("--authored-grading requires an explicit --domain; run each domain separately")
    args.domain = args.domain or "refunds"
    if args.compare:
        print(
            format_comparison(
                compare_claims(
                    load_jsonl(args.compare[0]),
                    load_jsonl(args.compare[1]),
                    diagnostic=args.diagnostic_comparison,
                    failure_policy=args.failure_policy,
                    allow_checkpoint_change=args.allow_checkpoint_change,
                    allow_requester_change=args.allow_requester_change,
                )
            )
        )
        return
    if args.offline_belief_rule:
        episodes = load_jsonl(args.offline_belief_rule)
        costs = tuple(episodes[0].get("run_metadata", {}).get("costs", DEFAULT_COSTS)) if episodes else DEFAULT_COSTS
        rescored = offline_belief_rule(episodes, costs)
        report = {
            "diagnostic_only": True,
            "costs": costs,
            "original": summarize_claims(episodes),
            "offline": summarize_claims(rescored),
            "comparison": compare_claims(episodes, rescored, diagnostic=True),
        }
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "offline-belief-rule.json").write_text(json.dumps(report, indent=2))
        print(format_comparison(report["comparison"]))
        return
    if args.records_baseline:
        if not args.data:
            ap.error("--records-baseline scores the cases in --data")
        train = [json.loads(r["scenario"]) for r in load_jsonl(args.records_baseline)]
        cases = [json.loads(r["scenario"]) for r in load_jsonl(args.data)]
        report = records_policy_report(train, cases, DEFAULT_COSTS)
        report["training_sha256"] = hashlib.sha256(Path(args.records_baseline).read_bytes()).hexdigest()
        report["dataset_sha256"] = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
        print(json.dumps(report, indent=2))
        return
    if args.summarize_only:
        summarize_fn, format_fn = SUMMARIES[args.environment]
        print(format_fn(summarize_fn(load_jsonl(args.summarize_only))))
        return
    if not (args.data and args.model):
        ap.error("--data and --model are required unless --summarize-only is given")
    if min(args.samples, args.max_tokens, args.max_turns, args.concurrency, args.max_customer_turns) < 1:
        ap.error("samples, max-tokens, max-turns, concurrency and max-customer-turns must be positive")
    if args.limit < 0:
        ap.error("limit must be nonnegative")
    if any(not math.isfinite(t) or t < 0 for t in (args.temperature, args.customer_temperature)):
        ap.error("policy and customer temperatures must be finite and nonnegative")
    if args.hybrid_baseline and args.environment != "ops_claims":
        ap.error("--hybrid-baseline requires --environment ops_claims")
    if args.environment == "ops_claims" and not (args.checkpoint_id and args.serving_config_id):
        ap.error("Ops Claims requires --checkpoint-id and --serving-config-id for matched-run provenance")
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
