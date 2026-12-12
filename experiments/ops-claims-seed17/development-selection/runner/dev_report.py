# ruff: noqa: T201
"""Validate and compare the matched development checkpoint-selection episodes."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from dev_diagnostics import summarize_lookup_diagnostics

from halo.environments.tasks.ops_arena.evaluation import (
    case_cluster,
    compare_claims,
    summarize_claims,
    verify_claims_run,
)

MODEL = "unsloth/gpt-oss-20b-BF16"
REQUESTER_MODEL = "anthropic/claude-haiku-5.5"
REQUESTER_URL = "https://openrouter.ai/api/v1"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0


@dataclass
class LoadedArm:
    episodes: list[dict]
    metadata: dict | None
    report: dict


def load_plan(root: Path) -> tuple[dict, list[dict], dict]:
    plan = json.loads((root / "comparison-plan.json").read_text())
    variants = [entry if isinstance(entry, dict) else {"name": entry} for entry in plan["variants"]]
    names = [entry["name"] for entry in variants]
    if "base" not in names or len(names) != len(set(names)):
        raise ValueError("Comparison plan requires a unique base and unique variant names")
    if set(plan["domains"]) != {"refunds", "access"}:
        raise ValueError("Comparison plan requires refunds and access domains")
    for domain, spec in plan["domains"].items():
        if not isinstance(spec["rows"], int) or isinstance(spec["rows"], bool) or spec["rows"] <= 0:
            raise ValueError(f"Comparison plan has an invalid row count for {domain}")
        if not isinstance(spec["sha256"], str) or not spec["sha256"]:
            raise ValueError(f"Comparison plan is missing a dataset hash for {domain}")
    if not plan.get("common_serving_id"):
        raise ValueError("Comparison plan requires a common serving configuration ID")
    expected = {
        "protocol_revision": "claims-evaluation-v2",
        "model": MODEL,
        "temperature": 1.0,
        "max_tokens": 4096,
        "max_turns": 20,
        "extra_body": {"reasoning_effort": "low"},
        "customer_backend": "llm",
        "customer_model": REQUESTER_MODEL,
        "customer_base_url": REQUESTER_URL,
        "customer_temperature": 0.7,
        "max_customer_turns": 8,
        "costs": [0.4, 0.5, 0.25],
        "assessment_required": True,
        "samples": 1,
        "serving_config_id": plan["common_serving_id"],
    }
    sections = {
        "generation": {key: expected[key] for key in ("temperature", "max_tokens", "max_turns", "extra_body")},
        "requester": {"backend": "llm", "model": REQUESTER_MODEL, "temperature": 0.7, "max_turns": 8},
        "treatment": {"method": "agent", "prompt": "guided", "decision_mode": "belief_rule", "samples": 1},
    }
    for section, required in sections.items():
        for key, value in required.items():
            if section in plan and plan[section].get(key) != value:
                raise ValueError(f"Comparison plan changes the registered {section}.{key}")
    return plan, variants, expected


def metadata_problems(metadata: dict, variant: dict, domain: str, plan: dict, expected: dict) -> list[str]:
    required = expected | {
        "dataset_sha256": plan["domains"][domain]["sha256"],
        "expected_episodes": plan["domains"][domain]["rows"],
    }
    if variant.get("checkpoint_id"):
        required["checkpoint_id"] = variant["checkpoint_id"]
    problems = [f"Metadata mismatch: {key}" for key, value in required.items() if metadata.get(key) != value]
    treatment = metadata.get("treatment") or {}
    if not isinstance(treatment, dict):
        return problems + ["Treatment metadata must be an object"]
    for key, value in {"method": "agent", "prompt": "guided", "decision_mode": "belief_rule"}.items():
        if treatment.get(key) != value:
            problems.append(f"Treatment mismatch: {key}")
    if treatment.get("extraction_schema") is not None or treatment.get("training_sha256") is not None:
        problems.append("Hybrid treatment metadata is not allowed")
    return problems


def load_arm(root: Path, variant: dict, domain: str, plan: dict, expected: dict) -> LoadedArm:
    directory = root / variant["name"] / domain
    result = {
        "path": str(directory),
        "verified_population": False,
        "strict_verification_passed": False,
        "eligible_for_selection": False,
        "problems": [],
        "saved_artifacts": {
            name: (directory / name).is_file() for name in ("episodes.jsonl", "summary.json", "run.json")
        },
    }
    path = directory / "episodes.jsonl"
    if not path.is_file():
        result["problems"].append("Missing episodes.jsonl")
        return LoadedArm([], None, result)
    try:
        raw = path.read_bytes()
        episodes = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if any(not isinstance(episode, dict) for episode in episodes):
            raise ValueError("Episode rows must be objects")
    except (OSError, ValueError) as error:
        result["problems"].append(f"Unreadable episode data: {error}")
        return LoadedArm([], None, result)
    result.update(episodes=len(episodes), episodes_sha256=hashlib.sha256(raw).hexdigest())
    try:
        metadata = verify_claims_run(episodes, failure_policy="include")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        result["problems"].append(f"Population verification failed: {error}")
        return LoadedArm(episodes, None, result)
    problems = metadata_problems(metadata, variant, domain, plan, expected)
    result["problems"].extend(problems)
    result["verified_population"] = not problems
    result["metadata"] = metadata
    try:
        verify_claims_run(episodes, failure_policy="reject")
        result["strict_verification_passed"] = True
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        result["problems"].append(f"Strict verification failed: {error}")
    try:
        summary = summarize_claims(episodes)
        result.update(summary)
        result["lookup_diagnostics"] = summarize_lookup_diagnostics(episodes)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        result["problems"].append(f"Episode diagnostics failed: {error}")
        result["verified_population"] = False
        return LoadedArm(episodes, metadata, result)
    if summary["overall"]["assessment_coverage"] != 1.0:
        result["problems"].append("Assessment coverage is below 100%")
    result["eligible_for_selection"] = not result["problems"]
    return LoadedArm(episodes, metadata, result)


def compare_arms(a_name: str, a: LoadedArm, b_name: str, b: LoadedArm) -> dict:
    result = {"a": a_name, "b": b_name, "available": False, "eligible_for_selection": False, "problems": []}
    if not (a.report["verified_population"] and b.report["verified_population"]):
        result["problems"].append("Both arms must have complete, plan-matched verified populations")
        return result
    strict = a.report["strict_verification_passed"] and b.report["strict_verification_passed"]
    try:
        comparison = compare_claims(
            a.episodes,
            b.episodes,
            allow_checkpoint_change=True,
            failure_policy="reject" if strict else "include",
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        result["problems"].append(f"Matched comparison failed: {error}")
        return result
    result.update(comparison, available=True)
    result["diagnostic_only"] = comparison["diagnostic_only"] or not strict
    result["eligible_for_selection"] = (
        a.report["eligible_for_selection"] and b.report["eligible_for_selection"] and not result["diagnostic_only"]
    )
    if not strict:
        result["problems"].append("API failures are retained in their original slots; comparison is diagnostic only")
    return result


def macro_comparison(a_name: str, b_name: str, arms: dict, domains: list[str], comparisons: dict) -> dict:
    result = {"a": a_name, "b": b_name, "available": False, "weighting": "equal domain means of episode utility"}
    key = f"{a_name}_vs_{b_name}"
    if not all(comparisons[domain][key]["available"] for domain in domains):
        result["problems"] = ["A domain lacks a complete matched comparison"]
        return result
    groups = {}
    for domain in domains:
        a = {episode["episode_key"]: episode for episode in arms[a_name][domain].episodes}
        b = {episode["episode_key"]: episode for episode in arms[b_name][domain].episodes}
        clusters = defaultdict(list)
        for slot in sorted(a):
            clusters[case_cluster(a[slot])].append(b[slot]["utility"] - a[slot]["utility"])
        groups[domain] = dict(clusters)
    point = mean(mean(value for cluster in groups[domain].values() for value in cluster) for domain in domains)
    result.update(
        available=True,
        mean=point,
        lo=None,
        hi=None,
        domain_case_clusters={domain: len(groups[domain]) for domain in domains},
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        resampling="case clusters independently within each domain, retaining every related episode slot",
        diagnostic_only=any(comparisons[domain][key]["diagnostic_only"] for domain in domains),
        eligible_for_selection=all(comparisons[domain][key]["eligible_for_selection"] for domain in domains),
    )
    if any(len(groups[domain]) < 2 for domain in domains):
        result["problems"] = ["Each domain needs at least two case clusters for a macro interval"]
        return result
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_REPLICATES):
        values = []
        for domain in domains:
            clusters = groups[domain]
            keys = sorted(clusters)
            sampled = rng.choices(keys, k=len(keys))
            values.append(mean(value for case in sampled for value in clusters[case]))
        draws.append(mean(values))
    draws.sort()
    result.update(lo=draws[int(0.025 * len(draws))], hi=draws[int(0.975 * len(draws))])
    return result


def build_report(output_root: Path) -> dict:
    plan, variants, expected = load_plan(output_root)
    domains = list(plan["domains"])
    names = [variant["name"] for variant in variants]
    arms = {
        variant["name"]: {domain: load_arm(output_root, variant, domain, plan, expected) for domain in domains}
        for variant in variants
    }
    candidates = [name for name in names if name != "base"]
    pairs = [("base", name) for name in candidates] + list(itertools.combinations(candidates, 2))
    comparisons = {
        domain: {f"{a}_vs_{b}": compare_arms(a, arms[a][domain], b, arms[b][domain]) for a, b in pairs}
        for domain in domains
    }
    for domain, contrasts in comparisons.items():
        for comparison in contrasts.values():
            if comparison["available"] or not comparison["problems"]:
                continue
            # An absent partner does not invalidate an otherwise valid arm.
            if not all(
                arms[name][domain].report["verified_population"] for name in (comparison["a"], comparison["b"])
            ):
                continue
            affected = [comparison["b"]] if comparison["a"] == "base" else [comparison["a"], comparison["b"]]
            for name in affected:
                arms[name][domain].report["eligible_for_selection"] = False
                arms[name][domain].report["problems"].append(
                    f"Comparison {comparison['a']} vs {comparison['b']} unavailable: {'; '.join(comparison['problems'])}"
                )
        for comparison in contrasts.values():
            if comparison["available"]:
                comparison["eligible_for_selection"] = comparison["eligible_for_selection"] and all(
                    arms[name][domain].report["eligible_for_selection"] for name in (comparison["a"], comparison["b"])
                )
    reports = {}
    for name in names:
        runs = arms[name]
        complete = all(run.report["verified_population"] for run in runs.values())
        eligible = all(run.report["eligible_for_selection"] for run in runs.values())
        if name != "base":
            eligible = eligible and all(
                comparisons[domain][f"base_vs_{name}"]["eligible_for_selection"] for domain in domains
            )
        reports[name] = {
            "domains": {domain: run.report for domain, run in runs.items()},
            "verified_population": complete,
            "eligible_for_selection": eligible,
            "equal_domain_macro_utility": mean(run.report["overall"]["utility"] for run in runs.values())
            if complete
            else None,
            "raw_episode_pooled_utility": mean(episode["utility"] for run in runs.values() for episode in run.episodes)
            if complete
            else None,
            "domain_episode_counts": {domain: len(run.episodes) for domain, run in runs.items()},
        }
    complete = all(variant["verified_population"] for variant in reports.values())
    selection_ready = all(variant["eligible_for_selection"] for variant in reports.values()) and all(
        comparison["eligible_for_selection"] for domain in comparisons.values() for comparison in domain.values()
    )
    return {
        "schema_version": 1,
        "status": "incomplete" if not complete else ("complete" if selection_ready else "diagnostic"),
        "selection_ready": selection_ready,
        "selected_checkpoint": None,
        "purpose": "Exploratory development checkpoint comparison; this report does not select or lock a winner",
        "limitations": [
            "One training seed, one requester and one inference draw per case",
            "Intervals are conditional on these checkpoints; they are not training-seed-aware",
            "Checkpoint-selection comparisons are exploratory and have no multiplicity adjustment",
            "Holdout scoring and the remaining registered-study requirements are separate decisions",
        ],
        "plan_sha256": hashlib.sha256((output_root / "comparison-plan.json").read_bytes()).hexdigest(),
        "common_serving_id": plan["common_serving_id"],
        "domains": plan["domains"],
        "problems": [
            {"variant": name, "domain": domain, "problem": problem}
            for name, runs in arms.items()
            for domain, run in runs.items()
            for problem in run.report["problems"]
        ],
        "variants": reports,
        "comparisons": comparisons,
        "macro_comparisons": {f"{a}_vs_{b}": macro_comparison(a, b, arms, domains, comparisons) for a, b in pairs},
        "pooling": {
            "equal_domain_macro_utility": "Each domain has equal weight, regardless of episode count",
            "raw_episode_pooled_utility": "Each episode has equal weight; 100 refunds/200 access gives access twice the weight",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    report = build_report(args.output_root)
    destination = args.output_root / "comparison-report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"report": str(destination), "status": report["status"], "selection_ready": report["selection_ready"]}
        )
    )


if __name__ == "__main__":
    main()
