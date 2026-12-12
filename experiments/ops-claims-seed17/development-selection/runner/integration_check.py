# ruff: noqa: T201
"""Exercise the real pinned evaluator and trace capture without remote inference."""

import asyncio
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from dev_report import build_report
from serving_identity import verify_config_compatibility
from traced_eval import install_trace_capture

from halo.environments.tasks.ops_arena.claims_environment import OpsClaimsEnvironment
from halo.environments.tasks.ops_arena.evaluation import (
    compare_claims,
    run_episode,
    validate_training_separation,
    verify_claims_run,
)

PACKAGE = Path(__file__).resolve().parent.parent


class FailingCompletions:
    async def create(self, **kwargs):
        raise RuntimeError("synthetic policy failure for trace equivalence")


async def verify_trace_equivalence():
    row = json.loads((PACKAGE / "screen/access-combined-dev.jsonl").read_text().splitlines()[0])
    client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
    original = await run_episode(
        OpsClaimsEnvironment(domain="access", prompt="guided", decision_mode="belief_rule"),
        client,
        "synthetic",
        row,
        1.0,
        4096,
        None,
    )
    driver = SimpleNamespace(run_episode=run_episode)
    with tempfile.TemporaryDirectory() as directory:
        install_trace_capture(driver, Path(directory) / "journal.jsonl")
        captured = await driver.run_episode(
            OpsClaimsEnvironment(domain="access", prompt="guided", decision_mode="belief_rule"),
            client,
            "synthetic",
            row,
            1.0,
            4096,
            None,
        )
    trace = captured.pop("tool_trace")
    assert trace and all("thinking" not in message for message in trace)
    original.pop("seconds")
    captured.pop("seconds")
    assert original == captured, "Trace capture changed frozen episode behavior"


def main():
    asyncio.run(verify_trace_equivalence())
    for step in (45, 90, 120):
        verify_config_compatibility(PACKAGE / "config-fixtures/base", PACKAGE / f"config-fixtures/checkpoint-{step}")
    train = [
        json.loads(json.loads(line)["scenario"])
        for line in (PACKAGE / "pilot/refunds/train.jsonl").read_text().splitlines()
    ]
    development = [
        json.loads(json.loads(line)["scenario"])
        for domain in ("refunds", "access")
        for line in (PACKAGE / "screen" / f"{domain}-combined-dev.jsonl").read_text().splitlines()
    ]
    validate_training_separation(train, development)
    for domain in ("refunds", "access"):
        episodes = [
            json.loads(line) for line in (PACKAGE / "fixtures" / domain / "episodes.jsonl").read_text().splitlines()
        ]
        verify_claims_run(episodes)
        candidate = json.loads(json.dumps(episodes))
        for episode in candidate:
            episode["run_metadata"]["checkpoint_id"] = "sha256:integration-candidate"
        result = compare_claims(episodes, candidate, allow_checkpoint_change=True)
        assert result["effects"]["utility"]["mean"] == 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        plan = json.loads((PACKAGE / "comparison-plan.json").read_bytes())
        plan["common_serving_id"] = "sha256:synthetic-matched-serving"
        for domain in plan["domains"]:
            source = [
                json.loads(line)
                for line in (PACKAGE / "fixtures" / domain / "episodes.jsonl").read_text().splitlines()
            ]
            plan["domains"][domain].update(rows=len(source), sha256=source[0]["run_metadata"]["dataset_sha256"])
            for variant in plan["variants"]:
                rows = copy.deepcopy(source)
                checkpoint_id = variant.setdefault("checkpoint_id", "sha256:synthetic-base")
                for episode in rows:
                    episode["run_metadata"].update(
                        checkpoint_id=checkpoint_id, serving_config_id=plan["common_serving_id"]
                    )
                target = root / variant["name"] / domain / "episodes.jsonl"
                target.parent.mkdir(parents=True)
                target.write_text("".join(json.dumps(episode) + "\n" for episode in rows))
        (root / "comparison-plan.json").write_text(json.dumps(plan))
        report = build_report(root)
        assert report["selection_ready"] and report["selected_checkpoint"] is None, report["problems"]
        target = root / "checkpoint-90/access/episodes.jsonl"
        rows = [json.loads(line) for line in target.read_text().splitlines()]
        rows[0]["error"] = "synthetic API failure"
        target.write_text("".join(json.dumps(episode) + "\n" for episode in rows))
        report = build_report(root)
        assert not report["selection_ready"]
        assert report["comparisons"]["access"]["base_vs_checkpoint-90"]["diagnostic_only"]
        assert report["variants"]["checkpoint-90"]["domains"]["access"]["episodes"] == len(rows)
    print("PINNED_EVALUATOR_INTEGRATION_PASSED", flush=True)


if __name__ == "__main__":
    main()
