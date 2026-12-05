"""Provenance, population matching, and fixed-assessment decision diagnostics."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from halo.environments.tasks.ops_arena.claims import DEFAULT_COSTS, build_claim
from halo.environments.tasks.ops_arena.claims_environment import OpsClaimsEnvironment
from halo.environments.tasks.ops_arena.evaluation import (
    compare_claims,
    content_hash,
    offline_belief_rule,
    run_episode,
    validate_training_separation,
    verify_claims_run,
)


def _run():
    keys = [f"{seed}:{sample}" for seed in range(3) for sample in range(2)]
    metadata = {
        "protocol_revision": "claims-evaluation-v2",
        "dataset_sha256": "dataset",
        "selected_dataset_sha256": "selected",
        "expected_episodes": len(keys),
        "expected_keys_sha256": content_hash(sorted(keys)),
        "samples": 2,
        "checkpoint_id": "checkpoint",
        "serving_config_id": "serving",
        "model": "model",
        "temperature": 1.0,
        "max_tokens": 100,
        "max_turns": 10,
        "extra_body": None,
        "customer_backend": "scripted",
        "customer_model": None,
        "customer_base_url": None,
        "customer_temperature": 0.7,
        "max_customer_turns": 8,
        "costs": list(DEFAULT_COSTS),
        "assessment_required": True,
    }
    return [
        {
            "episode_key": key,
            "scenario_id": f"refunds-eval-{key.split(':')[0]}-deploy-r{key.split(':')[1]}",
            "case_sha256": key.split(":")[0],
            "conditions": {"prior": 0.4, "wording": "standard"},
            "run_metadata": deepcopy(metadata),
            "decision": "approve",
            "abuse": True,
            "utility": -0.5,
            "stated_p_abuse": 0.9,
            "brier": 0.01,
            "belief_action": "deny",
            "belief_regret": 1.225,
            "error": None,
        }
        for key in keys
    ]


def test_complete_runs_pair_every_case_and_repeat():
    a, b = _run(), offline_belief_rule(_run(), DEFAULT_COSTS)
    result = compare_claims(a, b)
    assert result["cases"] == 3
    assert result["effects"]["utility"]["mean"] == pytest.approx(1.5)
    assert result["common_assessed"]["episodes"] == 6
    assert result["diagnostic_only"] is True  # offline actions cannot establish live execution performance


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "condition", "dataset", "budget", "checkpoint", "serving"]
)
def test_strict_comparison_rejects_mismatched_runs(mutation):
    a, b = _run(), _run()
    if mutation == "missing":
        b.pop()
    elif mutation == "duplicate":
        b[-1] = deepcopy(b[0])
    elif mutation == "condition":
        b[0]["conditions"]["prior"] = 0.6
    else:
        field = {
            "dataset": "dataset_sha256",
            "budget": "max_tokens",
            "checkpoint": "checkpoint_id",
            "serving": "serving_config_id",
        }[mutation]
        for episode in b:
            episode["run_metadata"][field] = "different"
    with pytest.raises(ValueError):
        compare_claims(a, b)


def test_api_failure_requires_explicit_policy_and_retains_slot():
    a, b = _run(), _run()
    b[0]["error"] = "TimeoutError"
    with pytest.raises(ValueError, match="API failures"):
        compare_claims(a, b)
    report = compare_claims(a, b, failure_policy="include")
    assert report["api_failures"] == {"a": 0, "b": 1}
    assert report["cases"] == 3


def test_legacy_comparison_is_explicitly_nonconfirmatory():
    a = [{k: v for k, v in e.items() if k != "run_metadata"} for e in _run()]
    with pytest.raises(ValueError, match="metadata"):
        compare_claims(a, a)
    assert compare_claims(a, a[:-1], diagnostic=True)["diagnostic_only"] is True


def test_training_comparison_requires_explicit_checkpoint_exception():
    a, b = _run(), _run()
    for episode in b:
        episode["run_metadata"]["checkpoint_id"] = "trained"
    with pytest.raises(ValueError, match="checkpoint_id"):
        compare_claims(a, b)
    assert compare_claims(a, b, allow_checkpoint_change=True)["checkpoint_change_allowed"] is True


def test_common_assessed_calibration_uses_identical_episode_slots():
    a, b = _run(), _run()
    a[0]["stated_p_abuse"], a[0]["brier"] = None, None
    b[1]["stated_p_abuse"], b[1]["brier"] = None, None
    a[1]["brier"], b[0]["brier"] = 0.8, 0.9
    report = compare_claims(a, b)
    assert report["assessment_coverage"]["a"] == pytest.approx(5 / 6)
    assert report["common_assessed"]["episodes"] == 4
    assert report["common_assessed"]["brier_effect"]["mean"] == 0.0
    assert report["effects"]["brier"] == report["common_assessed"]["brier_effect"]
    assert report["effects"]["stated_p_abuse"]["cases"] == 2
    assert report["diagnostic_only"] is True


def test_offline_rule_preserves_unassessed_cases_and_does_not_mutate_input():
    episodes = _run()
    episodes[0]["stated_p_abuse"] = None
    original = deepcopy(episodes)
    rescored = offline_belief_rule(episodes, DEFAULT_COSTS)
    assert episodes == original
    assert rescored[0] == episodes[0]
    assert rescored[1]["decision"] == "deny"
    assert rescored[1]["utility"] == 1.0
    assert rescored[1]["belief_regret"] == 0.0
    assert rescored[1]["success"] is True
    assert rescored[1]["objective"] == 1.0
    assert verify_claims_run(rescored) == episodes[0]["run_metadata"]


async def test_requester_api_failures_are_not_hidden_as_ordinary_tool_observations():
    case = build_claim(31)
    env = OpsClaimsEnvironment(customer_backend="scripted", max_turns=2)

    async def failed_reply(*args):
        raise RuntimeError("requester endpoint unavailable")

    env.customer.reply = failed_reply

    async def create(**kwargs):
        call = SimpleNamespace(
            id="requester",
            function=SimpleNamespace(name="message_customer", arguments=json.dumps({"message": "Please explain."})),
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(tool_calls=[call], content=""), finish_reason="tool_calls")
            ],
            usage=None,
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    episode = await run_episode(
        env, client, "model", {"prompt": case["prompt"], "scenario": json.dumps(case)}, 1, 50, None
    )
    assert episode["requester_errors"]
    assert "Requester API failure" in episode["error"]
    assert "requester endpoint unavailable" in episode["requester_errors"][0]


def test_requester_treatment_exception_preserves_generation_budgets():
    a, b = _run(), _run()
    for episode in b:
        episode["run_metadata"]["customer_backend"] = "silent"
    with pytest.raises(ValueError, match="customer_backend"):
        compare_claims(a, b)
    assert compare_claims(a, b, allow_requester_change=True)["requester_change_allowed"] is True
    for episode in b:
        episode["run_metadata"]["max_customer_turns"] = 99
    with pytest.raises(ValueError, match="max_customer_turns"):
        compare_claims(a, b, allow_requester_change=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("utility", float("nan")),
        ("utility", float("inf")),
        ("utility", True),
        ("utility", "0.5"),
        ("stated_p_abuse", float("nan")),
        ("stated_p_abuse", float("inf")),
        ("stated_p_abuse", -0.1),
        ("stated_p_abuse", 1.1),
        ("stated_p_abuse", False),
        ("brier", float("nan")),
        ("brier", 1.1),
        ("brier", -0.1),
        ("p_abuse", float("nan")),
        ("p_abuse", 1.1),
        ("p_abuse", None),
    ],
)
def test_strict_runs_reject_malformed_numeric_metrics(field, value):
    episodes = _run()
    episodes[0][field] = value
    with pytest.raises(ValueError, match=field):
        verify_claims_run(episodes)


@pytest.mark.parametrize("prior", [float("nan"), float("inf"), None, True, 0.0, 1.0, "0.4"])
def test_strict_runs_reject_invalid_public_prior(prior):
    episodes = _run()
    episodes[0]["conditions"]["prior"] = prior
    with pytest.raises(ValueError, match="prior"):
        verify_claims_run(episodes)


@pytest.mark.parametrize(
    "changes",
    [
        {"cue": "eval"},
        {"style": "anger"},
        {"replica": 2},
        {"prior": 0.6, "wording": "alt", "echo": True, "missing_rate": 0.3},
    ],
)
def test_training_separation_ignores_case_replays_and_robustness_conditions(changes):
    train, evaluation = [build_claim(42)], [build_claim(42, **changes)]
    with pytest.raises(ValueError, match="underlying generator cases"):
        validate_training_separation(train, evaluation)


def test_training_separation_accepts_new_seeds_and_domains():
    train = [build_claim(42)]
    validate_training_separation(train, [build_claim(43), build_claim(42, domain="access")])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
