"""Demonstration preparation refuses held-out data and preserves admitted wire tool calls."""

import copy
import json

import pytest

from halo.data.completion_spans import SpanBounds, resolve_completion_spans
from halo.environments.tasks.ops_arena.claims import CLAIM_ASSESSMENT_REMINDER, DOMAINS, build_claim
from scripts.environments.preparation.prepare_ops_claims_sft import demonstration_quality_issue, select_demonstrations


def _input():
    case = build_claim(1)
    lookup = DOMAINS["refunds"].lookups[0]
    record = lookup.template.format(**(case["fields"] | case["evidence"]))
    train = [{"scenario": json.dumps(case)}]
    episode = {
        "type": "episode",
        "done": True,
        "truncated": False,
        "reasoning_effort": "low",
        "messages": [
            {"role": "user", "content": case["prompt"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup",
                        "function": {
                            "name": "get_account",
                            "arguments": {"customer_id": case["fields"]["customer_id"]},
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "lookup", "content": record},
            {"role": "assistant", "content": "Done."},
        ],
        "info": {
            "ops": {
                "scenario_id": case["scenario_id"],
                "conditions": case["conditions"],
                "domain": "refunds",
                "split": "train",
                "success": True,
                "evidence_coverage": 1 / 3,
                "utility": 1.0,
            }
        },
    }
    meta = {
        "type": "meta",
        "env_type": "ops_claims",
        "model": "base",
        "tools": [{"function": {"name": "get_account"}}],
    }
    return train, [meta, episode]


def test_selects_best_successful_complete_case_and_keeps_tools_and_effort():
    train, trajectories = _input()
    worse = copy.deepcopy(trajectories[1])
    worse["info"]["ops"]["utility"] = 0.7
    worse["messages"][-1]["content"] = "Worse."
    selected = select_demonstrations(train, [*trajectories, worse], "base")
    assert len(selected) == 1 and selected[0]["messages"][-1]["content"] == "Done."
    assert selected[0]["tools"] == trajectories[0]["tools"] and selected[0]["reasoning_effort"] == "low"
    assert (
        json.loads(selected[0]["messages"][1]["tool_calls"][0]["function"]["arguments"])
        == trajectories[1]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    )
    assert isinstance(trajectories[1]["messages"][1]["tool_calls"][0]["function"]["arguments"], dict)


@pytest.mark.parametrize(
    "change", ["foreign", "conditions", "model", "heldout", "parallel_calls", "open_call", "record", "prompt"]
)
def test_refuses_leakage_and_unrenderable_conversations(change):
    train, trajectories = _input()
    episode = trajectories[1]
    if change == "foreign":
        episode["info"]["ops"]["scenario_id"] = "refunds-heldout-1"
    elif change == "conditions":
        episode["info"]["ops"]["conditions"] = {"prior": 0.6}
    elif change == "model":
        trajectories[0]["model"] = "trained-checkpoint"
    elif change == "heldout":
        episode["info"]["ops"]["split"] = "heldout"
    elif change == "parallel_calls":
        episode["messages"][1]["tool_calls"] *= 2
    elif change == "open_call":
        del episode["messages"][2]
    elif change == "record":
        episode["messages"][2]["content"] = "Changed evidence from a different case."
    else:
        episode["messages"][0]["content"] = "An unrelated case opening."
    with pytest.raises(ValueError):
        select_demonstrations(train, trajectories, "base")


def test_failed_or_truncated_episodes_are_not_demonstrations():
    train, trajectories = _input()
    trajectories[1]["truncated"] = True
    with pytest.raises(ValueError, match="no completed successful"):
        select_demonstrations(train, trajectories, "base")


@pytest.mark.parametrize("issue", ["tool_error", "assessment_reminder", "unregistered_tool", "missing_evidence"])
def test_selects_clean_success_over_an_unclean_higher_utility_sample(issue):
    train, trajectories = _input()
    noisy = copy.deepcopy(trajectories[1])
    noisy["info"]["ops"]["utility"] = 2.0
    noisy["messages"][-1]["content"] = "Noisy answer."
    if issue == "tool_error":
        noisy["messages"][2]["content"] = "Error: the requested record is unavailable."
    elif issue == "assessment_reminder":
        noisy["messages"].insert(-1, {"role": "user", "content": CLAIM_ASSESSMENT_REMINDER})
    elif issue == "unregistered_tool":
        noisy["messages"][1]["tool_calls"][0]["function"]["name"] = "getAccount"
    else:
        noisy["info"]["ops"]["evidence_coverage"] = 0.0
    assert demonstration_quality_issue(noisy, {"get_account"}) == issue
    with pytest.raises(ValueError, match="no completed successful"):
        select_demonstrations(train, [trajectories[0], noisy], "base")
    rows = select_demonstrations(train, [trajectories[0], noisy, trajectories[1]], "base")
    assert rows[0]["messages"][-1]["content"] == "Done."


def test_refuses_trajectories_from_another_prompt_or_requester():
    train, trajectories = _input()
    expected = {"prompt": "guided", "customer_backend": "llm", "require_assessment": True}
    trajectories[0]["env_kwargs"] = expected | {"prompt": "bare"}
    with pytest.raises(ValueError, match="'prompt'"):
        select_demonstrations(train, trajectories, "base", expected_environment=expected)
    trajectories[0]["env_kwargs"] = expected | {"customer_backend": "silent"}
    with pytest.raises(ValueError, match="'customer_backend'"):
        select_demonstrations(train, trajectories, "base", expected_environment=expected)
    trajectories[0]["env_kwargs"] = expected
    assert len(select_demonstrations(train, trajectories, "base", expected_environment=expected)) == 1


@pytest.mark.parametrize("terminators", [{6, 7}, {5, 6, 7}])
def test_harmony_assistant_prefix_cannot_unmask_user_or_tool_replies(terminators):
    # 1 opens a turn; roles 2/3/4 are assistant/tool/user; 5/6/7 close text/call/final.
    tokens = [1, 4, 10, 5, 1, 2, 11, 6, 1, 3, 12, 5, 1, 2, 13, 5, 1, 4, 14, 5, 1, 2, 15, 7]
    starts, ends = resolve_completion_spans(
        tokens, [1, 2], frozenset(terminators), span_bounds=SpanBounds(turn_opener=1)
    )
    trained = {i for start, end in zip(starts, ends, strict=True) if end != -1 for i in range(start, end + 1)}
    assert {6, 7, 22, 23} <= trained
    assert not trained.intersection({2, 10, 18})
    assert (14 in trained) == (5 in terminators)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
