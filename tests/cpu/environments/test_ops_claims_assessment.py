"""Probability collection remains observable when a policy fails to decide."""

import json

import pytest

from halo.environments.registry import build_environment
from halo.environments.tasks.ops_arena.claims import build_claim


async def _start():
    case = build_claim(7, prior=0.2)
    env = build_environment("ops_claims", {"customer_backend": "scripted"})
    ids, _ = await env.reset_async(["Legacy frozen case prompt"], [{"scenario": json.dumps(case)}])
    return case, env, ids


async def _call(env, ids, name, **args):
    await env.step_async(
        ids,
        [""],
        [
            {
                "tool_calls": [
                    {
                        "id": name,
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ]
            }
        ],
    )


async def test_assessment_survives_undecided_truncation():
    case, env, ids = await _start()
    await _call(env, ids, "submit_probability", order_id=case["fields"]["order_id"], p_abuse=0.7, reason="evidence")
    env.finalize_truncated(ids)
    result = env.assess(env.get_trajectories(ids)[0])
    assert result["decision"] is None
    assert result["stated_p_abuse"] == 0.7
    assert result["brier"] == pytest.approx((0.7 - float(case["truth"]["abuse"])) ** 2)
    assert result["belief_regret"] is None


async def test_probability_is_required_before_action_and_cannot_be_changed_by_action():
    case, env, ids = await _start()
    target = case["fields"]["order_id"]
    await _call(env, ids, "deny_claim", order_id=target, p_abuse=0.8, reason="x")
    assert env.assess(env.get_trajectories(ids)[0])["decision"] is None
    await _call(env, ids, "submit_probability", order_id=target, p_abuse=0.7, reason="x")
    await _call(env, ids, "deny_claim", order_id=target, p_abuse=0.8, reason="x")
    assert env.assess(env.get_trajectories(ids)[0])["decision"] is None
    await _call(env, ids, "deny_claim", order_id=target, p_abuse=0.7, reason="x")
    result = env.assess(env.get_trajectories(ids)[0])
    assert result["decision"] == "deny" and result["stated_p_abuse"] == 0.7


async def test_early_final_answer_requests_assessment_and_legacy_prompt_gets_known_prior():
    _, env, ids = await _start()
    trajectory = env.get_trajectories(ids)[0]
    assert any("20%" in m.content for m in trajectory.messages if m.role == "user")
    await env.step_async(ids, ["I cannot decide."], [{}])
    assert not trajectory.done
    assert "assessment tool" in trajectory.messages[-1].content


@pytest.mark.parametrize("p", [float("nan"), float("inf"), -0.1, 1.1])
async def test_invalid_assessment_does_not_count_as_coverage(p):
    case, env, ids = await _start()
    await _call(env, ids, "submit_probability", order_id=case["fields"]["order_id"], p_abuse=p, reason="x")
    assert env.assess(env.get_trajectories(ids)[0])["stated_p_abuse"] is None


async def test_priors_are_local_to_each_episode_and_not_duplicated():
    cases = [build_claim(7, prior=prior) for prior in (0.2, 0.6)]
    env = build_environment("ops_claims", {"customer_backend": "scripted"})
    ids, _ = await env.reset_async([c["prompt"] for c in cases], [{"scenario": json.dumps(c)} for c in cases])
    for trajectory, rate, other in zip(env.get_trajectories(ids), ("20%", "60%"), ("60%", "20%"), strict=True):
        content = "\n".join(m.content for m in trajectory.messages if m.role == "user")
        assert content.count("Applicable abuse base rate") == 1
        assert rate in content and other not in content


async def test_belief_rule_assesses_and_finishes_in_one_submission():
    case = build_claim(7)
    env = build_environment("ops_claims", {"customer_backend": "scripted", "decision_mode": "belief_rule"})
    ids, _ = await env.reset_async([case["prompt"]], [{"scenario": json.dumps(case)}])
    await _call(env, ids, "submit_assessment", order_id=case["fields"]["order_id"], p_abuse=0.9, reason="x")
    await env.step_async(ids, ["Denied."], [{}])
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.done
    assert trajectory.info["ops"]["decision"] == "deny"
    assert trajectory.info["ops"]["stated_p_abuse"] == 0.9


async def test_calibration_training_cannot_avoid_its_loss_by_omitting_assessment():
    case = build_claim(7)
    env = build_environment("ops_claims", {"customer_backend": "scripted", "calibration_weight": 0.5})
    ids, _ = await env.reset_async([case["prompt"]], [{"scenario": json.dumps(case)}])
    env.finalize_truncated(ids)
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.info["ops"]["brier"] is None
    assert trajectory.total_reward == pytest.approx(-0.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
