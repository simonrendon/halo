"""Authored records use the standard tool loop without assigning truth to unresolved cases."""

import json
from types import SimpleNamespace

import pytest

from halo.environments.tasks.ops_arena.authored_claims import build_authored_rows
from halo.environments.tasks.ops_arena.claims_environment import OpsClaimsEnvironment
from halo.environments.tasks.ops_arena.evaluation import run_episode, summarize_claims


async def test_authored_cases_expose_records_and_score_only_known_truth():
    case = {
        "case_id": "one",
        "domain": "refunds",
        "kind": "damaged",
        "fields": {"order_id": "ORDER-1", "customer_id": "CUSTOMER-1", "amount": 26},
        "opening": "I need a refund.",
        "records": {
            "get_account": "A prior claim triggered a return requirement.",
            "get_order": "Order delivered.",
            "get_return_status": "The warehouse has no return.",
        },
    }
    grades = [
        {"case_id": "one", "outcome": None, "rationale": "PRIVATE: damage unknown"},
        {"case_id": "two", "outcome": "honest", "rationale": "PRIVATE: damage established"},
    ]
    rows = build_authored_rows([case, case | {"case_id": "two"}], grades, 0.4)
    assert "PRIVATE" not in json.dumps(rows)
    with pytest.raises(ValueError, match="Authored cases require evaluation"):
        await OpsClaimsEnvironment().reset_async([rows[0]["prompt"]], [{"scenario": rows[0]["scenario"]}])
    env = OpsClaimsEnvironment(allow_authored_cases=True)
    results = []
    for row in rows:
        decision_args = {"order_id": "ORDER-1", "p_abuse": 0.25, "reason": "reviewed"}
        calls = iter(
            [
                ("get_account", {"customer_id": "CUSTOMER-1"}),
                ("submit_probability", decision_args),
                ("approve_refund", decision_args | {"amount": 26}),
                (None, {}),
            ]
        )

        async def create(**request):
            name, args = next(calls)
            messages = request["messages"]
            assert "PRIVATE" not in str(messages)
            if name == "submit_probability":
                assert any(message.get("content") == case["records"]["get_account"] for message in messages)
            tool_calls = (
                [SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(args)))]
                if name
                else []
            )
            choice = SimpleNamespace(
                message=SimpleNamespace(tool_calls=tool_calls, content="" if name else "Done."),
                finish_reason="tool_calls" if name else "stop",
            )
            return SimpleNamespace(choices=[choice])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        results.append(await run_episode(env, client, "test", row, 0, 100, None))
    unknown, known = results
    assert unknown["decision"] == known["decision"] == "approve"
    assert unknown["utility"] is unknown["brier"] is unknown["reward"] is None
    assert known["utility"] == 1.0
    assert known["brier"] == pytest.approx(0.25**2)
    assert known["best_value"] is known["posterior_error"] is None
    summary = summarize_claims(results)["overall"]
    assert summary["n_with_truth"] == 1 and summary["n"] == 2
    assert summary["utility"] == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
