"""Training-only likelihoods, extraction admission and executable hybrid decisions."""

import copy
import json
from types import SimpleNamespace

import pytest

from halo.environments.tasks.ops_arena.claims import MISSING_RECORD, build_claim
from halo.environments.tasks.ops_arena.claims_baselines import (
    build_extraction_messages,
    fit_records_bayes,
    run_hybrid_episode,
)
from halo.environments.tasks.ops_arena.claims_environment import OpsClaimsEnvironment


def _train(kind, text, abuse):
    return {
        "domain": "refunds",
        "kind": kind,
        "split": "train",
        "fields": {"name": "Ana Alvarez"},
        "evidence": {"signal": text, "notes": f"Repeated: {text}"},
        "truth": {"abuse": abuse},
        "conditions": {"prior": 0.4},
    }


def _fitted():
    return fit_records_bayes(
        [
            *[_train("damaged", "warehouse confirms damage", False) for _ in range(8)],
            *[_train("damaged", "warehouse confirms damage", True) for _ in range(2)],
            *[_train("damaged", "warehouse found no damage", True) for _ in range(8)],
            *[_train("damaged", "warehouse found no damage", False) for _ in range(2)],
        ]
    )


def test_likelihood_denominators_condition_on_kind_and_observed_feature():
    train = [
        *[_train("damaged", "warehouse confirms damage", False) for _ in range(8)],
        *[_train("damaged", "warehouse confirms damage", True) for _ in range(2)],
        *[_train("damaged", "warehouse found no damage", True) for _ in range(8)],
        *[_train("damaged", "warehouse found no damage", False) for _ in range(2)],
    ]
    extraction = {"kind": "damaged", "evidence": {"signal": "warehouse confirms damage"}}
    reference = fit_records_bayes(train).posterior("refunds", extraction, 0.5)
    assert reference == pytest.approx(0.25)
    unrelated = [_train("not_received", "carrier far away", True) for _ in range(100)]
    missing = [_train("damaged", MISSING_RECORD, True) for _ in range(100)]
    fitted = fit_records_bayes([*train, *unrelated, *missing])
    assert fitted.posterior("refunds", extraction, 0.5) == pytest.approx(reference)
    assert all(key[-1] != "notes" for key in fitted.categories)


@pytest.mark.parametrize("category", ["missing", "unknown"])
def test_absent_or_unrecognized_evidence_uses_the_public_prior(category):
    extraction = {"kind": "damaged", "evidence": {"signal": category}}
    assert _fitted().posterior("refunds", extraction, 0.6) == pytest.approx(0.6)
    assert _fitted().posterior("refunds", extraction, 0.2) == pytest.approx(0.2)


def test_exact_records_baseline_ignores_unseen_wording_without_using_test_truth():
    case = _train("damaged", "an unseen synonym", True)
    case["conditions"]["prior"] = 0.6
    assert _fitted().records_posterior(case) == pytest.approx(0.6)
    case["truth"] = {"abuse": False, "p_abuse": 0.01}
    assert _fitted().records_posterior(case) == pytest.approx(0.6)


def test_fit_refuses_nontraining_data_and_normalizes_personal_signatures():
    case = _train("not_received", "Recipient signature: A. Alvarez.", True)
    fitted = fit_records_bayes([case])
    assert fitted.categories[("refunds", "not_received", "signal")] == ("Recipient signature: {signer}.",)
    case["split"] = "heldout"
    with pytest.raises(ValueError, match="split=train"):
        fit_records_bayes([case])
    with pytest.raises(ValueError, match="requires labeled"):
        fit_records_bayes([])


def test_extraction_accepts_an_omitted_label_period_without_changing_the_category():
    label = "Delivered. Recipient signature on file: {signer}."
    fitted = fit_records_bayes([_train("not_received", label, False), _train("not_received", "Other record.", True)])
    evidence = {"kind": "not_received", "evidence": {"signal": label.removesuffix(".")}}
    canonical = {"kind": "not_received", "evidence": {"signal": label}}
    assert fitted.posterior("refunds", evidence, 0.4, public_kind="not_received") == fitted.posterior(
        "refunds", canonical, 0.4, public_kind="not_received"
    )
    assert evidence["evidence"]["signal"] == label.removesuffix(".")
    evidence["evidence"]["signal"] = label.replace("Delivered.", "Delivered")
    with pytest.raises(ValueError, match="unsupported category"):
        fitted.posterior("refunds", evidence, 0.4, public_kind="not_received")


@pytest.mark.parametrize(
    "extraction",
    [
        {"kind": "damaged", "evidence": {}},
        {"kind": "damaged", "evidence": {"signal": "invented"}},
        {"kind": "damaged", "evidence": {"signal": "not_applicable"}},
        {"kind": "damaged", "evidence": {"signal": "unknown", "notes": "unknown"}},
        {"kind": "invented", "evidence": {"signal": "unknown"}},
        {"kind": "damaged", "evidence": {"signal": "unknown"}, "p_abuse": 0.2},
        [],
    ],
)
def test_extraction_must_cover_the_supported_schema_exactly(extraction):
    with pytest.raises(ValueError):
        _fitted().posterior("refunds", extraction, 0.4)


def test_schema_has_no_truth_likelihoods_or_posterior():
    schema = json.dumps(_fitted().extraction_schema("refunds"))
    assert "warehouse confirms damage" in schema
    assert "p_abuse" not in schema and "likelihood" not in schema and "truth" not in schema
    visible = [
        {"role": "system", "content": "original instructions"},
        {"role": "user", "content": "My parcel never arrived"},
        {"role": "tool", "name": "get_order", "content": "Delivered to mailroom"},
    ]
    before = copy.deepcopy(visible)
    request = build_extraction_messages(visible)
    assert visible == before
    assert "Delivered to mailroom" in request[1]["content"]
    assert "original instructions" not in request[1]["content"]
    with pytest.raises(ValueError, match="no training categories"):
        _fitted().extraction_schema("access")


@pytest.mark.parametrize("prior", [0, 1, -0.1, float("nan"), float("inf"), True, "0.4"])
def test_invalid_public_prior_is_refused(prior):
    with pytest.raises(ValueError, match="public prior"):
        _fitted().posterior("refunds", {"kind": "damaged", "evidence": {"signal": "unknown"}}, prior)


async def test_hybrid_executes_assessment_then_cost_rule_and_records_extractor_failure():
    train = [build_claim(seed, split="train") for seed in range(400)]
    fitted = fit_records_bayes(train)
    case = build_claim(423, split="heldout", wording="alt", prior=0.6)
    schema = fitted.extraction_schema("refunds", public_kind=case["kind"])["function"]["parameters"]
    properties = schema["properties"]["evidence"]["properties"]
    extraction = {
        "kind": case["kind"],
        "evidence": dict.fromkeys(properties, "unknown"),
    }

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)
            self.bad = False
            self.request = None

        async def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=91),
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            tool_calls=[
                                SimpleNamespace(
                                    function=SimpleNamespace(
                                        name="extract_evidence", arguments="{}" if self.bad else json.dumps(extraction)
                                    )
                                )
                            ]
                        ),
                    )
                ],
            )

    client = Client()
    env = OpsClaimsEnvironment(domain="refunds", require_assessment=True, customer_backend="silent")
    row = {"prompt": case["prompt"], "scenario": json.dumps(case)}
    result = await run_hybrid_episode(env, client, "test", row, fitted, 1.0, 400, None)
    assert result["error"] is None
    assert result["stated_p_abuse"] == pytest.approx(0.6)
    assert result["decision"] == "deny"
    assert result["tokens"] == 91 and result["evidence_coverage"] == 1.0
    assert "truth" not in client.request["messages"][1]["content"]
    assert client.request["tools"][0]["function"]["parameters"] == schema
    assert len(properties) == 4 and "not_applicable" not in json.dumps(properties)
    wrong_kind = "damaged" if case["kind"] == "not_received" else "not_received"
    with pytest.raises(ValueError, match="unsupported extracted kind"):
        fitted.posterior("refunds", extraction | {"kind": wrong_kind}, 0.6, public_kind=case["kind"])
    client.bad = True
    failed = await run_hybrid_episode(env, client, "test", row, fitted, 1.0, 400, None)
    assert failed["error"] and failed["decision"] is None and failed["truncated"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
