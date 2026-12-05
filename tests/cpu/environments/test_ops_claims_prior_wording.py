"""Public case priors and versioned evidence-preserving wording."""

import pytest

from halo.environments.tasks.ops_arena.claims import (
    CLAIM_VERSION,
    DOMAINS,
    build_claim,
    build_claim_system_prompt,
    claim_prior_notice,
)
from scripts.environments.preparation.review_ops_claims_wording import build_review, validate_review


@pytest.mark.parametrize("domain", sorted(DOMAINS))
@pytest.mark.parametrize("prior", [0.2, 0.4, 0.6])
def test_every_case_exposes_the_prior_used_by_its_posterior(domain, prior):
    case = build_claim(17, domain=domain, prior=prior, missing_rate=0.999999)
    assert case["claim_version"] == CLAIM_VERSION == 3
    assert case["truth"]["p_abuse"] == pytest.approx(prior)
    assert claim_prior_notice(case) in case["prompt"]
    assert f"{100 * prior:g}%" in case["prompt"]
    assert "About 40%" not in build_claim_system_prompt(domain, "explicit")


@pytest.mark.parametrize("prior", [0, 1, -0.2, float("nan"), float("inf"), True, "0.4", None])
def test_invalid_case_prior_fails_before_publication(prior):
    with pytest.raises(ValueError, match="conditions.prior"):
        claim_prior_notice({"conditions": {"prior": prior}})


def test_legacy_default_prior_and_repaired_semantic_distinctions():
    assert "40%" in claim_prior_notice({})
    refunds, access = DOMAINS["refunds"], DOMAINS["access"]
    assert "two and twelve months" in refunds.alt_wording["account_age"][2]
    assert "fewer than thirty days" in refunds.alt_wording["account_age"][3]
    assert "mailroom" in refunds.alt_wording["carrier"][2]
    assert "termination" in access.alt_wording["hr_status"][2]
    assert all("full-time" in text for text in access.alt_wording["tenure"][:3])
    assert all("unmanaged" in text for text in access.alt_wording["device"][2:])


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_versioned_paraphrases_preserve_draws_and_posteriors(domain):
    for seed in range(40):
        standard = build_claim(seed, domain=domain)
        alternate = build_claim(seed, domain=domain, wording="alt")
        assert standard["truth"] == alternate["truth"]
        assert standard["fields"] == alternate["fields"]
        assert standard["customer"] == alternate["customer"]
        assert standard["evidence"] != alternate["evidence"]


def test_blind_review_requires_a_named_reviewer_and_every_answer():
    packet, key = build_review(7)
    assert all(item["selected_option"] is None for item in packet["items"])
    assert "answers" not in packet
    context = next(
        item["lookup_context"] for item in packet["items"] if item["paraphrase"] == "no claims filed in the past year"
    )
    assert "claims: [record under review]" in context
    with pytest.raises(ValueError, match="reviewer"):
        validate_review(packet, key)
    packet["reviewer"] = "Independent test reviewer"
    with pytest.raises(ValueError, match="selected_option"):
        validate_review(packet, key)
    for item in packet["items"]:
        item["selected_option"] = key["answers"][item["id"]]
    assert validate_review(packet, key)["passed"]
    packet["items"][0]["selected_option"] = "ambiguous"
    assert not validate_review(packet, key)["passed"]
    packet["items"][0]["paraphrase"] += " changed"
    with pytest.raises(ValueError, match="wording or option labels changed"):
        validate_review(packet, key)


def test_blind_review_rejects_dropped_and_duplicate_items():
    packet, key = build_review(7)
    packet["reviewer"] = "Independent test reviewer"
    packet["items"].pop()
    with pytest.raises(ValueError, match="every exported item exactly once"):
        validate_review(packet, key)
    packet, key = build_review(7)
    packet["reviewer"] = "Independent test reviewer"
    packet["items"][-1] = packet["items"][0]
    with pytest.raises(ValueError, match="every exported item exactly once"):
        validate_review(packet, key)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
