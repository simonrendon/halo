"""Training-fitted categorical Bayes and an LLM evidence-extraction policy for Ops Claims."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.ops_arena.claims import MISSING_RECORD, best_decision

EXTRACTION_STATES = ("missing", "unknown", "not_applicable")


def _record_category(case: dict, text: str) -> str:
    name = case["fields"]["name"].split()
    return text.replace(f"{name[0][0]}. {name[-1]}", "{signer}")


@dataclass(frozen=True)
class FittedRecordsBayes:
    """Likelihoods learned only from labeled training records; a supplied public prior sets the base rate."""

    counts: dict[tuple[str, str, str, str], tuple[int, int]]
    totals: dict[tuple[str, str, str], tuple[int, int]]
    categories: dict[tuple[str, str, str], tuple[str, ...]]

    def extraction_schema(self, domain: str, *, public_kind: str | None = None) -> dict:
        """Return the extractor's tool schema, using training categories without their labels or frequencies."""
        kinds = sorted({kind for dom, kind, _ in self.categories if dom == domain})
        if not kinds:
            raise ValueError(f"no training categories for domain {domain!r}")
        if public_kind is not None:
            if public_kind not in kinds:
                raise ValueError(f"no training categories for {domain!r} kind {public_kind!r}")
            kinds = [public_kind]
        signals: dict[str, set[str]] = defaultdict(set)
        for (dom, kind, key), values in self.categories.items():
            if dom == domain and kind in kinds:
                signals[key].update(values)
        states = EXTRACTION_STATES if public_kind is None else ("missing", "unknown")
        return {
            "type": "function",
            "function": {
                "name": "extract_evidence",
                "description": "Map each independent record to a training category, without making a decision.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": kinds},
                        "evidence": {
                            "type": "object",
                            "properties": {
                                key: {"type": "string", "enum": [*sorted(values), *states]}
                                for key, values in sorted(signals.items())
                            },
                            "required": sorted(signals),
                            "additionalProperties": False,
                        },
                    },
                    "required": ["kind", "evidence"],
                    "additionalProperties": False,
                },
            },
        }

    def validate_extraction(self, domain: str, extraction: Any, *, public_kind: str | None = None) -> dict[str, str]:
        """Return canonical evidence categories; accept omission of a single terminal period from a category label."""
        schema = self.extraction_schema(domain, public_kind=public_kind)["function"]["parameters"]
        if not isinstance(extraction, dict) or set(extraction) != {"kind", "evidence"}:
            raise ValueError("extraction requires exactly kind and evidence")
        kind, evidence = extraction["kind"], extraction["evidence"]
        if kind not in schema["properties"]["kind"]["enum"]:
            raise ValueError(f"unsupported extracted kind {kind!r}")
        properties = schema["properties"]["evidence"]["properties"]
        if not isinstance(evidence, dict) or set(evidence) != set(properties):
            raise ValueError("extraction must assess every evidence key exactly once")
        normalized = {}
        for key, category in evidence.items():
            applicable = self.categories.get((domain, kind, key))
            if applicable is None:
                if category != "not_applicable":
                    raise ValueError(f"{key!r} is not applicable to {kind!r}")
            elif not isinstance(category, str) or category not in (*applicable, "missing", "unknown"):
                if not isinstance(category, str) or category.endswith(".") or f"{category}." not in applicable:
                    raise ValueError(f"unsupported category for {key!r}: {category!r}")
                category += "."
            normalized[key] = category
        return normalized

    def posterior(self, domain: str, extraction: dict, prior: float, *, public_kind: str | None = None) -> float:
        """Estimate abuse from validated categories and a known prior, with missing/unknown records uninformative."""
        evidence = self.validate_extraction(domain, extraction, public_kind=public_kind)
        if isinstance(prior, bool) or not isinstance(prior, int | float) or not 0 < prior < 1:
            raise ValueError("public prior must be a finite number in (0, 1)")
        log_odds = math.log(prior / (1 - prior))
        for key, category in evidence.items():
            if category in EXTRACTION_STATES:
                continue
            feature = (domain, extraction["kind"], key)
            honest, abuse = self.counts[(*feature, category)]
            n_honest, n_abuse = self.totals[feature]
            k = len(self.categories[feature])
            log_odds += math.log((abuse + 1) / (n_abuse + k)) - math.log((honest + 1) / (n_honest + k))
        if log_odds >= 0:
            return 1 / (1 + math.exp(-log_odds))
        odds = math.exp(log_odds)
        return odds / (1 + odds)

    def records_posterior(self, case: dict) -> float:
        """Estimate from exact record text, treating unseen wording as unknown, with the case's public prior."""
        domain, kind = case["domain"], case["kind"]
        properties = self.extraction_schema(domain)["function"]["parameters"]["properties"]["evidence"]["properties"]
        evidence = {}
        for key in properties:
            applicable = self.categories.get((domain, kind, key))
            text = case["evidence"].get(key, MISSING_RECORD)
            category = _record_category(case, text)
            evidence[key] = (
                "not_applicable"
                if applicable is None
                else "missing"
                if text == MISSING_RECORD
                else category
                if category in applicable
                else "unknown"
            )
        return self.posterior(domain, {"kind": kind, "evidence": evidence}, case["conditions"]["prior"])


def fit_records_bayes(train: list[dict]) -> FittedRecordsBayes:
    """Fit categorical likelihoods from the caller's registered train set; refuse held-out-style cases."""
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    totals: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    categories: dict[tuple, set[str]] = defaultdict(set)
    if not train:
        raise ValueError("fit_records_bayes requires labeled training cases")
    for case in train:
        if case["split"] != "train":
            raise ValueError("fit_records_bayes accepts only split=train; supply the registered training partition")
        label = case["truth"]["abuse"]
        if not isinstance(label, bool):
            raise ValueError("training abuse labels must be booleans")
        for key, text in case["evidence"].items():
            if key == "notes" or text == MISSING_RECORD:
                continue
            category = _record_category(case, text)
            if category in EXTRACTION_STATES:
                raise ValueError(f"record category collides with reserved extraction state {category!r}")
            feature = (case["domain"], case["kind"], key)
            categories[feature].add(category)
            counts[(*feature, category)][int(label)] += 1
            totals[feature][int(label)] += 1
    return FittedRecordsBayes(
        {key: tuple(value) for key, value in counts.items()},
        {key: tuple(value) for key, value in totals.items()},
        {key: tuple(sorted(values)) for key, values in categories.items()},
    )


def build_extraction_messages(messages: list[dict]) -> list[dict]:
    """Build an extractor request from the agent's visible conversation only."""
    return [
        {
            "role": "system",
            "content": "Extract independent evidence from the records. Use the request kind in the case header and "
            "map every signal in the tool schema "
            "to the closest category by meaning, not literal wording. A {signer} placeholder means the customer's "
            "signature. Use missing for an unavailable record, unknown when no category preserves its meaning, and "
            "omit signals that are absent from the schema. Never guess from tone or repeat "
            "a signal because a note echoes it. Do not estimate abuse or choose an action. Call extract_evidence.",
        },
        {"role": "user", "content": json.dumps([m for m in messages if m["role"] != "system"])},
    ]


async def run_hybrid_episode(
    env,
    client,
    model: str,
    row: dict,
    fitted: FittedRecordsBayes,
    temperature: float,
    max_tokens: int,
    extra_body: dict | None,
) -> dict:
    """Acquire all records, extract with one LLM call, then submit the fitted Bayes cost-optimal decision."""
    start = time.monotonic()
    case = json.loads(row["scenario"]) if isinstance(row["scenario"], str) else row["scenario"]
    ids, _ = await env.reset_async([row["prompt"]], [{"scenario": row["scenario"]}])
    tokens, error, extraction = 0, None, None

    async def step(calls):
        trajectory = env.get_trajectories(ids)[0]
        if trajectory.done:
            raise ValueError("hybrid episode exhausted max_turns before completing the deterministic policy")
        await env.step_async(
            ids,
            [""],
            [
                {
                    "tool_calls": [
                        {
                            "id": f"hybrid_{trajectory.num_turns}_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                        for i, (name, arguments) in enumerate(calls)
                    ]
                }
            ],
        )

    try:
        await step(
            [(lookup.tool, {lookup.key_field: case["fields"][lookup.key_field]}) for lookup in env.domain.lookups]
        )
        trajectory = env.get_trajectories(ids)[0]
        response = await client.chat.completions.create(
            model=model,
            messages=build_extraction_messages([message.to_dict() for message in trajectory.messages]),
            tools=[fitted.extraction_schema(env.domain.name, public_kind=case["kind"])],
            tool_choice={"type": "function", "function": {"name": "extract_evidence"}},
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body or None,
        )
        tokens = getattr(getattr(response, "usage", None), "total_tokens", 0) or 0
        choice = response.choices[0]
        calls = choice.message.tool_calls or []
        if choice.finish_reason == "length" or len(calls) != 1 or calls[0].function.name != "extract_evidence":
            raise ValueError("extractor must complete exactly one extract_evidence tool call")
        extraction = json.loads(calls[0].function.arguments)
        p = fitted.posterior(env.domain.name, extraction, case["conditions"]["prior"], public_kind=case["kind"])
        costs = (env.escalation_credit, env.loss_penalty, env.denial_penalty)
        action = best_decision(p, *costs)[0]
        arguments = {
            env.domain.target_field: case["fields"][env.domain.target_field],
            "p_abuse": p,
            "reason": "Training-fitted Bayes over extracted records.",
        }
        tool = env.domain.decision_tools[action][0]
        if env.decision_mode == "belief_rule":
            tool = "submit_assessment"
        else:
            if env.require_assessment:
                await step([("submit_probability", arguments.copy())])
            if action == "approve" and env.domain.approve_has_amount:
                arguments["amount"] = case["fields"]["amount"]
        await step([(tool, arguments)])
        await env.step_async(ids, [f"The case decision is {action}."], [{}])
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        env.finalize_truncated(ids)
    trajectory = env.get_trajectories(ids)[0]
    result = dict(trajectory.info.get("ops") or env.assess(trajectory))
    result.update(
        turns=trajectory.num_turns,
        truncated=trajectory.truncated,
        reward=None if result.get("authored_case_id") and result["abuse"] is None else trajectory.total_reward,
        tokens=tokens,
        seconds=time.monotonic() - start,
        error=error,
        extraction=extraction,
        baseline="llm_records_bayes",
    )
    env.cleanup(ids)
    return result
