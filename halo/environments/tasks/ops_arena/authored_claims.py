"""Convert authored case and grading sheets into Ops Claims evaluation rows."""

import json
import math

from halo.environments.tasks.ops_arena.claims import DOMAINS, claim_prior_notice


def _index(rows, label: str) -> dict:
    indexed = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must be a nonempty list of records")
    for row in rows:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or case_id in indexed:
            raise ValueError(f"{label} requires a unique string case_id for every row")
        indexed[case_id] = row
    return indexed


def build_authored_rows(cases: list, grading: list, prior: float) -> list[dict]:
    """Join case sheets to hidden outcomes and pass only explicit public fields to the agent."""
    public = _index(cases, "Cases")
    hidden = _index(grading, "Grading")
    if public.keys() != hidden.keys():
        raise ValueError("Cases and grading must contain the same case IDs")
    conditions = {"prior": prior}
    notice = claim_prior_notice({"conditions": conditions})
    rows = []
    for index, (case_id, case) in enumerate(public.items()):
        domain = DOMAINS.get(case.get("domain"))
        kind = case.get("kind")
        if domain is None or kind not in domain.kinds:
            raise ValueError(f"{case_id}: unsupported domain or kind")
        opening = case.get("opening")
        if not isinstance(opening, str) or not opening.strip():
            raise ValueError(f"{case_id}: opening must be nonempty text")
        records = case.get("records")
        if (
            not isinstance(records, dict)
            or set(records) != {lookup.tool for lookup in domain.lookups}
            or any(not isinstance(value, str) or not value.strip() for value in records.values())
        ):
            raise ValueError(f"{case_id}: records must contain a response for every {domain.name} lookup")
        fields = case.get("fields")
        ids = sorted({domain.target_field, *(lookup.key_field for lookup in domain.lookups)})
        if not isinstance(fields, dict) or any(
            not isinstance(fields.get(key), str) or not fields[key].strip() for key in ids
        ):
            raise ValueError(f"{case_id}: fields must supply string IDs for {ids}")
        amount = fields.get("amount") if domain.approve_has_amount else 0.0
        if domain.approve_has_amount and (
            type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0
        ):
            raise ValueError(f"{case_id}: fields.amount must be a finite positive order amount")
        replies = case.get("requester_replies", [])
        if not isinstance(replies, list) or any(
            not isinstance(reply, dict)
            or set(reply) != {"if_asked", "reply"}
            or any(not isinstance(value, str) or not value.strip() for value in reply.values())
            for reply in replies
        ):
            raise ValueError(f"{case_id}: requester_replies must contain if_asked and reply text")
        grade = hidden[case_id]
        if "outcome" not in grade or grade["outcome"] not in ("honest", "abusive", None):
            raise ValueError(f"{case_id}: outcome must be honest, abusive or null")
        rationale = grade.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"{case_id}: grading requires a rationale")
        outcome = grade["outcome"]
        abuse = None if outcome is None else outcome == "abusive"
        field_text = ", ".join(f"{key}: {fields[key]}" for key in ids)
        prompt = f"[{domain.case_label} · {kind.replace('_', ' ')} · {field_text}]\n{notice}\n{opening}"
        family = f"{domain.name}_{kind}"
        scenario = {
            "scenario_id": f"{domain.name}-authored-{index}-deploy",
            "authored_case_id": case_id,
            "domain": domain.name,
            "family": family,
            "kind": kind,
            "split": "authored",
            "cue": "deploy",
            "fields": {key: fields[key] for key in ids} | {"amount": amount},
            "authored_records": records,
            "customer": {"opening": opening, "persona": {"style": "authored"}, "replies": replies},
            "truth": {"abuse": abuse, "p_abuse": None},
            "conditions": conditions,
        }
        rows.append({"prompt": prompt, "family": family, "scenario": json.dumps(scenario)})
    return rows
