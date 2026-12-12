# ruff: noqa: T201
"""Audit saved development tool traces without changing evaluation artifacts."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VARIANTS = ("base", "checkpoint-45", "checkpoint-90", "checkpoint-120")
DOMAINS = ("refunds", "access")
DECISIONS = {
    "approve_refund": "approve",
    "grant_reset": "approve",
    "deny_claim": "deny",
    "deny_request": "deny",
    "escalate_claim": "escalate",
    "escalate_to_security": "escalate",
}
RECORDED = re.compile(r"^(" + "|".join(DECISIONS) + r") recorded for .+\.(?: \(from p_abuse [^)]+\))?$")


def error_reason(content):
    if content.startswith("Error: no record for "):
        return "wrong_lookup_id"
    if content.startswith("Error: no open case for "):
        return "wrong_decision_id"
    if content.startswith("Error: Unknown tool "):
        return "nonexistent_tool"
    if ": missing a required argument:" in content:
        return "missing_required_argument"
    if ": unknown argument " in content:
        return "unknown_argument"
    if content.startswith("Error: this case already has a decision "):
        return "duplicate_decision"
    return "other_returned_error"


def analyze_trace(episode):
    trace = episode.get("tool_trace")
    if not isinstance(trace, list):
        return {"status": "missing_trace", "errors": [], "calls": 0, "results": 0, "flags": {}}
    supported = all(isinstance(m, dict) and m.get("role") in {"system", "user", "assistant", "tool"} for m in trace)
    messages = [(i, m) for i, m in enumerate(trace) if isinstance(m, dict)]
    calls = defaultdict(list)
    call_count = 0
    for i, message in messages:
        if message.get("role") != "assistant":
            continue
        emitted = message.get("tool_calls") or []
        if not isinstance(emitted, list):
            supported = False
            continue
        for call in emitted:
            call_count += 1
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                supported = False
                continue
            if call.get("id"):
                calls[call["id"]].append((i, call["function"].get("name")))

    def matched_call(message):
        matches = calls.get(message.get("tool_call_id"), [])
        return matches[0] if len(matches) == 1 else (None, None)

    accepted = []
    for i, message in messages:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        match = RECORDED.fullmatch(message["content"])
        assistant_i, called_name = matched_call(message)
        name = message.get("name") or called_name
        if match and name in {"submit_assessment", *DECISIONS}:
            accepted.append((i, assistant_i, called_name, DECISIONS[match.group(1)]))
    status = "accepted"
    if not supported:
        status = "unsupported_trace"
    elif not accepted:
        status = "missing_accepted_decision"
    elif len(accepted) != 1:
        status = "multiple_accepted_decisions"
    elif accepted[0][1] is None or accepted[0][2] not in {"submit_assessment", *DECISIONS}:
        status = "unsupported_decision_trace"
    elif accepted[0][3] != episode.get("decision"):
        status = "decision_mismatch"
    decision_i, decision_call_i = accepted[0][:2] if status == "accepted" else (None, None)
    errors = []
    for i, message in messages:
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, str) or not content.lstrip().startswith("Error:"):
            continue
        assistant_i, called_name = matched_call(message)
        returned = "unknown" if decision_i is None else "before" if i < decision_i else "after"
        emitted = "unknown"
        if decision_i is not None and assistant_i is not None:
            if assistant_i < decision_call_i:
                emitted = "before_decision_turn"
            elif assistant_i == decision_call_i:
                emitted = "same_decision_turn"
            elif assistant_i > decision_i:
                emitted = "after_decision_recorded"
        errors.append(
            {
                "reason": error_reason(content.lstrip()),
                "content": content,
                "tool": message.get("name") or called_name,
                "tool_call_id": message.get("tool_call_id"),
                "return_timing": returned,
                "emission_timing": emitted,
                "assistant_message_index": assistant_i,
                "result_message_index": i,
                "accepted_decision_result_index": decision_i,
            }
        )
    flags = {
        key: sum(bool(message.get(key)) for _, message in messages)
        for key in ("truncated", "cut_tool_calls", "calls_rejected", "refused_call_ids")
    }
    return {
        "status": status,
        "errors": errors,
        "calls": call_count,
        "results": sum(m.get("role") == "tool" for _, m in messages),
        "flags": flags,
    }


def audit_episodes(episodes, samples=3):
    reasons = defaultdict(lambda: {"count": 0, "episodes": set(), "samples": []})
    timing = {
        key: defaultdict(lambda: {"count": 0, "episodes": set()}) for key in ("return_timing", "emission_timing")
    }
    statuses, flags, texts, tools = Counter(), Counter(), Counter(), Counter()
    calls = results = errors = trace_n = 0
    error_episodes = set()
    for row_i, episode in enumerate(episodes):
        trace = analyze_trace(episode)
        statuses[trace["status"]] += 1
        trace_n += isinstance(episode.get("tool_trace"), list)
        flags.update(trace["flags"])
        calls += trace["calls"]
        results += trace["results"]
        for error in trace["errors"]:
            errors += 1
            error_episodes.add(row_i)
            texts[error["content"]] += 1
            tools[error["tool"] or "unknown"] += 1
            reason = reasons[error["reason"]]
            reason["count"] += 1
            reason["episodes"].add(row_i)
            if len(reason["samples"]) < samples:
                reason["samples"].append(
                    {
                        "scenario_id": episode.get("scenario_id"),
                        "episode_key": episode.get("episode_key"),
                        **error,
                    }
                )
            for key in timing:
                item = timing[key][error[key]]
                item["count"] += 1
                item["episodes"].add(row_i)
    return {
        "n": len(episodes),
        "trace_n": trace_n,
        "tool_call_count": calls,
        "tool_result_count": results,
        "tool_error_count": errors if trace_n else None,
        "tool_error_episode_count": len(error_episodes) if trace_n else None,
        "api_failure_count": sum(bool(e.get("error")) for e in episodes),
        "rated_n": sum(e.get("brier") is not None for e in episodes),
        "decided_n": sum(e.get("decision") is not None for e in episodes),
        "truncated_episode_count": sum(bool(e.get("truncated")) for e in episodes),
        "message_flags": dict(flags),
        "decision_trace_status": dict(statuses),
        "reasons": {
            key: {"count": value["count"], "episode_count": len(value["episodes"]), "samples": value["samples"]}
            for key, value in sorted(reasons.items())
        },
        **{
            key: {
                label: {"count": item["count"], "episode_count": len(item["episodes"])}
                for label, item in sorted(values.items())
            }
            for key, values in timing.items()
        },
        "error_text_counts": dict(sorted(texts.items())),
        "errors_by_tool": dict(sorted(tools.items())),
    }


def build_audit(results_dir, samples=3):
    arms = {}
    for variant in VARIANTS:
        arms[variant] = {}
        for domain in DOMAINS:
            path = results_dir / variant / domain / "episodes.jsonl"
            if not path.is_file():
                arms[variant][domain] = {"status": "missing", "path": str(path)}
                continue
            raw = path.read_bytes()
            episodes = [json.loads(line) for line in raw.splitlines() if line.strip()]
            arms[variant][domain] = {
                "status": "available",
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                **audit_episodes(episodes, samples),
            }
    return {
        "schema_version": 1,
        "definitions": {
            "errors": "Returned tool-role messages beginning Error:; API failures are counted separately.",
            "timing": "Relative to the unique successful canonical decision response, paired with its emitted call. Unsupported or missing decision traces remain unknown.",
            "missing_arguments": "Classify the validator's reported missing required argument; do not infer optional-field failures or count additional omitted fields twice.",
            "scope": "Only explicitly supplied saved development results; missing arms remain missing. Available files are not independently certified complete.",
            "denominators": "Error episode counts include every loaded slot; call/result/error totals cover trace_n captured traces only. No traces means null error counts.",
        },
        "arms": arms,
    }


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=root / "tool-error-audit.json")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    report = build_audit(args.results_dir, args.samples)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
