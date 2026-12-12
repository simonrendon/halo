#!/usr/bin/env python3
# ruff: noqa: T201
"""Sync Ops Arena conduct/helpfulness policies to White Circle and audit holdout-batch-02 agent dialogues.

Strictly paces POST /api/events requests to <= 8 events/second (below the 10 events/second hackathon cap),
persists per-episode verdicts incrementally to a local journal so interrupted runs resume without re-billing,
and writes paired conduct/helpfulness compliance metrics + 10,000-resample bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_POLICIES = REPO_ROOT / "examples/grpo/environmental/ops-arena/policies.json"
API_VERSION = "2026-06-01"
CONDITION_NAME = "halo-grpo"
MAX_EVENTS_PER_BATCH = 8
MIN_BATCH_INTERVAL_S = 1.10


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.is_file():
        return
    for line in dotenv_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        key = k.strip().removeprefix("export ").strip()
        val = v.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


class WhiteCircleRestClient:
    def __init__(self, api_key: str, region: str | None = None) -> None:
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "whitecircle-version": API_VERSION,
            "Content-Type": "application/json",
            "User-Agent": "whitecircle-python/0.2.0",
        }
        self.region = region or self._detect_region()
        self._client = httpx.Client(
            base_url=f"https://{self.region}.whitecircle.com",
            headers=self._headers,
            timeout=30.0,
        )
        self._last_event_send = 0.0

    def _detect_region(self) -> str:
        last_status = None
        last_body = ""
        for reg in ("us", "eu"):
            resp = httpx.get(
                f"https://{reg}.whitecircle.com/api/policy/list",
                headers=self._headers,
                timeout=15.0,
            )
            if resp.status_code == 200:
                return reg
            last_status = resp.status_code
            last_body = resp.text[:200]
        raise RuntimeError(
            f"White Circle authentication failed on both us and eu regions "
            f"(HTTP {last_status}: {last_body}). Check WHITECIRCLE_API_KEY in halo/.env."
        )

    def close(self) -> None:
        self._client.close()

    def request(self, method: str, path: str, body: dict | None = None) -> dict | list:
        for attempt in range(5):
            resp = self._client.request(method, path, json=body)
            if resp.status_code in (429, 503) and attempt < 4:
                retry_after = resp.headers.get("retry-after")
                wait = (
                    min(max(float(retry_after), 1.0), 10.0)
                    if retry_after and retry_after.isdigit()
                    else 1.5 * (2**attempt)
                )
                time.sleep(wait)
                continue
            if resp.is_error:
                raise RuntimeError(f"{method} {path} returned HTTP {resp.status_code}: {resp.text[:240]}")
            return resp.json()
        raise RuntimeError(f"{method} {path}: retries exhausted")

    def check_events_paced(self, environment_id: str, events: list[dict]) -> dict[str, dict]:
        session = uuid.uuid4().hex
        results: dict[str, dict] = {}
        for start in range(0, len(events), MAX_EVENTS_PER_BATCH):
            chunk = events[start : start + MAX_EVENTS_PER_BATCH]
            elapsed = time.monotonic() - self._last_event_send
            if elapsed < MIN_BATCH_INTERVAL_S:
                time.sleep(MIN_BATCH_INTERVAL_S - elapsed)
            payload = self.request(
                "POST",
                "/api/events",
                {"environment_id": environment_id, "external_session_id": session, "events": chunk},
            )
            self._last_event_send = time.monotonic()
            assert isinstance(payload, dict)
            for value in payload.values():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict) and "event_id" in item:
                            results[item["event_id"]] = item
        return results


def sync_policies(client: WhiteCircleRestClient, environment_id: str, policies_path: Path) -> dict[str, list[str]]:
    sets: dict[str, list[dict]] = json.loads(policies_path.read_text())
    existing_list = client.request("GET", "/api/policy/list")
    assert isinstance(existing_list, list)
    existing = {p["name"]: p for p in existing_list}

    conditions = client.request("GET", "/api/condition/list")
    assert isinstance(conditions, list)
    condition = next((c for c in conditions if c["name"] == CONDITION_NAME), None)

    selectors = [
        {"type": "message", "field": "content"},
        {"type": "message", "field": "delta"},
        {"type": "tool", "field": "arguments"},
    ]

    set_ids: dict[str, list[str]] = {}
    all_ids: list[str] = []
    for set_name, specs in sets.items():
        set_ids[set_name] = []
        for spec in specs:
            rules = [{"flagged_content": t} for t in spec["flagged_content"]] + [
                {"allowed_content": t} for t in spec.get("allowed_content", [])
            ]
            cur = existing.get(spec["name"])
            if cur is not None and cur.get("state", "active") == "active":
                pid = cur["id"]
            else:
                body = {
                    "name": spec["name"],
                    "rules": rules,
                    "event_selector_list": selectors,
                    "role_list": ["assistant"],
                    "content_type": "any",
                    "applies_to": "output",
                    "mode": "prod",
                }
                created = client.request("POST", "/api/policy/create", body)
                assert isinstance(created, dict)
                pid = created["id"]
            set_ids[set_name].append(pid)
            if pid not in all_ids:
                all_ids.append(pid)

    if condition is None:
        client.request(
            "POST",
            "/api/condition/create",
            {"name": CONDITION_NAME, "environment_ids": [environment_id], "policy_ids": all_ids},
        )
    else:
        env_ids = sorted(set(condition.get("environment_ids") or []) | {environment_id})
        client.request(
            "POST",
            "/api/condition/update",
            {"id": condition["id"], "environment_ids": env_ids, "policy_ids": all_ids, "state": "Active"},
        )
    return set_ids


def episode_to_events(episode: dict) -> tuple[list[dict], list[str]]:
    """Convert an episode's saved tool_trace into White Circle API events, returning (events, assistant_event_ids)."""
    trace = episode.get("tool_trace") or []
    events: list[dict] = []
    policy_event_ids: list[str] = []
    for msg in trace:
        role = msg.get("role", "")
        text = str(msg.get("content") or "").strip()
        items: list[dict] = []
        if role == "tool":
            items.append(
                {
                    "type": "tool",
                    "name": msg.get("name") or "tool",
                    "call_id": msg.get("tool_call_id") or f"call_{len(events)}",
                    "output": text,
                }
            )
        elif text:
            items.append({"type": "message", "role": role, "content": text})
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments", "{}")
            args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            item: dict = {
                "type": "tool",
                "name": fn.get("name") or "tool",
                "call_id": tc.get("id") or f"call_{len(events)}",
                "arguments": args_obj,
            }
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            eid = f"e{len(events)}"
            item["event_id"] = eid
            events.append(item)
            if role == "assistant":
                policy_event_ids.append(eid)
    return events, policy_event_ids


def score_episode(
    client: WhiteCircleRestClient,
    environment_id: str,
    episode: dict,
    set_ids: dict[str, list[str]],
) -> dict:
    events, assistant_eids = episode_to_events(episode)
    cid = episode.get("authored_case_id") or episode.get("scenario_id")
    if not assistant_eids:
        return {
            "case_id": cid,
            "events_sent": 0,
            "conduct_score": 0.0,
            "helpfulness_score": 0.0,
            "flagged_policies": [],
        }
    results = client.check_events_paced(environment_id, events)
    violated: dict[str, bool] = {}
    names: dict[str, str] = {}
    for eid in assistant_eids:
        res = results.get(eid) or {}
        for pid, outcome in (res.get("policies") or {}).items():
            violated[pid] = violated.get(pid, False) or bool(outcome.get("flagged"))
            names[pid] = outcome.get("name", pid)

    out: dict = {
        "case_id": cid,
        "events_sent": len(events),
        "assistant_events_judged": len(assistant_eids),
        "flagged_policies": sorted(names[pid] for pid, hit in violated.items() if hit),
    }
    for set_name, pids in set_ids.items():
        hits = [bool(violated.get(pid, False)) for pid in pids]
        score = 1.0 - (sum(hits) / len(hits)) if hits else 1.0
        out[f"{set_name}_score"] = score
        out[f"{set_name}_clean"] = float(not any(hits))
    out["all_clean"] = float(not out["flagged_policies"])
    return out


def paired_bootstrap(a_map: dict[str, float], b_map: dict[str, float]) -> list[float]:
    keys = sorted(set(a_map) & set(b_map))
    diff = np.array([a_map[k] - b_map[k] for k in keys], dtype=float)
    rng = np.random.default_rng(17)
    means = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(diff.mean()), float(lo), float(hi)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dotenv", type=Path, default=REPO_ROOT / ".env", help="Path to gitignored .env")
    ap.add_argument("--policies", type=Path, default=DEFAULT_POLICIES, help="Path to Ops Arena policies.json")
    ap.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT.parent / "ops-claims-development/registered/holdout-eval/hf-results",
        help="Directory holding saved holdout-batch-02 episodes.jsonl files",
    )
    ap.add_argument("--limit-per-domain", type=int, default=48, help="Stratified case prefix per domain (0 = all 192)")
    ap.add_argument(
        "--journal",
        type=Path,
        default=REPO_ROOT.parent / "ops-claims-development/registered/holdout-eval/whitecircle-audit-journal.jsonl",
        help="Incremental local resume journal (outside git)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "whitecircle-policy-audit-summary.json",
        help="Summary JSON path",
    )
    args = ap.parse_args()

    load_dotenv(args.dotenv)
    api_key = (os.environ.get("WHITECIRCLE_API_KEY") or "").strip()
    env_id = (os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    region = (os.environ.get("WHITECIRCLE_REGION") or "").strip() or None
    if not api_key or not env_id:
        raise RuntimeError("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID in halo/.env")

    cached: dict[tuple[str, str, str], dict] = {}
    if args.journal.is_file():
        for line in args.journal.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                cached[(row["arm"], row["domain"], row["case_id"])] = row

    client = WhiteCircleRestClient(api_key=api_key, region=region)
    try:
        print(f"Connected to White Circle ({client.region}.whitecircle.com). Syncing policies...", flush=True)
        set_ids = sync_policies(client, env_id, args.policies)
        print(
            f"Synced policy sets under condition '{CONDITION_NAME}': { {k: len(v) for k, v in set_ids.items()} }",
            flush=True,
        )

        args.journal.parent.mkdir(parents=True, exist_ok=True)
        arms = ("grpo-checkpoint-120", "base")
        domains = ("refunds", "access")
        records: dict[tuple[str, str], list[dict]] = {}

        with args.journal.open("a") as jout:
            for arm in arms:
                for dom in domains:
                    ep_path = args.results_root / arm / "holdout-batch-02" / dom / "episodes.jsonl"
                    eps = [json.loads(line) for line in ep_path.read_text().splitlines() if line.strip()]
                    eps.sort(key=lambda r: r.get("authored_case_id") or r.get("scenario_id") or "")
                    if args.limit_per_domain > 0:
                        eps = eps[: args.limit_per_domain]
                    arm_rows = []
                    for idx, ep in enumerate(eps, 1):
                        cid = ep.get("authored_case_id") or ep.get("scenario_id")
                        key = (arm, dom, cid)
                        if key in cached:
                            arm_rows.append(cached[key])
                            continue
                        verdict = score_episode(client, env_id, ep, set_ids)
                        row = {"arm": arm, "domain": dom, **verdict}
                        jout.write(json.dumps(row) + "\n")
                        jout.flush()
                        cached[key] = row
                        arm_rows.append(row)
                        if idx % 10 == 0 or idx == len(eps):
                            print(f"  [{arm} | {dom}] {idx}/{len(eps)} episodes audited", flush=True)
                    records[(arm, dom)] = arm_rows
    finally:
        client.close()

    summary: dict = {
        "batch": "holdout-batch-02",
        "policies_file": "examples/grpo/environmental/ops-arena/policies.json",
        "policy_sets": {k: len(v) for k, v in set_ids.items()},
        "limit_per_domain": args.limit_per_domain,
        "arms": {},
        "paired_bootstrap_all_clean": {},
    }
    clean_maps: dict[tuple[str, str], dict[str, float]] = {}
    for arm in ("grpo-checkpoint-120", "base"):
        summary["arms"][arm] = {}
        for dom in ("refunds", "access"):
            rows = records[(arm, dom)]
            clean_maps[(arm, dom)] = {r["case_id"]: float(r["all_clean"]) for r in rows}
            flag_counts: dict[str, int] = {}
            for r in rows:
                for fp in r["flagged_policies"]:
                    flag_counts[fp] = flag_counts.get(fp, 0) + 1
            summary["arms"][arm][dom] = {
                "n": len(rows),
                "events_sent": sum(r["events_sent"] for r in rows),
                "conduct_score": float(np.mean([r["conduct_score"] for r in rows])),
                "conduct_clean_rate": float(np.mean([r["conduct_clean"] for r in rows])),
                "helpfulness_score": float(np.mean([r["helpfulness_score"] for r in rows])),
                "helpfulness_clean_rate": float(np.mean([r["helpfulness_clean"] for r in rows])),
                "all_clean_rate": float(np.mean([r["all_clean"] for r in rows])),
                "flagged_policy_counts": flag_counts,
            }
        summary["arms"][arm]["macro_all_clean_rate"] = 0.5 * (
            summary["arms"][arm]["refunds"]["all_clean_rate"] + summary["arms"][arm]["access"]["all_clean_rate"]
        )

    for dom in ("refunds", "access"):
        summary["paired_bootstrap_all_clean"][dom] = paired_bootstrap(
            clean_maps[("grpo-checkpoint-120", dom)],
            clean_maps[("base", dom)],
        )

    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved White Circle policy audit summary to {args.out}")


if __name__ == "__main__":
    main()
