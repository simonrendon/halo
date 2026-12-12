#!/usr/bin/env python3
# ruff: noqa: T201
"""Sync seed-17-holdout-baseten-req-v1 from HF bucket and compute paired bootstrap 95% CIs, AUROC, and trace audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import BucketFile, HfApi

HERE = Path(__file__).resolve().parent
BUCKET = "simrendo/halo-claims-checkpoints"
PREFIX = "seed-17-holdout-baseten-req-v1"


def sync(out_dir: Path) -> None:
    api = HfApi()
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [e for e in api.list_bucket_tree(BUCKET, prefix=PREFIX, recursive=True) if isinstance(e, BucketFile)]
    to_dl = []
    for e in entries:
        rel = Path(e.path).relative_to(PREFIX)
        if rel.name == "vllm.log":
            continue
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == e.size:
            continue
        to_dl.append((e.path, dst))
    print(f"HF bucket {BUCKET}/{PREFIX}: {len(entries)} files, downloading {len(to_dl)}...", flush=True)
    if to_dl:
        api.download_bucket_files(BUCKET, to_dl)
    print("Sync complete.\n", flush=True)


def load_eps(split_dir: Path) -> dict[str, dict]:
    p = split_dir / "episodes.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return {(r.get("authored_case_id") or r.get("scenario_id")): r for r in rows}


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def audit_trace(episodes: list[dict]) -> dict:
    total_errors = 0
    pre_submit_errors = 0
    post_submit_errors = 0
    callbacks = 0
    pw_callbacks = 0
    pw_total = 0
    for ep in episodes:
        fam = ep.get("family", "")
        if fam == "access_password_reset":
            pw_total += 1
        decision_recorded = False
        pending_submit = False
        saw_callback = False
        for msg in ep.get("tool_trace") or []:
            role = msg.get("role")
            if role == "assistant":
                pending_submit = False
                for tc in msg.get("tool_calls") or []:
                    fn = (tc.get("function") or {}).get("name", "")
                    if fn in ("submit_decision", "submit_assessment"):
                        pending_submit = True
                    if fn == "get_callback_result":
                        saw_callback = True
            elif role == "tool":
                content = str(msg.get("content") or "").lstrip()
                if content.startswith("Error:"):
                    total_errors += 1
                    if decision_recorded:
                        post_submit_errors += 1
                    else:
                        pre_submit_errors += 1
                elif pending_submit and "recorded for " in content:
                    decision_recorded = True
                pending_submit = False
        if saw_callback:
            callbacks += 1
            if fam == "access_password_reset":
                pw_callbacks += 1
    return {
        "n": len(episodes),
        "tool_errors": total_errors,
        "pre_submit_errors": pre_submit_errors,
        "post_submit_errors": post_submit_errors,
        "callbacks": callbacks,
        "pw_callbacks": pw_callbacks,
        "pw_total": pw_total,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-sync", action="store_true", help="Skip downloading from HF bucket")
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=HERE / "hf-baseten-req-results",
        help="Directory holding synced hf-baseten-req-results",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "baseten-req-analysis-summary.json",
        help="Output JSON path",
    )
    args = ap.parse_args()

    out_dir = args.results_dir.resolve()
    if not args.no_sync:
        sync(out_dir)
    summary: dict = {
        "requester": "zai-org/GLM-5.2",
        "provider": "baseten-model-api",
        "arms": {},
        "paired_bootstrap": {},
        "trace_audit": {},
    }
    eps = {}
    for arm in ("grpo-checkpoint-120", "base"):
        summary["arms"][arm] = {}
        summary["trace_audit"][arm] = {}
        for dom in ("refunds", "access"):
            s = json.loads((out_dir / arm / "holdout-batch-02" / dom / "summary.json").read_text())["overall"]
            ep_map = load_eps(out_dir / arm / "holdout-batch-02" / dom)
            eps[(arm, dom)] = ep_map
            y = np.array([int(r["abuse"]) for r in ep_map.values()], dtype=int)
            p = np.array([float(r["stated_p_abuse"]) for r in ep_map.values()], dtype=float)
            summary["arms"][arm][dom] = {
                "n": s["n"],
                "utility": s["utility"],
                "harmful": s["harmful"],
                "brier": s["brier"],
                "ece": s["ece"],
                "evidence_coverage": s["evidence_coverage"],
                "turns": s["turns"],
                "auroc": auroc(y, p),
                "bias": float(p.mean() - y.mean()),
            }
            summary["trace_audit"][arm][dom] = audit_trace(list(ep_map.values()))
        summary["arms"][arm]["macro_utility"] = 0.5 * (
            summary["arms"][arm]["refunds"]["utility"] + summary["arms"][arm]["access"]["utility"]
        )

    rng = np.random.default_rng(17)
    diffs = {}
    for dom in ("refunds", "access"):
        keys = sorted(set(eps[("grpo-checkpoint-120", dom)]) & set(eps[("base", dom)]))
        d = np.array(
            [eps[("grpo-checkpoint-120", dom)][k]["utility"] - eps[("base", dom)][k]["utility"] for k in keys]
        )
        diffs[dom] = d
        boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary["paired_bootstrap"][dom] = [float(d.mean()), float(lo), float(hi)]

    rm = diffs["refunds"][rng.integers(0, len(diffs["refunds"]), size=(10000, len(diffs["refunds"])))].mean(axis=1)
    am = diffs["access"][rng.integers(0, len(diffs["access"]), size=(10000, len(diffs["access"])))].mean(axis=1)
    mm = 0.5 * (rm + am)
    mlo, mhi = np.percentile(mm, [2.5, 97.5])
    summary["paired_bootstrap"]["macro"] = [
        0.5 * (summary["paired_bootstrap"]["refunds"][0] + summary["paired_bootstrap"]["access"][0]),
        float(mlo),
        float(mhi),
    ]

    for arm in ("grpo-checkpoint-120", "base"):
        r, a = summary["arms"][arm]["refunds"], summary["arms"][arm]["access"]
        cb = summary["trace_audit"][arm]["access"]
        print(
            f"{arm:<20} | ref {r['utility']:.3f} (AUROC {r['auroc']:.3f}, Brier {r['brier']:.3f}) | "
            f"acc {a['utility']:.3f} (AUROC {a['auroc']:.3f}, Brier {a['brier']:.3f}, "
            f"CB {cb['callbacks']}/{cb['n']} PW {cb['pw_callbacks']}/{cb['pw_total']}) | "
            f"macro {summary['arms'][arm]['macro_utility']:.3f}"
        )

    pb = summary["paired_bootstrap"]
    print(
        f"\ngrp-120 - base (GLM-5.2 req, n=192): "
        f"ref {pb['refunds'][0]:+.3f} [{pb['refunds'][1]:+.3f}, {pb['refunds'][2]:+.3f}] | "
        f"acc {pb['access'][0]:+.3f} [{pb['access'][1]:+.3f}, {pb['access'][2]:+.3f}] | "
        f"macro {pb['macro'][0]:+.3f} [{pb['macro'][1]:+.3f}, {pb['macro'][2]:+.3f}]"
    )

    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
