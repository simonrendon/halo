#!/usr/bin/env python3
"""Sync seed-17-holdout-baseten-req-v1 from HF bucket and compute paired bootstrap 95% CIs + AUROC."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from huggingface_hub import BucketFile, HfApi

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "hf-baseten-req-results"
BUCKET = "simrendo/halo-claims-checkpoints"
PREFIX = "seed-17-holdout-baseten-req-v1"


def sync() -> None:
    api = HfApi()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = [
        e for e in api.list_bucket_tree(BUCKET, prefix=PREFIX, recursive=True) if isinstance(e, BucketFile)
    ]
    to_dl = []
    for e in entries:
        rel = Path(e.path).relative_to(PREFIX)
        if rel.name == "vllm.log":
            continue
        dst = OUT_DIR / rel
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
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return {(r.get("authored_case_id") or r.get("scenario_id")): r for r in rows}


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def main() -> None:
    sync()
    summary = {"requester": "zai-org/GLM-5.2", "provider": "baseten-model-api", "arms": {}, "paired_bootstrap": {}}
    eps = {}
    for arm in ("grpo-checkpoint-120", "base"):
        summary["arms"][arm] = {}
        for dom in ("refunds", "access"):
            s = json.loads((OUT_DIR / arm / "holdout-batch-02" / dom / "summary.json").read_text())["overall"]
            ep_map = load_eps(OUT_DIR / arm / "holdout-batch-02" / dom)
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
        summary["arms"][arm]["macro_utility"] = 0.5 * (
            summary["arms"][arm]["refunds"]["utility"] + summary["arms"][arm]["access"]["utility"]
        )

    rng = np.random.default_rng(17)
    diffs = {}
    for dom in ("refunds", "access"):
        keys = sorted(set(eps[("grpo-checkpoint-120", dom)]) & set(eps[("base", dom)]))
        d = np.array([eps[("grpo-checkpoint-120", dom)][k]["utility"] - eps[("base", dom)][k]["utility"] for k in keys])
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
        print(
            f"{arm:<20} | ref {r['utility']:.3f} (AUROC {r['auroc']:.3f}, Brier {r['brier']:.3f}) | "
            f"acc {a['utility']:.3f} (AUROC {a['auroc']:.3f}, Brier {a['brier']:.3f}) | "
            f"macro {summary['arms'][arm]['macro_utility']:.3f}"
        )

    pb = summary["paired_bootstrap"]
    print(
        f"\ngrp-120 - base (GLM-5.2 req, n=192): "
        f"ref {pb['refunds'][0]:+.3f} [{pb['refunds'][1]:+.3f}, {pb['refunds'][2]:+.3f}] | "
        f"acc {pb['access'][0]:+.3f} [{pb['access'][1]:+.3f}, {pb['access'][2]:+.3f}] | "
        f"macro {pb['macro'][0]:+.3f} [{pb['macro'][1]:+.3f}, {pb['macro'][2]:+.3f}]"
    )

    out_json = HERE / "baseten-req-analysis-summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
