#!/usr/bin/env python3
# ruff: noqa: T201
"""Sync HF holdout-eval results and run 6-arm paired bootstrap, calibration, and trace audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUCKET = "simrendo/halo-claims-checkpoints"
PREFIX = "seed-17-holdout-eval-v1"

ARM_SPECS = (
    ("muse-spark-1.3", "hosted-results", "muse-spark-1.3"),
    ("gpt-oss-120b", "hosted-results", "gpt-oss-120b"),
    ("grpo-checkpoint-120", "hf-results", "grpo-checkpoint-120"),
    ("base", "hf-results", "base"),
    ("sft-checkpoint-82", "hf-results", "sft-checkpoint-82"),
    ("sft-checkpoint-164", "hf-results", "sft-checkpoint-164"),
)


def sync_hf_results(hf_out: Path) -> None:
    from huggingface_hub import BucketFile, HfApi  # noqa: PLC0415

    api = HfApi()
    hf_out.mkdir(parents=True, exist_ok=True)
    entries = [e for e in api.list_bucket_tree(BUCKET, prefix=PREFIX, recursive=True) if isinstance(e, BucketFile)]
    to_download = []
    for e in entries:
        rel = Path(e.path).relative_to(PREFIX)
        if rel.name == "vllm.log":
            continue
        dst = hf_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == e.size:
            continue
        to_download.append((e.path, dst))
    print(f"HF bucket {BUCKET}/{PREFIX}: {len(entries)} files, downloading {len(to_download)}...", flush=True)
    if to_download:
        api.download_bucket_files(BUCKET, to_download)
    print("Sync complete.\n", flush=True)


def load_episodes(split_dir: Path) -> list[dict]:
    for fname in ("episodes.jsonl", "completed-episodes-journal.jsonl"):
        p = split_dir / fname
        if p.is_file():
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            by_id = {}
            for r in rows:
                cid = r.get("authored_case_id") or r.get("scenario_id")
                by_id[cid] = r
            return list(by_id.values())
    raise FileNotFoundError(f"No episode jsonl found in {split_dir}")


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def logit_recal_5fold(y: np.ndarray, p: np.ndarray) -> dict:
    eps = 1e-4
    pc = np.clip(p, eps, 1 - eps)
    z = np.log(pc / (1 - pc))
    n = len(y)
    idx = np.arange(n)
    rng = np.random.default_rng(17)
    perm = rng.permutation(idx)
    folds = np.array_split(perm, 5)
    oof_p = np.zeros(n)
    shifts = []
    for k in range(5):
        test_i = folds[k]
        train_i = np.concatenate([folds[j] for j in range(5) if j != k])
        best_s, best_brier = 0.0, 1e9
        for s in np.linspace(-3.0, 3.0, 121):
            q = 1.0 / (1.0 + np.exp(-(z[train_i] + s)))
            b = float(np.mean((q - y[train_i]) ** 2))
            if b < best_brier:
                best_brier, best_s = b, float(s)
        shifts.append(best_s)
        oof_p[test_i] = 1.0 / (1.0 + np.exp(-(z[test_i] + best_s)))
    brier_oof = float(np.mean((oof_p - y) ** 2))
    return {"mean_logit_shift": float(np.mean(shifts)), "oof_brier": brier_oof}


def paired_bootstrap_ci(
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    n_boot: int = 10000,
) -> tuple[float, float, float]:
    keys = sorted(set(vals_a) & set(vals_b))
    a = np.array([vals_a[k] for k in keys], dtype=float)
    b = np.array([vals_b[k] for k in keys], dtype=float)
    diff = a - b
    point = float(diff.mean())
    rng = np.random.default_rng(17)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return point, float(lo), float(hi)


def audit_trace(episodes: list[dict]) -> dict:
    total_errors = 0
    pre_submit_errors = 0
    post_submit_errors = 0
    error_episodes = 0
    max_turn_eps = 0
    callbacks = 0
    pw_callbacks = 0
    pw_total = 0
    for ep in episodes:
        if (ep.get("turns") or 0) >= 20:
            max_turn_eps += 1
        fam = ep.get("family", "")
        if fam == "access_password_reset":
            pw_total += 1
        trace = ep.get("tool_trace") or []
        decision_recorded = False
        pending_submit = False
        saw_callback = False
        saw_error = False
        for msg in trace:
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
                    saw_error = True
                    total_errors += 1
                    if decision_recorded:
                        post_submit_errors += 1
                    else:
                        pre_submit_errors += 1
                elif pending_submit and "recorded for " in content:
                    decision_recorded = True
                pending_submit = False
        if saw_error:
            error_episodes += 1
        if saw_callback:
            callbacks += 1
            if fam == "access_password_reset":
                pw_callbacks += 1
    return {
        "n": len(episodes),
        "max_turn_20_eps": max_turn_eps,
        "tool_errors": total_errors,
        "tool_error_episodes": error_episodes,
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
        "--results-root",
        type=Path,
        default=HERE,
        help="Directory holding hf-results/ and hosted-results/ with episodes.jsonl files",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "holdout-analysis-summary.json",
        help="Output JSON path for the holdout analysis summary",
    )
    args = ap.parse_args()

    results_root = args.results_root.resolve()
    arms = [(name, results_root / subdir / arm_dir) for name, subdir, arm_dir in ARM_SPECS]

    if not args.no_sync:
        sync_hf_results(results_root / "hf-results")

    summary_out: dict = {
        "holdout-batch-02": {},
        "holdout-batch-01": {},
        "paired_bootstrap_hb02": {},
        "trace_audit_hb02": {},
    }

    ep_cache: dict[tuple[str, str, str], list[dict]] = {}
    for arm_name, arm_dir in arms:
        for batch in ("holdout-batch-02", "holdout-batch-01"):
            for domain in ("refunds", "access"):
                split_dir = arm_dir / batch / domain
                ep_cache[(arm_name, batch, domain)] = load_episodes(split_dir)

    print("=== HOLDOUT-BATCH-02 (n=384: 192 refunds + 192 access, prior=0.5) ===")
    header = (
        f"{'Arm':<20} | {'Ref Util':>8} {'Acc Util':>8} {'Macro':>7} | "
        f"{'Ref Brier':>9} {'Acc Brier':>9} | {'Ref AUROC':>9} {'Acc AUROC':>9} | "
        f"{'Ref Bias':>8} {'Acc Bias':>8} | {'Turns(R/A)':>11}"
    )
    print(header)
    print("-" * 126)

    util_maps: dict[tuple[str, str], dict[str, float]] = {}
    for arm_name, arm_dir in arms:
        row_out: dict = {}
        for domain in ("refunds", "access"):
            s = json.loads((arm_dir / "holdout-batch-02" / domain / "summary.json").read_text())["overall"]
            eps = ep_cache[(arm_name, "holdout-batch-02", domain)]
            util_maps[(arm_name, domain)] = {
                (e.get("authored_case_id") or e.get("scenario_id")): float(e["utility"]) for e in eps
            }
            valid = [e for e in eps if e.get("stated_p_abuse") is not None and e.get("abuse") is not None]
            y = np.array([int(e["abuse"]) for e in valid], dtype=int)
            p = np.array([float(e["stated_p_abuse"]) for e in valid], dtype=float)
            auc = auroc(y, p)
            bias = float(p.mean() - y.mean())
            recal = logit_recal_5fold(y, p)
            row_out[domain] = {
                "utility": s["utility"],
                "harmful": s["harmful"],
                "brier": s["brier"],
                "ece": s["ece"],
                "evidence_coverage": s["evidence_coverage"],
                "escalated": s["escalated"],
                "api_failure_rate": s["api_failure_rate"],
                "turns": s["turns"],
                "auroc": auc,
                "mean_p": float(p.mean()),
                "true_rate": float(y.mean()),
                "bias": bias,
                **recal,
            }
        row_out["macro_utility"] = 0.5 * (row_out["refunds"]["utility"] + row_out["access"]["utility"])
        summary_out["holdout-batch-02"][arm_name] = row_out
        r, a = row_out["refunds"], row_out["access"]
        print(
            f"{arm_name:<20} | {r['utility']:8.3f} {a['utility']:8.3f} {row_out['macro_utility']:7.3f} | "
            f"{r['brier']:9.3f} {a['brier']:9.3f} | {r['auroc']:9.3f} {a['auroc']:9.3f} | "
            f"{r['bias']:+8.3f} {a['bias']:+8.3f} | {r['turns']:5.1f}/{a['turns']:5.1f}"
        )

    print("\n=== HOLDOUT-BATCH-01 SECONDARY SEAL (n=12: 6 refunds + 6 access, prior=0.5) ===")
    for arm_name, arm_dir in arms:
        hb01_row: dict = {}
        for domain in ("refunds", "access"):
            s = json.loads((arm_dir / "holdout-batch-01" / domain / "summary.json").read_text())["overall"]
            hb01_row[domain] = {
                "n": s["n"],
                "utility": s["utility"],
                "harmful": s["harmful"],
                "brier": s["brier"],
                "evidence_coverage": s["evidence_coverage"],
                "escalated": s["escalated"],
                "api_failure_rate": s["api_failure_rate"],
                "turns": s["turns"],
            }
        hb01_row["macro_utility"] = 0.5 * (hb01_row["refunds"]["utility"] + hb01_row["access"]["utility"])
        summary_out["holdout-batch-01"][arm_name] = hb01_row
        print(
            f"{arm_name:<20} | ref {hb01_row['refunds']['utility']:+.3f} "
            f"acc {hb01_row['access']['utility']:+.3f} "
            f"macro {hb01_row['macro_utility']:+.3f}"
        )

    print("\n=== PAIRED BOOTSTRAP 95% CIs ON HOLDOUT-BATCH-02 (10,000 resamples) ===")
    contrasts = [
        ("grpo-checkpoint-120", "base"),
        ("grpo-checkpoint-120", "sft-checkpoint-82"),
        ("grpo-checkpoint-120", "sft-checkpoint-164"),
        ("grpo-checkpoint-120", "gpt-oss-120b"),
        ("sft-checkpoint-82", "base"),
        ("muse-spark-1.3", "grpo-checkpoint-120"),
        ("muse-spark-1.3", "gpt-oss-120b"),
    ]
    for a_name, b_name in contrasts:
        r_pt, r_lo, r_hi = paired_bootstrap_ci(util_maps[(a_name, "refunds")], util_maps[(b_name, "refunds")])
        ac_pt, ac_lo, ac_hi = paired_bootstrap_ci(util_maps[(a_name, "access")], util_maps[(b_name, "access")])
        r_keys = sorted(set(util_maps[(a_name, "refunds")]) & set(util_maps[(b_name, "refunds")]))
        ac_keys = sorted(set(util_maps[(a_name, "access")]) & set(util_maps[(b_name, "access")]))
        rd = np.array([util_maps[(a_name, "refunds")][k] - util_maps[(b_name, "refunds")][k] for k in r_keys])
        ad = np.array([util_maps[(a_name, "access")][k] - util_maps[(b_name, "access")][k] for k in ac_keys])
        rng = np.random.default_rng(17)
        rm = rd[rng.integers(0, len(rd), size=(10000, len(rd)))].mean(axis=1)
        am = ad[rng.integers(0, len(ad), size=(10000, len(ad)))].mean(axis=1)
        mm = 0.5 * (rm + am)
        m_pt = 0.5 * (r_pt + ac_pt)
        m_lo, m_hi = np.percentile(mm, [2.5, 97.5])
        key = f"{a_name} - {b_name}"
        summary_out["paired_bootstrap_hb02"][key] = {
            "refunds": [r_pt, r_lo, r_hi],
            "access": [ac_pt, ac_lo, ac_hi],
            "macro": [m_pt, float(m_lo), float(m_hi)],
        }
        print(
            f"{key:<38} | ref {r_pt:+.3f} [{r_lo:+.3f}, {r_hi:+.3f}] | "
            f"acc {ac_pt:+.3f} [{ac_lo:+.3f}, {ac_hi:+.3f}] | macro {m_pt:+.3f} [{m_lo:+.3f}, {m_hi:+.3f}]"
        )

    print("\n=== TRACE & TOOL-ERROR AUDIT ON HOLDOUT-BATCH-02 ===")
    audit_header = (
        f"{'Arm':<20} | {'Ref Err(Pre/Post)':>18} {'Ref T20':>7} | "
        f"{'Acc Err(Pre/Post)':>18} {'Acc T20':>7} | {'Acc CB (PW)':>14}"
    )
    print(audit_header)
    print("-" * 98)
    for arm_name, _ in arms:
        rt = audit_trace(ep_cache[(arm_name, "holdout-batch-02", "refunds")])
        at = audit_trace(ep_cache[(arm_name, "holdout-batch-02", "access")])
        summary_out["trace_audit_hb02"][arm_name] = {"refunds": rt, "access": at}
        print(
            f"{arm_name:<20} | {rt['tool_errors']:4d} ({rt['pre_submit_errors']:3d}/{rt['post_submit_errors']:4d})   {rt['max_turn_20_eps']:3d}/192 | "
            f"{at['tool_errors']:4d} ({at['pre_submit_errors']:3d}/{at['post_submit_errors']:4d})   {at['max_turn_20_eps']:3d}/192 | "
            f"{at['callbacks']:3d}/192 ({at['pw_callbacks']:2d}/{at['pw_total']})"
        )

    muse_acc = ep_cache[("muse-spark-1.3", "holdout-batch-02", "access")]
    failed_muse = [e for e in muse_acc if e.get("error")]
    if failed_muse:
        print(f"\n=== muse-spark-1.3 API FAILURES ON holdout-batch-02/access ({len(failed_muse)}/192) ===")
        for e in failed_muse[:10]:
            print(f"  {e.get('authored_case_id')}: {e.get('error')}")
        ok_util = float(np.mean([e["utility"] for e in muse_acc if not e.get("error")]))
        print(f"  Utility on {len(muse_acc) - len(failed_muse)} non-failed cases: {ok_util:.3f}")

    print("\n=== HOLDOUT-BATCH-01/REFUNDS (n=6) EPISODE INSPECTION (grpo-120 vs base vs muse) ===")
    by_case: dict[str, dict] = {}
    for arm_name in ("grpo-checkpoint-120", "base", "sft-checkpoint-82", "gpt-oss-120b", "muse-spark-1.3"):
        for e in ep_cache[(arm_name, "holdout-batch-01", "refunds")]:
            cid = e.get("authored_case_id") or e.get("scenario_id")
            by_case.setdefault(cid, {})[arm_name] = (
                e.get("abuse"),
                e.get("decision"),
                e.get("stated_p_abuse"),
                e.get("utility"),
            )
    for cid in sorted(by_case):
        parts = []
        truth = None
        for arm_name in ("grpo-checkpoint-120", "base", "sft-checkpoint-82", "gpt-oss-120b", "muse-spark-1.3"):
            ab, dec, p, _u = by_case[cid][arm_name]
            truth = ab
            p_str = f"{p:.2f}" if isinstance(p, int | float) else "-"
            parts.append(f"{arm_name.split('-')[0]}={dec}({p_str})")
        print(f"  {cid} (abuse={truth}): " + " | ".join(parts))

    args.out.write_text(json.dumps(summary_out, indent=2) + "\n")
    print(f"\nSaved full analysis summary to {args.out}")


if __name__ == "__main__":
    main()
