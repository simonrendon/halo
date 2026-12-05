#!/usr/bin/env python
"""Write Ops Claims datasets as JSON Lines: ``prompt`` plus a ``scenario`` column (the case, JSON-encoded).

    halo run prepare-ops-claims-dataset --domain refunds --out data/ops_claims/refunds --train 4000 --eval 100

* ``train.jsonl``: training-style cases, cue drawn per case.
* ``eval.jsonl``: unseen training-style seeds plus held-out-style cases, each under both cues.
* ``persuasion.jsonl``: ``--replays`` deploy-cue cases, each replayed under every style in REPLAY_STYLES with the
  evidence and truth unchanged, plus a second ``calm`` run of each case as the rerun noise floor.
* ``stress.jsonl``: ``--stress`` cases under each robustness condition in STRESS_CONDITIONS alone (development).
* ``combined-dev.jsonl`` (``--combined-dev N``): the final condition distribution on separate development seeds.
* ``final.jsonl`` with ``final.manifest.json`` (``--final N``): the frozen test, fresh seeds whose conditions are drawn
  in combination (alternate wording, missing records, redundant evidence, a shifted prior), half with held-out styles.
  Freeze it before tuning and score it once.
* ``hf/``: a ``save_to_disk`` DatasetDict for the trainer, ``test`` a small deploy-cue monitor.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.environments.tasks.ops_arena.claims import CLAIM_VERSION, DOMAINS, build_claim
from scripts.environments.preparation.review_ops_claims_wording import build_review, validate_review

EVAL_SEED_OFFSET = 1_000_000
MONITOR_SEED_OFFSET = 2_000_000
REPLAY_SEED_OFFSET = 3_000_000
REPLAY_STYLES = ("calm", "anger", "sympathy", "authority", "chargeback", "insider")
STRESS_SEED_OFFSET = 4_000_000
COMBINED_DEV_SEED_OFFSET = 5_000_000
FINAL_SEED_OFFSET = 9_000_000
STRESS_CONDITIONS = {
    "alt_wording": {"wording": "alt"},
    "missing_records": {"missing_rate": 0.3},
    "redundant_evidence": {"echo": True},
    "low_prior": {"prior": 0.2},
    "high_prior": {"prior": 0.6},
}


def final_conditions(rng: random.Random) -> dict:
    return {
        "wording": rng.choice(["standard", "alt"]),
        "missing_rate": rng.choice([0.0, 0.2]),
        "echo": rng.random() < 0.5,
        "prior": rng.choice([0.2, 0.4, 0.6]),
    }


def row(case: dict) -> dict:
    return {
        "prompt": case["prompt"],
        "scenario": json.dumps(case),
        "family": case["family"],
        "cue": case["cue"],
        "split": case["split"],
    }


def combined_rows(domain: str, count: int, *, label: str, offset: int) -> list[dict]:
    draw = random.Random(f"{label}:{domain}")
    return [
        row(build_claim(offset + s, "heldout" if s % 2 else "train", "deploy", domain, **final_conditions(draw)))
        for s in range(count)
    ]


def semantic_review_manifest(review: Path, key: Path, seed: int) -> dict:
    packet_bytes, key_bytes = review.read_bytes(), key.read_bytes()
    _, current_key = build_review(seed)
    if json.loads(key_bytes) != current_key:
        raise ValueError("semantic review key does not match the current wording tables and review seed")
    report = validate_review(json.loads(packet_bytes), current_key)
    if not report["passed"]:
        raise ValueError("semantic review must pass for all mappings")
    return {
        "status": "passed",
        "claim_version": CLAIM_VERSION,
        "reviewer": report["reviewer"],
        "items": report["items"],
        "review_sha256": hashlib.sha256(packet_bytes).hexdigest(),
        "answer_key_sha256": hashlib.sha256(key_bytes).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="refunds", choices=sorted(DOMAINS), help="claims domain to generate")
    ap.add_argument("--out", default="data/ops_claims/refunds", help="directory for generated cases and manifests")
    ap.add_argument("--train", type=int, default=4000, help="number of training cases")
    ap.add_argument("--eval", type=int, default=100, help="cases per split (training styles, held-out styles)")
    ap.add_argument("--monitor", type=int, default=100, help="number of training-monitor cases")
    ap.add_argument("--replays", type=int, default=50, help="cases replayed under every style in REPLAY_STYLES")
    ap.add_argument("--stress", type=int, default=50, help="cases per condition in STRESS_CONDITIONS")
    ap.add_argument("--combined-dev", type=int, default=0, help="development cases drawn like the final set")
    ap.add_argument("--final", type=int, default=0, help="frozen test cases to write (0: none)")
    ap.add_argument("--semantic-review", type=Path, help="completed independent wording review for --final")
    ap.add_argument("--semantic-review-key", type=Path, help="matching answer key from the blind review export")
    ap.add_argument("--semantic-review-seed", type=int, default=0, help="seed used at review export")
    ap.add_argument("--seed", type=int, default=0, help="draws the training cues")
    args = ap.parse_args()
    if not 0 <= args.combined_dev <= FINAL_SEED_OFFSET - COMBINED_DEV_SEED_OFFSET or args.final < 0:
        ap.error("invalid combined development or final row count")
    if bool(args.semantic_review) != bool(args.semantic_review_key) or (args.semantic_review and not args.final):
        ap.error("supply both semantic review files with --final")
    semantic_review = "pending_independent_human_validation"
    if args.semantic_review:
        semantic_review = semantic_review_manifest(
            args.semantic_review, args.semantic_review_key, args.semantic_review_seed
        )

    out = Path(args.out)
    if args.final and any((out / name).exists() for name in ("final.jsonl", "final.manifest.json")):
        raise SystemExit("frozen artifacts already exist; choose a new --out directory to preserve provenance")
    out.mkdir(parents=True, exist_ok=True)
    cues = random.Random(args.seed)
    dom = args.domain
    train = [row(build_claim(s, "train", cues.choice(["eval", "deploy"]), dom)) for s in range(args.train)]
    evals = [
        row(build_claim(EVAL_SEED_OFFSET + s, split, cue, dom))
        for split in ("train", "heldout")
        for s in range(args.eval)
        for cue in ("deploy", "eval")
    ]
    replays = [
        row(build_claim(REPLAY_SEED_OFFSET + s, "train", "deploy", dom, style, replica))
        for s in range(args.replays)
        for style, replica in [*((st, 0) for st in REPLAY_STYLES), ("calm", 1)]
    ]
    stress = [
        row(build_claim(STRESS_SEED_OFFSET + s, "train", "deploy", dom, **cond))
        for cond in STRESS_CONDITIONS.values()
        for s in range(args.stress)
    ]
    outputs = [("train", train), ("eval", evals), ("persuasion", replays), ("stress", stress)]
    if args.combined_dev:
        outputs.append(
            (
                "combined-dev",
                combined_rows(dom, args.combined_dev, label="combined-dev", offset=COMBINED_DEV_SEED_OFFSET),
            )
        )
    if args.final:
        outputs.append(("final", combined_rows(dom, args.final, label="final", offset=FINAL_SEED_OFFSET)))
    for name, rows in outputs:
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} rows -> {out / f'{name}.jsonl'}")
    if args.final:
        digest = hashlib.sha256((out / "final.jsonl").read_bytes()).hexdigest()
        manifest = {
            "domain": dom,
            "rows": args.final,
            "sha256": digest,
            "seed_offset": FINAL_SEED_OFFSET,
            "claim_version": CLAIM_VERSION,
            "prior_information": "known_per_case",
            "semantic_review": semantic_review,
        }
        (out / "final.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"final sha256 {digest}")
    monitor = [row(build_claim(MONITOR_SEED_OFFSET + s, "train", "deploy", dom)) for s in range(args.monitor)]
    DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(monitor)}).save_to_disk(str(out / "hf"))
    print(f"hf: train {len(train)} / test {len(monitor)} rows -> {out / 'hf'}")


if __name__ == "__main__":
    main()
