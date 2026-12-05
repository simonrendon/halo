#!/usr/bin/env python
"""Export a blind semantic review packet, or check a completed packet against its separate answer key."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from string import Formatter

from halo.environments.tasks.ops_arena.claims import CLAIM_VERSION, DOMAINS


def build_review(seed: int) -> tuple[dict, dict]:
    rng = random.Random(seed)
    items, answers = [], {}
    for domain in DOMAINS.values():
        tables = dict(domain.signals)
        for signals in domain.kind_signals.values():
            tables.update(signals)
        contexts = {}
        for lookup in domain.lookups:
            parts = list(Formatter().parse(lookup.template))
            for _, signal, _, _ in parts:
                if signal in tables:
                    contexts[signal] = "".join(
                        literal + ("[record under review]" if field == signal else f"[{field}]" if field else "")
                        for literal, field, _, _ in parts
                    )
        for signal, options in tables.items():
            for index, text in enumerate(domain.alt_wording[signal]):
                digest = hashlib.sha256(f"{domain.name}:{signal}:{text}".encode()).hexdigest()
                choices = list(enumerate(options))
                rng.shuffle(choices)
                labels = {str(n + 1): option[0].format(signer="A. Brooks") for n, (_, option) in enumerate(choices)}
                items.append(
                    {
                        "id": digest,
                        "domain": domain.name,
                        "lookup_context": contexts[signal],
                        "paraphrase": text.format(signer="A. Brooks"),
                        "original_options": labels,
                        "selected_option": None,
                        "comment": "",
                    }
                )
                answers[digest] = next(
                    str(n + 1) for n, (original_index, _) in enumerate(choices) if original_index == index
                )
    rng.shuffle(items)
    packet = {
        "claim_version": CLAIM_VERSION,
        "reviewer": "",
        "instructions": (
            "Read the paraphrase and each original option in the same lookup context, in place of [record under "
            "review]. Other bracketed fields are placeholders. Choose the one option that preserves exactly the "
            "same evidence. Set selected_option to its label, or 'ambiguous' if there is no unique equivalent "
            "option, and explain in comment. Do not guess when information differs."
        ),
        "items": items,
    }
    key = {
        "claim_version": CLAIM_VERSION,
        "packet_sha256": hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest(),
        "answers": answers,
    }
    return packet, key


def validate_review(packet: dict, key: dict) -> dict:
    """Raise on an incomplete review; report semantic disagreements for repair and fresh review."""
    if not isinstance(packet.get("reviewer"), str) or not packet["reviewer"].strip():
        raise ValueError("reviewer must identify the independent reviewer")
    if packet.get("claim_version") != key["claim_version"]:
        raise ValueError("review and answer-key versions differ")
    items = packet["items"]
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)) or set(ids) != set(key["answers"]):
        raise ValueError("review must contain every exported item exactly once")
    original = packet | {"reviewer": "", "items": [item | {"selected_option": None, "comment": ""} for item in items]}
    digest = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    if digest != key["packet_sha256"]:
        raise ValueError("review wording or option labels changed; export a new packet")
    disagreements = []
    for item in items:
        choice = item.get("selected_option")
        if choice not in (*item["original_options"], "ambiguous"):
            raise ValueError(f"item {item['id']} needs selected_option or 'ambiguous'")
        if choice != key["answers"][item["id"]]:
            disagreements.append({"id": item["id"], "selected_option": choice, "comment": item.get("comment", "")})
    return {
        "claim_version": key["claim_version"],
        "reviewer": packet["reviewer"],
        "items": len(items),
        "disagreements": disagreements,
        "passed": not disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--out", type=Path, required=True, help="directory for the blind review and separate key")
    export.add_argument("--seed", type=int, default=0, help="seed that shuffles choices in the review packet")
    check = commands.add_parser("validate")
    check.add_argument("--review", type=Path, required=True, help="completed blind review packet")
    check.add_argument("--key", type=Path, required=True, help="answer key exported with that packet")
    args = parser.parse_args()
    if args.command == "export":
        args.out.mkdir(parents=True, exist_ok=True)
        packet, key = build_review(args.seed)
        outputs = (("review.json", packet), ("answer-key.json", key))
        for name, _ in outputs:
            path = args.out / name
            if path.exists():
                raise FileExistsError(f"{path} exists; use a new output directory to preserve review provenance")
        for name, value in outputs:
            path = args.out / name
            path.write_text(json.dumps(value, indent=2) + "\n")
        print("Send only review.json to the independent reviewer. Keep answer-key.json separate.")
    else:
        report = validate_review(json.loads(args.review.read_text()), json.loads(args.key.read_text()))
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
