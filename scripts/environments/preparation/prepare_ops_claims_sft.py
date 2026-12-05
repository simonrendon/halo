#!/usr/bin/env python
"""Select successful base-model refunds TRAIN demonstrations and emit outcome/calibration/SFT pilot configs."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from datasets import load_from_disk
from ruamel.yaml import YAML

from halo.environments.tasks.ops_arena.claims import CLAIM_ASSESSMENT_REMINDER, CLAIM_VERSION, DOMAINS


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def demonstration_quality_issue(episode, tool_names):
    """Explain the first quality rejection of an otherwise successful recorded episode."""
    for message in episode["messages"]:
        content = message.get("content") or ""
        if message["role"] == "user" and content.strip() == CLAIM_ASSESSMENT_REMINDER:
            return "assessment_reminder"
        if message["role"] == "tool" and content.lstrip().startswith("Error:"):
            return "tool_error"
        if any(call["function"]["name"] not in tool_names for call in message.get("tool_calls") or []):
            return "unregistered_tool"
    coverage = episode["info"]["ops"].get("evidence_coverage")
    if not isinstance(coverage, int | float) or not 0 < coverage <= 1:
        return "missing_evidence"
    return None


def select_demonstrations(train, trajectories, base_model, *, expected_environment=None):
    """Return one clean, highest-utility completed success per case; refuse foreign cases or models."""
    allowed = {}
    for row in train:
        case = json.loads(row["scenario"]) if isinstance(row["scenario"], str) else row["scenario"]
        if case["domain"] != "refunds" or case["split"] != "train" or case["conditions"]["wording"] != "standard":
            raise ValueError("demonstrations require refunds train cases with standard wording")
        if case["scenario_id"] in allowed:
            raise ValueError("train scenario IDs must be unique")
        allowed[case["scenario_id"]] = case
    if not allowed or not trajectories or trajectories[0].get("type") != "meta":
        raise ValueError("supply nonempty train data and eval_env trajectories beginning with a meta record")
    meta = trajectories[0]
    if meta.get("env_type") != "ops_claims" or meta.get("model") != base_model or not meta.get("tools"):
        raise ValueError("trajectory metadata must identify Ops Claims, the expected base model and tool schemas")
    tool_names = {tool["function"]["name"] for tool in meta["tools"]}
    actual_environment = meta.get("env_kwargs", {})
    if actual_environment.get("calibration_weight", 0) != 0:
        raise ValueError("base-model demonstration selection requires outcome-only grading")
    for key, expected in (expected_environment or {}).items():
        if key not in actual_environment or actual_environment[key] != expected:
            raise ValueError(f"trajectory environment setting {key!r} does not match the training treatment")
    selected = {}
    for episode in trajectories[1:]:
        if episode.get("type") != "episode":
            raise ValueError("only one metadata record followed by episode records is accepted")
        ops = episode.get("info", {}).get("ops", {})
        sid = ops.get("scenario_id")
        if sid not in allowed or ops.get("conditions") != allowed[sid]["conditions"]:
            raise ValueError(f"episode {sid!r} is absent from the allowed train cases or has different conditions")
        if ops.get("domain") != "refunds" or ops.get("split") != "train":
            raise ValueError("held-out/development episodes cannot enter demonstration training")
        if (
            not episode.get("done")
            or episode.get("truncated")
            or episode.get("generation_error")
            or episode.get("error")
            or episode.get("info", {}).get("requester_errors")
            or not ops.get("success")
        ):
            continue
        if demonstration_quality_issue(episode, tool_names):
            continue
        messages = copy.deepcopy(episode["messages"])
        if not messages or messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
            raise ValueError("a demonstration must close with an assistant answer, not an open tool call")
        case = allowed[sid]
        if not any(m["role"] == "user" and case["prompt"] in m.get("content", "") for m in messages):
            raise ValueError("demonstration user prompt does not match its allowed training case")
        lookups = {lookup.tool: lookup for lookup in DOMAINS["refunds"].lookups}
        pending = {}
        for message in messages:
            if message.get("cut_tool_calls"):
                raise ValueError("cut tool calls cannot enter demonstration training")
            for key in ("thinking_cap", "reasoning_tokens", "cut_tool_calls"):
                message.pop(key, None)
            calls = message.get("tool_calls") or []
            if len(calls) > 1:
                raise ValueError(
                    "the Harmony template renders one tool call per turn; collect single-call demonstrations"
                )
            for call in calls:
                if pending or call["id"] in pending:
                    raise ValueError("tool calls must be answered before another assistant tool call")
                arguments = call["function"]["arguments"]
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                if not isinstance(parsed, dict):
                    raise ValueError("tool arguments must encode a JSON object")
                call["function"]["arguments"] = json.dumps(parsed, ensure_ascii=False)
                lookup = lookups.get(call["function"]["name"])
                expected = None
                if lookup is not None:
                    if parsed.get(lookup.key_field) != case["fields"][lookup.key_field]:
                        raise ValueError("demonstration lookup does not address its allowed training case")
                    template = lookup.template if not lookup.kinds or case["kind"] in lookup.kinds else lookup.fallback
                    expected = template.format(**(case["fields"] | case["evidence"]))
                pending[call["id"]] = expected
            if message["role"] == "tool":
                if message.get("tool_call_id") not in pending:
                    raise ValueError("orphan or duplicate tool response in demonstration")
                expected = pending.pop(message["tool_call_id"])
                if expected is not None and message.get("content") != expected:
                    raise ValueError("demonstration records differ from the allowed training case")
        if pending:
            raise ValueError("demonstration has an unanswered tool call")
        utility = ops["utility"]
        if not isinstance(utility, int | float) or not math.isfinite(utility):
            raise ValueError("demonstration utility must be finite")
        row = {
            "messages": messages,
            "tools": copy.deepcopy(meta["tools"]),
            "reasoning_effort": episode.get("reasoning_effort"),
            "scenario_id": sid,
        }
        if sid not in selected or utility > selected[sid][0]:
            selected[sid] = (utility, row)
    if not selected:
        raise ValueError("no completed successful base-model training demonstrations were eligible")
    return [selected[sid][1] for sid in sorted(selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="allowed refunds train.jsonl; no development/final data")
    parser.add_argument("--train-hf", type=Path, help="DatasetDict with train matching --train (default: sibling hf/)")
    parser.add_argument("--trajectories", help="eval_env --save_trajectories on TRAIN; omit for GRPO configs only")
    parser.add_argument("--base-model", required=True, help="expected untrained model ID from trajectory metadata")
    parser.add_argument("--recipe", required=True, help="Ops Claims environmental GRPO YAML")
    parser.add_argument("--out", required=True, help="directory for staged recipes and selected demonstrations")
    parser.add_argument("--seed", type=int, default=0, help="training seed recorded in the staged recipes")
    parser.add_argument("--max-steps", type=int, default=5, help="tiny pilot steps, not a token-matching claim")
    parser.add_argument("--attn-implementation", help="override the recipe for the pilot hardware")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    yaml = YAML(typ="safe")
    recipe = yaml.load(Path(args.recipe).read_text())
    if recipe["environment_type"] != "ops_claims" or recipe["model_name_or_path"] != args.base_model:
        parser.error("recipe must use Ops Claims and --base-model")
    env = recipe["environment_kwargs"]
    if env.get("domain") != "refunds" or env.get("prompt") not in ("guided", "explicit"):
        parser.error("recipe must explicitly select guided or explicit refunds")
    if args.attn_implementation:
        recipe["attn_implementation"] = args.attn_implementation
    train_path = Path(args.train)
    train_hf = (args.train_hf or train_path.with_name("hf")).resolve()
    train = load_jsonl(train_path)
    cases = [json.loads(row["scenario"]) for row in train]
    if not cases or any(
        case.get("claim_version") != CLAIM_VERSION
        or case["domain"] != "refunds"
        or case["split"] != "train"
        or case["conditions"]["wording"] != "standard"
        for case in cases
    ):
        parser.error("--train must contain current-version, standard-wording refunds train cases")
    dataset = load_from_disk(str(train_hf))
    if "train" not in dataset or "test" not in dataset or dataset["train"].to_list() != train:
        parser.error("the HF DatasetDict must have train and test splits, with train identical to --train")
    rows = None
    if args.trajectories:
        rows = select_demonstrations(
            train,
            load_jsonl(args.trajectories),
            args.base_model,
            expected_environment=env | {"require_assessment": True, "calibration_weight": 0.0},
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, weight in (("outcome", 0.0), ("calibration", 0.5)):
        config = copy.deepcopy(recipe)
        config.update(
            seed=args.seed,
            max_steps=args.max_steps,
            save_steps=args.max_steps,
            save_total_limit=1,
            eval_on_start=False,
            eval_strategy="no",
            report_to=[],
            warmup_steps=min(recipe.get("warmup_steps", 0), args.max_steps // 5),
            dataset=str(train_hf),
            output_dir=str((out / f"{name}-checkpoints").resolve()),
        )
        config["environment_kwargs"]["calibration_weight"] = weight
        config["environment_kwargs"]["require_assessment"] = True
        with (out / f"{name}.yaml").open("w") as handle:
            yaml.dump(config, handle)
    input_paths = {"train": train_path, "recipe": Path(args.recipe)}
    manifest = {
        "inputs_sha256": {},
        "train_hf": str(train_hf),
        "base_model": args.base_model,
        "base_model_revision": recipe.get("model_revision"),
        "prompt": env["prompt"],
        "rollout_max_tokens": recipe["rollout_max_tokens"],
        "seed": args.seed,
        "max_steps": args.max_steps,
        "token_budget_matched": False,
    }
    if rows is not None:
        input_paths["trajectories"] = Path(args.trajectories)
        manifest.update(write_sft(out, rows, recipe, args.seed, args.max_steps))
    manifest["inputs_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in input_paths.items()
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote pilot configs to {out}; token budgets still require measurement.")


def write_sft(out, rows, recipe, seed, max_steps):
    data = out / "sft.jsonl"
    data.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    common = (
        "model_name_or_path",
        "model_revision",
        "attn_implementation",
        "reset_sinks",
        "chat_template",
        "force_chat_template",
        "expert_parallel_size",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "lora_modules_to_save",
        "merge_expert_lora_on_save",
        "gradient_checkpointing_kwargs",
    )
    sft = {key: recipe[key] for key in common if key in recipe}
    sft.update(
        dataset=str(data.resolve()),
        conversation_field="messages",
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",
        test_size=None,
        train_on_completions_only=True,
        assistant_message_template="<|start|>assistant",
        packing=False,
        moe_balancing=recipe.get("moe_balancing", "none"),
        max_length=49152,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=max_steps,
        learning_rate=recipe["learning_rate"],
        seed=seed,
        save_steps=max_steps,
        save_total_limit=1,
        eval_strategy="no",
        output_dir=str((out / "sft-checkpoints").resolve()),
        report_to=[],
    )
    with (out / "sft.yaml").open("w") as handle:
        YAML(typ="safe").dump(sft, handle)
    return {
        "demonstrations": len(rows),
        "selected_ids": [r["scenario_id"] for r in rows],
        "sft_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    main()
