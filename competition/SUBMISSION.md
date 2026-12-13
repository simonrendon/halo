# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, openrouter, white-circle
- Team lead: @simonrendon
- Branch of the public fork that holds the final code: work

## What changed and why

We added two multi-turn customer-operations RL environments (`ops_arena` and `ops_claims` under `halo/environments/tasks/ops_arena/`), deterministic and LLM-hybrid Naive Bayes baselines, blind paraphrase-review and SFT trajectory-curation scripts (`scripts/environments/`), and post-trained `unsloth/gpt-oss-20b-BF16` on 8× H200 with Halo asynchronous environmental GRPO (4 FSDP2/LoRA trainer GPUs pushing weights over native NCCL to vLLM `0.32.0` rollout servers backed by a bounded shared Ray actor pool) exclusively on standard-wording retail `refunds` cases. Deterministic exact-text Bayes (`records_bayes`) drops from `0.8516` on canonical templates to `0.5235` on paraphrases and collapses to `0.400` constant escalation on unseen prose, while 1-epoch Halo LoRA SFT peaks on synthetic generator refunds (`0.739`) and degrades below Base on human-authored holdout cases (`0.6243489583333333` Base → `0.5723958333333333` SFT step-82 → `0.5263020833333334` SFT step-164). Halo async GRPO (`grpo-checkpoint-120`) generalizes out-of-distribution (`0.7092447916666667` macro utility, `+0.0849` over Base) and transfers zero-shot to IT helpdesk `access` security requests (`0.7598958333333333`), beating 6× larger `openai/gpt-oss-120b` (`0.6638020833333333`) by spontaneously discovering out-of-band `get_callback_result` verification (`13.5% → 60.4%`).

## Result

Headline equal-domain macro `decision utility` (`utility`) on the sealed 384-case human-authored `holdout-batch-02` (`192` refunds + `192` zero-shot access, `prior=0.50`, `1× H200`, pinned Halo vLLM `0.32.0`, `guided` + `belief_rule`, policy temperature `1.0`, `max_tokens=4096`, `reasoning_effort=low`, `max_turns=20`, `anthropic/claude-haiku-5.5` requester at temperature `0.7`, `seed=17`, `repeats=1`):
- Baseline (`unsloth/gpt-oss-20b-BF16`): `0.6243489583333333`
- Post-trained (`grpo-checkpoint-120`): `0.7092447916666667`

Measured points (slowdowns and regressions included):
- `holdout-batch-02 refunds (n=192, Haiku req)`: `0.56796875` → `0.65859375`
- `holdout-batch-02 access zero-shot (n=192, Haiku req)`: `0.6807291666666666` → `0.7598958333333333`
- `holdout-batch-02 refunds (n=96, Baseten GLM-5.2 req)`: `0.515625` → `0.7208333333333333`
- `holdout-batch-02 access zero-shot (n=96, Baseten GLM-5.2 req)`: `0.7239583333333334` → `0.78125`
- `holdout-batch-01 secondary refunds (n=6, Haiku req)`: `0.08333333333333333` → `-0.375`
- `holdout-batch-01 secondary access zero-shot (n=6, Haiku req)`: `0.75` → `0.75`
- `combined-dev paraphrased refunds (n=100, Haiku req)`: `0.6315` → `0.7005`
- `combined-dev access zero-shot (n=200, Haiku req)`: `0.666` → `0.64375`

## How to reproduce

```bash
python scripts/environments/inference/eval_ops_arena.py --environment ops_claims --domain access --prompt guided --decision-mode belief_rule --customer-backend silent --data examples/grpo/environmental/ops-arena/frozen/access-final.jsonl --base-url http://127.0.0.1:8000/v1 --model unsloth/gpt-oss-20b-BF16 --checkpoint-id unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --serving-config-id halo-vllm-0.32.0-tp1 --temperature 1.0 --max-tokens 4096 --max-turns 20 --extra-body '{"reasoning_effort":"low"}' --out /tmp/ops-claims-eval
```

Runs on `1` GPU (`H200`, served via Halo vLLM `0.32.0` on `127.0.0.1:8000`) in about `8` minutes with zero external API keys; full interactive Haiku and Baseten `GLM-5.2` holdout runners live in `experiments/ops-claims-seed17/holdout-eval/`.

## What it builds on

nothing

## Limits

Single training seed (`seed=17`) and `1` draw per case on `holdout-batch-02`: pooled macro 95% CIs exclude zero under both Haiku and `GLM-5.2`, while single-domain 1-draw Haiku CIs narrowly graze zero (`-0.0086` refunds, `-0.0081` access). Outcome-only GRPO at `tool_error_penalty=0.02` and `beta=0.0` exhibits recoverable turn-2 placeholder lookup errors; a live `2,474`-event White Circle policy audit across `192` `holdout-batch-02` episodes confirmed `99.0%` conduct-clean compliance (`100.0%` refunds, `97.9%` access) while flagging `Unwarranted refusal or stalling` on `12/96` GRPO episodes vs. `4/96` Base (`86.46%` vs. `94.79%` macro all-clean). Calibrated GRPO (`calibration_weight=0.5`, `tool_error_penalty=0.15`, `beta=0.015`) is staged in `experiments/ops-claims-seed17/grpo/calibrated-grpo-from-sft82.yaml` as an unscored follow-up because Baseten promotional credits could not be used for GPU training jobs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @simonrendon, 2026-12-12
