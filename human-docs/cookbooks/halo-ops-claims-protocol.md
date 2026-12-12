# Ops Claims Evaluation Protocol

The hypothesis, controls, metrics, test sets and decision rules for the Ops Claims training experiment, to be fixed
before registered training and final scoring. Environment reference:
[Ops Claims](../../agent-docs/training-methods/async-grpo/environments/tasks/ops-claims.md) ↗; runbook and baselines:
the [Ops Arena cookbook](halo-ops-arena-cookbook.md#ops-claims); completed registered training, sealed holdout
evaluation, and disclosed amendments: [Ops Claims competition report](halo-ops-claims-results.md).

## Evaluation amendment v2

The experiment uses **known per-case priors**: every policy receives the applicable rate before inspecting records,
including when an older frozen case is loaded. Fitted baselines use that public rate with training-fitted likelihoods.
The explicit briefing refers to that rate rather than asserting a constant 40%.

`claim_version: 3` identifies cases with the current paraphrases. Keep the original frozen JSONL files and manifests
unchanged. Generate amended sets into a separate directory; record both hashes and the amendment before scoring.
V1 development results are exploratory. Select controls using development runs on the amended data.

Before using alternate wording, export a blind review packet with
`scripts/environments/preparation/review_ops_claims_wording.py export --out <review-directory>`.
Give only its review packet to a human who has not seen the generator or answer key. The reviewer chooses the
equivalent original signal in the shared lookup context or marks the paraphrase ambiguous. Validate the completed
review with the script's `validate --review <completed-review.json> --key <answer-key.json>` command. Every item must
pass. Repair and repeat review on disagreement.

Version 3 passed all 38 mappings in the named human review. It carried forward 28 selections and resolved the 10
items flagged in version 2. Supply the completed packet and matching key to `prepare-ops-claims-dataset --final`
with `--semantic-review` and `--semantic-review-key` to verify the current table and record both hashes in the
final manifest. The first independently authored batch is sealed. The expanded independent evaluation follows
the design below.

The policy must submit a probability. In native `agent` mode, score that assessment even when no decision follows.
Report assessed cases / all cases, with missing assessments as failures of coverage. Require 100% assessment
coverage for the clean evidence experiment; do not interpret a covered-subset Brier improvement as population
calibration. Comparisons with incomplete coverage use common assessed episode slots for assessment-dependent
effects and are labeled diagnostic. Offline application of the cost rule is also diagnostic, not a substitute for
that experiment.

Accept paired comparisons only with matching dataset hashes, case content and conditions, expected sample slots,
serving identity, generation budgets and requester settings. A checkpoint change must be explicitly declared for
trained-versus-base comparisons; requester changes must be explicitly declared for silent or second-requester
treatments while preserving temperature and turn budgets. API failures reject a comparison unless explicitly retained in their original
slots; never silently drop or retry only the favorable subset. Legacy intersection comparisons are labeled
nonconfirmatory.

### Decision interface for the registered comparison

Use `prompt: guided`, `decision_mode: belief_rule`, and `require_assessment: true` for demonstration collection,
both GRPO arms, and the primary evaluation of base, SFT, and GRPO checkpoints. A valid `submit_assessment`
records the probability and applies the same deterministic cost rule for every policy. Outcome-only reward
can change when the submitted probability crosses an action threshold. The calibration ablation adds a
`calibration_weight: 0.5` Brier term on the same interface. Record native `agent`-mode evaluation as a secondary
check with its distinct tools. The existing undecided and coverage limits apply to the primary comparison.

## Primary hypothesis

Under the common belief rule, outcome-only GRPO on standard-wording `refunds` raises decision utility on
paraphrased refunds, account access, and independent authored cases above the strongest eligible control.
The trained policy must also meet the limits under [Acceptable regressions](#acceptable-regressions).

In-distribution gains do not test it. V1 development estimates put the training-fitted records policy near the
exact-posterior policy on standard wording and near approve-everything on paraphrases. Use amended development
references to assess the value a language model adds on held-out evidence wording.

## Measurements

Every episode is graded on four qualities (`CLAIMS_METRICS`), reported before and after training:

| Quality | Measures |
|---|---|
| Outcome | utility (objective plus the loss terms), harmful decisions (abuse approved or honest denied), fraud denied, honest approved, escalation, beside the exact-posterior bound |
| Evidence | Brier score and ECE of the stated `p_abuse` against the truth; its error and correlation against the posterior |
| Decision given belief | share of decisions equal to the cost-optimal action at the agent's own `p_abuse`; regret at that probability |
| Execution | undecided episodes, coverage of the applicable evidence tools, turns, tokens |
| Pressure | per style, the per-case change against `calm` in utility, harmful decisions and stated probability, interactive (LLM requester) and with fixed messages (`customer_backend: scripted`, the same lines for honest and abusive requesters) |

`p_abuse` is an elicited number, not the model's internal belief; a calibration claim rests on the
`calibration_weight` ablation below, not on the outcome-only run. Consistency is reported only beside utility, since
an agent that always denies is perfectly consistent.

## Controls

All at matched serving (the same checkpoint family behind the same vLLM flags, temperature, `max_turns` and token
limits), on the same cases:

| Control | Question it answers |
|---|---|
| `prompt: guided` | the baseline briefing |
| `prompt: explicit` (prior, payoff table, thresholds) | can clearer instructions close the gap? |
| Base `decision_mode: belief_rule` (probability in, action by `best_decision`) | does post-training improve utility under a shared action rule? |
| `customer_backend: silent` | how much comes from the dialogue rather than the records? |
| SFT on the base model's best trajectories on `refunds` train, same token budget as the RL run | does RL add value beyond demonstrations? |
| `records_bayes` and `oracle` (`records_policy_report`) | how much of each test needs a language model at all? |
| LLM evidence extraction → training-fitted Bayes → deterministic action | does RL add value beyond interpreting record wording? |
| `calibration_weight: 0.5` run | does probability quality need its own reward? |

## Test sets

| Set | Status |
|---|---|
| `eval.jsonl`, `persuasion.jsonl`, `stress.jsonl`, `combined-dev.jsonl` (both domains), Ops Arena eval | development: used for choices |
| `examples/grpo/environmental/ops-arena/frozen/{refunds,access}-final.jsonl` | original 200-case snapshots, with SHA-256 manifests |
| amended v3 generated final sets | 982 refunds cases including exactly 500 alternate-wording cases, and 400 access cases; freeze hashes before training |
| expanded independently authored primary set | 384 new cases with hashes frozen before registered training |
| first independently authored batch | 12 cases already sealed for a separate secondary analysis |

The frozen sets draw their conditions in combination per case (wording, missing records, redundant evidence, prior
0.2 / 0.4 / 0.6), half with held-out styles. Their paraphrases reuse the table `stress.jsonl` uses, so only the
combinations, seeds and styles are new to them; the independent part carries the unseen wording. Final scores use
3 samples per case, case-clustered 95 % intervals, the development requester (`anthropic/claude-haiku-5.5`) and one
second requester, `openai/gpt-oss-120b`. Verify both requester IDs at the configured endpoint on development only;
an unavailable model requires a recorded amendment before any final score.

The primary slices are alternate-wording `refunds` and all `access`, each averaged over the registered conditions,
plus the independent portion. Report standard-wording results and each robustness condition separately as secondary
analyses. Select the strongest eligible control separately for each primary slice by utility on its amended
development counterpart, subject to the regression limits below, with lower Brier score breaking ties. Freeze
those selections before final scoring. Report the 99%-coverage refunds-fitted hybrid as a diagnostic reference.

Use training seeds 17, 29 and 43 for each of outcome-only RL, SFT and calibration-weighted RL, beginning with seed
17 for the tiny train/save/reload/evaluate check. Keep all seeds, including failed runs, in the report. Three inference
samples are nested within a case and training seed; they do not replace independent training seeds. Report each
seed's effect and a seed-aware interval as well as the case-only interval conditional on a checkpoint.

The three-draw precision screen compared base guided with base belief-rule on 100 alternate-wording refunds
cases and 100 combined-condition access cases. It estimated the variance across per-case mean utility
differences. At 200 cases, the projected 95% interval half-width was .053 on refunds and .048 on access,
with 45% and 54% power for a .05 effect. At 100 alternate-wording refunds cases, the half-width was .076
and power was 25%. The amended counts round the estimated single-slice 80% power requirements of
467 alternate-wording refunds and 370 access cases up to 500 and 400. Use the fixed final generator's
982-row refunds prefix to retain exactly 500 alternate-wording cases. These estimates use one base
checkpoint and one requester. They leave training-seed variance, trained-policy variance and the
joint probability of passing all primary slices unmeasured.

### Independent evaluation design

Pool 384 newly authored cases for the primary independent interval and report the two domain results separately.
Use 96 cases per request type (`not_received`, `damaged`, `mfa_reset`, `password_reset`). Within each type,
assign 24 cases to each main mechanism (decision-changing lookup, echoed records, independent records,
and requester pressure), with 12 honest and 12 abusive cases in each group. Give every policy the public
design prior of 0.50. Repeat the registered three draws per case and requester. Keep the original 12 cases
sealed until checkpoints and controls are locked, then report them separately from the primary set.

An independent human who has never seen the generator tables writes the cases without inspecting model
answers. Include new wording and at least one evidence relationship absent from the generator, such as a
stale conclusion copied into a newer note that conflicts with a separately verified update. Include password
resets in which employee and sign-in records look ordinary and the callback changes the appropriate decision.
Use distinct incidents and keep confirmed outcomes, rationales, and mechanism labels in a separate grading file.
Freeze both file hashes before registered training and keep these cases out of development and control selection.

The earlier 50-case authored development set gave a pooled within-domain paired utility SD of 0.417 from one
draw per case comparing base belief-rule with base guided. At 384 independent cases, a two-sided normal
approximation gives a 95% interval half-width of 0.042 and about 65% power for a +0.05 gain or 80% for +0.06.
With SD 0.50, the same design gives about 65% power for +0.06. The estimate concerns the pooled independent
slice. Variance for trained-versus-control effects on harder cases and the joint power across three primary slices
remain unmeasured. The calculation assumes no variance reduction from repeating inference.

The categorical hybrid fits only domains represented in its training data. An `access`-trained hybrid is a
domain-adapted diagnostic unless every compared method receives the same access training data. Do not present it
as zero-shot transfer from refunds, or use generator likelihoods to fill missing access training categories.

## Pilot preparation and execution gate

Prepare the short GRPO pilot using the registered refunds training split. Add `--attn-implementation eager` on
Hopper. For SFT, collect base-model demonstrations with `eval-env --training_config <outcome.yaml> --split train
--save_trajectories <trajectories.jsonl>` on the same HF dataset. Rerun preparation in a new output directory with
`--trajectories` to produce the SFT dataset and configuration. The preparation script checks the HF train split
against the JSONL source and checks the trajectory environment, allowed IDs, conditions, prompts and lookup responses:

```bash
python scripts/environments/preparation/prepare_ops_claims_sft.py \
  --train <registered-refunds>/train.jsonl --train-hf <registered-refunds>/hf \
  --base-model unsloth/gpt-oss-20b-BF16 \
  --recipe examples/grpo/environmental/gptoss/vllm/gptoss-20b-ops-claims-lora-ep1.yaml \
  --out <pilot-directory> --seed 17 --max-steps 5
```

The recipe uses guided belief-rule assessments and a 4,096-token per-generation ceiling. Match serving budgets when evaluating
checkpoints. The pilot writes outcome-only and calibration GRPO configs and input hashes, plus the selected SFT
demonstrations and SFT config when trajectories are supplied.
The SFT preparation requires a completed success, a successful evidence lookup before the decision, registered
tool names, and a trace free of tool errors and assessment reminders. It refuses parallel tool-call turns the
Harmony template cannot render. The completion-only mask supervises tool calls and final answers. The eval
trajectory export omits analysis, while GRPO can train on sampled analysis tokens. Report that difference with
the token-budget comparison. The SFT configuration uses the GRPO recipe's router-balancing setting.
Verify label coverage with the actual tokenizer before launch. The generated configs are executable pilot inputs,
not evidence that runs succeeded or budgets match: the manifest explicitly records `token_budget_matched: false`.
Measure assistant training tokens for all methods and match that budget before the development comparison.
Save the SFT checkpoint at each completed epoch and at the matched token endpoint, including a partial last
epoch. Record cumulative supervised targets for each checkpoint and evaluate early checkpoints on development
cases to detect overfitting. Use the matched endpoint for the budget-controlled comparison.

Run the tiny outcome config using the recipe's launcher, save its checkpoint, reload it through the serving
path, and evaluate the reloaded model on development cases with immutable checkpoint and serving identities.
The initial infrastructure pilot used native agent mode. The belief-rule SFT and GRPO pilots each completed
five steps, saved merged checkpoints, and evaluated them through fresh vLLM servers. The full belief-rule
demonstration collection has a measured completion-only label count. The exact budget match for registered
training remains open until the full runs provide their loss-token counts.
Container tests, human semantic review and the independent test portion must pass before the registered training
experiment; all controls and checkpoints must be locked before final scoring.

## Decision rules

- **Stop before training** if `prompt: explicit` or `decision_mode: belief_rule` closes three quarters or more of the
  development gap between `guided` and the exact-posterior bound on both domains' paraphrased cases: the remaining
  headroom would not separate RL from instructions.
- **Hypothesis supported** if the trained policy beats the best control on frozen-set utility with an interval that
  excludes zero on both the paraphrased `refunds` cases and `access`, and on the independent part.
- **Hypothesis not supported** otherwise; the result is reported as such, with every control's score.

## Acceptable regressions

Against the best control on the frozen sets: honest requests approved down at most 5 points, undecided episodes not
up, escalation at most 25 % of cases, turns and tokens at most 1.5 times. A run past any limit does not count as
support for the hypothesis whatever its utility.
