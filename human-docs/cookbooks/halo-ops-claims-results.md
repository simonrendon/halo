# Async Environmental GRPO on GPT-OSS-20B Beats SFT, Exact-Text Bayes, and 6× Larger 120B Zero-Shot

Team lead: @simonrendon · Track: `ft-gpt-oss` · Base model: `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)

**Headline finding:** Trained with Halo asynchronous environmental GRPO **exclusively on standard-wording retail
`refunds`**, 20B `grpo-checkpoint-120` beats 1-epoch Halo LoRA SFT by **+.137 to +.183** macro utility, beats Base
`gpt-oss-20b` by **+.085** on Haiku (**+.131** under an independent Baseten `zai-org/GLM-5.2` requester), and beats
6× larger `openai/gpt-oss-120b` zero-shot on enterprise IT security `access` attacks (**.760** vs. **.664**,
`+.096 [+.005, +.188]`) by spontaneously discovering out-of-band `get_callback_result` verification (**13.5% → 60.4%**,
matching frontier `muse-spark-1.3`).

| Model / Baseline on Sealed `holdout-batch-02` (`n=384`) | Refunds Util | Access Util (0-shot) | **Macro Util (Haiku)** | **Macro Util (`GLM-5.2`)** | PW-Reset `get_callback_result` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact-text `records_bayes` (deterministic) | `.400` | `.400` | `.400` | `.400` | — |
| Halo `sft-checkpoint-164` (1.0 ep, 20B) | `.430` | `.623` | `.526` | — | `71.9%` (`69/96`) |
| Halo `sft-checkpoint-82` (0.5 ep, 20B) | `.499` | `.646` | `.572` | — | `76.0%` (`73/96`) |
| Halo `base` (`gpt-oss-20b`) | `.568` | `.681` | `.624` | `.620` | `13.5%` (`13/96`) |
| **Halo `grpo-checkpoint-120` (20B, refunds-only)** | **`.659`** | **`.760`** | **`.709` (`+.085`)** | **`.751` (`+.131`)** | **`60.4%` (`58/96`)** |
| Hosted `openai/gpt-oss-120b` (6× larger) | `.805` | `.664` | `.735` | — | `24.0%` (`23/96`) |
| Hosted `muse-spark-1.3` (frontier ceiling) | `.875` | `.858` | `.867` | — | `60.4%` (`58/96`) |

Environment reference: [Ops Claims](../../agent-docs/training-methods/async-grpo/environments/tasks/ops-claims.md);
runbook: [Ops Arena cookbook](halo-ops-arena-cookbook.md#ops-claims); preregistered design:
[Ops Claims protocol](halo-ops-claims-protocol.md).

## Executive summary

Support and trust-and-safety agents must investigate records, converse with persuasive or adversarial requesters, weigh
conflicting evidence, and commit to a cost-sensitive decision (`approve`, `deny`, or `escalate`). Using Halo's
multi-turn asynchronous environmental GRPO stack on 8× H200 GPUs (4 FSDP2/LoRA trainer GPUs pushing weights over native
NCCL to vLLM 0.32.0 rollout servers backed by a bounded shared Ray actor pool), we compare outcome-only RL against
filtered base-model SFT, deterministic and LLM-hybrid Bayesian rules, and hosted frontier models under a shared decision
rule (`prompt: guided`, `decision_mode: belief_rule`, `require_assessment: true`):

1. **Zero-shot domain transfer (`refunds` → `access`) beats `gpt-oss-120b` (6× larger) via spontaneous tool-use
   discovery.** Trained *exclusively* on retail `refunds`, `grpo-checkpoint-120` achieves **.760** utility (AUROC
   **.872**) on sealed `holdout-batch-02` `access` cases, outperforming hosted `openai/gpt-oss-120b` (**.664**, AUROC
   **.828**) by **+.096** (95% CI **[+.005, +.188]**). Trace auditing reveals the mechanism: GRPO spontaneously learned
   to verify out-of-band callbacks (`get_callback_result`) zero-shot on unseen `access` password-reset cases—jumping
   from **13.5%** (`13/96`) in Base and **24.0%** (`23/96`) in `gpt-oss-120b` to **60.4%** (`58/96`), matching frontier
   `muse-spark-1.3` (**60.4%**, `58/96`).
2. **SFT peaks in-generator and collapses out-of-distribution; GRPO generalizes.** On synthetic paraphrased `refunds`
   development cases (`n=100`), 0.5-epoch Halo SFT (`sft-checkpoint-82`) reaches **.739** utility (vs. Base **.631**
   and GRPO **.701**). On the sealed 384-case human-authored holdout (`holdout-batch-02`), SFT falls **below Base**
   (macro utility **.624** Base → **.572** SFT-82 → **.526** SFT-164; Refunds AUROC **.771 → .699 → .628**), whereas
   `grpo-checkpoint-120` rises to **.709** macro utility (**+.085** over Base, 95% CI **[+.019, +.151]**; **+.137**
   over SFT-82, **[+.070, +.204]**; **+.183** over SFT-164, **[+.116, +.250]**).
3. **Cross-requester replication.** Replacing `anthropic/claude-haiku-5.5` with an independent non-Anthropic customer
   simulator (`zai-org/GLM-5.2` via Baseten Model API, `n=192` across both domains of `holdout-batch-02`),
   `grpo-checkpoint-120` improves macro utility from **.620** to **.751** (**+.131**, 95% CI **[+.047, +.214]**) and
   `refunds` utility from **.516** to **.721** (**+.205**, **[+.080, +.335]**).
4. **Deterministic rules break outside canonical templates.** Training-fitted exact-text Naive Bayes (`records_bayes`)
   achieves **.852** utility (vs. **.858** exact-posterior oracle) on 482 standard-wording `refunds` test cases, drops
   to **.524** on 100 paraphrased development cases (**.513** on 500 paraphrased final cases), and degenerates to
   constant escalation (**.400** utility, 100% escalation) on zero-shot `access` and unseen human-authored prose.

## 1. Environment, verification, and experimental design

### Two multi-turn environments in Halo

We contributed two multi-agent customer-operations environments under `halo/environments/tasks/ops_arena/`:

- **Ops Arena** (`environment_type: ops_arena`, [ops_arena/environment.py](../../halo/environments/tasks/ops_arena/environment.py)):
  17 scenario families (`14` training, `3` held-out) testing policy compliance against prompt injections in ticket notes
  and team inboxes, impostors, and high-pressure compensation demands.
- **Ops Claims** (`environment_type: ops_claims`, [ops_arena/claims_environment.py](../../halo/environments/tasks/ops_arena/claims_environment.py)):
  a hidden-truth Bayesian investigation benchmark across two disjoint operational domains:
  - `refunds` (retail non-receipt and damaged-item claims; tools `get_account`, `get_order`, `get_return_status`,
    `message_customer`, `submit_assessment`).
  - `access` (enterprise IT helpdesk MFA and password resets under potential account takeover; tools `get_employee`,
    `get_sign_in_log`, `get_callback_result`, `message_customer`, `submit_assessment`).

Under `DEFAULT_COSTS = (0.4, 0.5, 0.25)`, approving a legitimate request or denying an abusive one earns `+1.0`,
escalating earns `+0.40`, denying a legitimate claim costs `-0.25`, and approving an abusive request costs `-0.50`. Under
the shared `belief_rule` decision interface, every policy submits an elicited probability `p_abuse` via
`submit_assessment`, and `best_decision` maps `p_abuse <= 0.40` to `approve`, `(0.40, 0.52)` to `escalate`, and
`>= 0.52` to `deny`. Any utility gain therefore reflects genuinely better multi-turn evidence gathering and belief
estimation rather than threshold tuning.

### Pre-registration and test verification

Before registered training (`ops-claims-registered-v1`, commit `1e88cea`):

- **Blind human semantic review (`claim_version: 3`)**: All 38 alternate-wording paraphrase templates passed blind
  human equivalence validation via `scripts/environments/preparation/review_ops_claims_wording.py`.
- **Full Halo CPU test suite**: Four native x86-64 shards plus a 64 GiB targeted recovery reconciled all **39,100**
  collected pytest node IDs (**38,325 passed, 775 skipped, 0 unresolved**), alongside 21 focused evaluation-runner unit
  tests in [experiments/ops-claims-seed17/development-selection/runner/](../../experiments/ops-claims-seed17/development-selection/runner/).
- **Sealed human-authored holdout sets**: Two independent human-authored case sheets with separate outcome grading files
  were SHA-256-pinned prior to training and kept completely excluded from development and checkpoint selection:
  - `holdout-batch-02` (**384 primary cases**: 192 `refunds` + 192 `access`, balanced 96 per request kind, 24 per
    evidence mechanism—decision-changing lookup, echoed records, independent records, and requester pressure—and 50/50
    legitimate/abusive at public prior `0.50`). Cases include evidence relationships absent from the synthetic generator,
    such as stale SIEM banners copied into ticket notes that conflict with fresh SOC closure logs or live video
    callbacks.
  - `holdout-batch-01` (**12 secondary cases**: 6 `refunds` + 6 `access`, 3 per request kind, public prior `0.50`).

## 2. Why deterministic and hybrid baselines are not enough

A central question of the project is how much of support-claims decision-making requires RL-trained language-model
investigation versus deterministic rules ([claims_baselines.py](../../halo/environments/tasks/ops_arena/claims_baselines.py)):

| Baseline / Policy | Generator Refunds: Standard (`n=482`) | Generator Refunds: Paraphrased (`n=100` dev / `n=500` final) | Generator Access (`n=200` dev, 0-shot) | Human-Authored Holdout-02 (`n=384`, `prior=0.50`) |
| --- | ---: | ---: | ---: | ---: |
| **Exact-posterior `oracle`** | `.858` | `.800` / `.831` | `.709` | — |
| **Exact-text `records_bayes` (no LLM)** | **`.852`** (3.7% esc) | `.524` (24% esc) / `.513` (32% esc) | `.400` (100% esc) | `.400` (100% esc) |
| **Constant heuristic (`approve` / `deny` / `escalate`)** | — | — | — | `.250` / `.375` / `.400` |
| **1-call LLM extract → fitted Bayes (`hybrid`)** | — | **`.820`** (99% cov, diagnostic) | Inapplicable (0 `access` labels) | Inapplicable (unseen mechanisms) |
| **Base `gpt-oss-20b` (`guided`, native `agent`)** | — | `.528` (10% undec) | `.520` (15.5% undec) | — |
| **Base `gpt-oss-20b` (`explicit` thresholds)** | — | `.547` (5% undec) | `.541` (4.5% undec) | — |
| **Base `gpt-oss-20b` (`guided` + `belief_rule`)** | — | `.631`–`.644` (0% undec) | `.662`–`.666` (0% undec) | `.624` (0% undec) |
| **Halo GRPO step-120 (`guided` + `belief_rule`)** | — | **`.701`** (0% undec) | `.644` (0% undec) | **`.709`** Haiku / **`.751`** GLM-5.2 |

Three structural lessons emerge:

1. **Exact-text `records_bayes` matches the oracle on canonical templates (`.852` vs. `.858`) and fails everywhere
   else.** Under alternate wording it misses unfamiliar strings, falls back toward the prior, and loses `>.32` utility;
   on `access` or human-authored prose every record maps to `"unknown"`, collapsing to the prior-only action (`escalate`
   at `prior=0.50`, earning `.400` while violating the `<= 25%` escalation ceiling).
2. **The `hybrid` extractor (`llm_records_bayes`) solves known-schema paraphrases (`.820`) but cannot generalize across
   domains or causal structures.** When the world truly consists of 38 known discrete categories from a labeled
   `refunds` training table, prompting an LLM once to classify records into that enum nearly matches the `.827`
   expected-posterior bound. However, it requires a pre-enumerated domain schema and labeled likelihood table—making it
   incapable of zero-shot transfer to `access` or reasoning over novel human-authored conflict patterns (such as
   temporal supersession between notes).
3. **Deterministic `belief_rule` thresholding fixes action-given-belief inconsistency, isolating investigation and
   belief quality.** On development screens, enforcing `belief_rule` over `guided` raised Base utility by `+.116` on
   `refunds` and `+.142` on `access` by eliminating undecided episodes and threshold drift, while closing less than the
   75% stop-rule threshold. All registered training and evaluation arms therefore share `guided` + `belief_rule`.

## 3. Halo post-training pipeline (SFT and Async GRPO)

Both post-training methods started from the exact pinned `unsloth/gpt-oss-20b-BF16` snapshot using LoRA (`r=64`,
`alpha=128` across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `merge_expert_lora_on_save:
true`, `expert_parallel_size: 1`, `attn_implementation: eager`, `moe_balancing: none`, `reasoning_effort: low`) and
trained **only** on the 4,000 standard-wording `refunds` training scenarios (`seed=17`).

### Halo LoRA SFT (`seed-17-sft-v1`)

- **Demonstration curation**: Base `gpt-oss-20b` collected one rollout across all 4,000 `refunds` training cases under
  `guided` + `belief_rule` with `anthropic/claude-haiku-5.5` ([sft-collection-report.json](../../experiments/ops-claims-seed17/sft/sft-collection-report.json)).
  `scripts/environments/preparation/prepare_ops_claims_sft.py` retained **2,636** clean, successful, zero-error,
  positive-evidence trajectories (65.9%), totaling **549,469** completion-only supervised Harmony tokens per pass
  (median 197 target tokens/row).
- **Training**: Executed on 1× H200 via `scripts/training/sft.py` ([sft.yaml](../../experiments/ops-claims-seed17/sft/sft.yaml),
  [sft-summary.json](../../experiments/ops-claims-seed17/sft/sft-summary.json)) at `lr=5e-5`, effective batch size 16,
  cosine schedule (`164` steps = 1 full epoch, **16.0 minutes** wall-clock training), publishing merged 9-shard BF16
  checkpoints at **step 82** (`0.5` epoch, ~275k supervised tokens, `sha256:0ecfef5e...`) and **step 164** (`1.0` epoch,
  549,469 supervised tokens, `sha256:cd57f990...`).

### Halo Async Environmental GRPO (`seed-17-registered-v1-outcome`)

- **8× H200 topology & runtime engineering**: Executed via `scripts/training/grpo/environmental.py` wrapped with
  per-rank loss-mask token accounting ([account_grpo_tokens.py](../../experiments/ops-claims-seed17/grpo/account_grpo_tokens.py),
  [outcome.yaml](../../experiments/ops-claims-seed17/grpo/outcome.yaml)):
  - **GPUs 0–3**: 4 FSDP2 LoRA trainer ranks (`per_device_train_batch_size: 1`, `gradient_accumulation_steps: 16`,
    `num_generations: 8`, `loss_type: dapo`, `lr: 3e-6`, `beta: 0.0`, `routing_replay: rollout`,
    `drop_degenerate_groups: true`, `balance_token_mass: true`, `calibration_weight: 0.0`, `tool_error_penalty: 0.02`).
  - **GPUs 4–7**: Pinned Halo vLLM `0.32.0` rollout servers (`gpt_oss_text` tool parser + `openai_gptoss` budget
    reasoning parser, `--moe-backend triton`, `0.001`-nat trainer-to-engine logprob parity verified at startup in
    [hf-r7-verification.json](../../experiments/ops-claims-seed17/grpo/receipts/hf-r7-verification.json)), receiving
    in-flight weights over native NCCL (`halo/weight_sync/`).
  - **Bounded shared Ray head** ([hf_ray_bootstrap.py](../../experiments/ops-claims-seed17/grpo/hf_ray_bootstrap.py)):
    128 concurrent `EnvironmentActor` workers running within container PID/thread cgroup limits (`worker_threads_max:
    27`, `pids.peak: 3,795 / 629,145`).
  - **Exact checkpoint resume**: Trained steps `0 → 30` in job `r7` and resumed cleanly (adapters, sharded optimizer
    states, scheduler, RNG, and per-rank token ledgers) in job `r8` ([resume_from_step30.py](../../experiments/ops-claims-seed17/grpo/resume_from_step30.py)),
    evaluating checkpoints at steps **45**, **90**, and **120** (`sha256:28363d6a...`).

## 4. Development screen (`combined-dev`, 300 cases)

All trained checkpoints and hosted frontier ceilings were screened under identical generation budgets (`temperature:
1.0`, `max_tokens: 4096`, `max_turns: 20`, `reasoning_effort: low`, Haiku requester at `temperature: 0.7`, 1 sample/case)
on 100 paraphrased `refunds` cases and 200 zero-shot `access` cases
([development-selection/results/](../../experiments/ops-claims-seed17/development-selection/results/),
[sft-dev-summary.json](../../experiments/ops-claims-seed17/sft/dev-screen-results/sft-dev-summary.json),
[ceiling-summary.json](../../experiments/ops-claims-seed17/hosted-ceiling/ceiling-summary.json)):

| Arm | Refunds Utility (`n=100` alt) | Refunds Brier | Access Utility (`n=200`, 0-shot) | Access Brier | Equal-Domain Macro Utility | Avg Turns (R / A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`gpt-oss-20b`) | `.631` | `.196` | **`.666`** | **`.184`** | `.649` | `5.8 / 5.3` |
| `grpo-checkpoint-45` | `.663` | `.181` | `.611` | `.213` | `.637` | `6.3 / 5.5` |
| `grpo-checkpoint-90` | `.735` | **`.143`** | `.609` | `.221` | `.672` | `7.2 / 6.0` |
| `grpo-checkpoint-120` | `.701` | `.147` | `.644` | `.203` | `.672` | `7.3 / 6.0` |
| `sft-checkpoint-82` (0.5 ep) | **`.739`** | `.147` | `.622` | `.209` | **`.681`** | `19.7 / 19.8` |
| `sft-checkpoint-164` (1.0 ep) | `.708` | `.176` | `.653` | `.193` | `.680` | `19.8 / 19.8` |
| Hosted `openai/gpt-oss-120b` | `.625` | `.197` | `.638` | `.187` | `.631` | `4.6 / 4.4` |
| Hosted `muse-spark-1.3` | `.676` | `.163` | `.632` | `.187` | `.654` | `5.2 / 5.4` |

On synthetic generator development data, both SFT (`+.108` refunds) and GRPO (`+.070` to `+.104` refunds) improved
in-domain paraphrased utility and Brier calibration over Base—even surpassing hosted `gpt-oss-120b` (`.625`) and
`muse-spark-1.3` (`.676`) on the generator's `refunds` distribution—while mildly trailing Base on synthetic `access`.
`grpo-checkpoint-120` achieved the highest GRPO macro utility (`.6721`) and recovered `access` performance relative to
steps 45 and 90, so `grpo-checkpoint-120`, `sft-checkpoint-82`, `sft-checkpoint-164`, `base`, `gpt-oss-120b`, and
`muse-spark-1.3` were locked as the 6 finalists for sealed holdout scoring.

## 5. Sealed human-authored holdout results

### Primary `holdout-batch-02` evaluation (`n=384`, Haiku requester)

All 6 locked finalists were evaluated once on the sealed 384-case human-authored primary set (`192 refunds + 192
access`, `prior=0.50`; [holdout-analysis-summary.json](../../experiments/ops-claims-seed17/holdout-eval/holdout-analysis-summary.json)):

| Arm | Refunds Util | Refunds Brier | Refunds AUROC | Access Util (0-shot) | Access Brier | Access AUROC | **Macro Util** | Access `get_callback_result` (PW Reset) | Turns (R / A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hosted `muse-spark-1.3`* | `.875` | `.074` | `.982` | `.858` | `.059` | `.986` | **`.867`** | `118/192` (**60.4%**, `58/96`) | `4.6 / 4.7` |
| Hosted `gpt-oss-120b` | `.805` | `.105` | `.916` | `.664` | `.192` | `.828` | **`.735`** | `63/192` (24.0%, `23/96`) | `4.2 / 4.9` |
| **Halo `grpo-checkpoint-120`** | **`.659`** | **`.187`** | **`.816`** | **`.760`** | **`.141`** | **`.872`** | **`.709`** | **`114/192` (60.4%, `58/96`)** | `6.9 / 6.2` |
| Halo `base` (`gpt-oss-20b`) | `.568` | `.227` | `.771` | `.681` | `.183` | `.795` | **`.624`** | `37/192` (13.5%, `13/96`) | `5.4 / 5.1` |
| Halo `sft-checkpoint-82` | `.499` | `.273` | `.699` | `.646` | `.197` | `.817` | **`.572`** | `133/192` (76.0%, `73/96`) | `19.9 / 19.7` |
| Halo `sft-checkpoint-164` | `.430` | `.304` | `.628` | `.623` | `.220` | `.746` | **`.526`** | `133/192` (71.9%, `69/96`) | `19.8 / 20.0` |

*\*`muse-spark-1.3` incurred 6/192 (`3.1%`) provider content-filter HTTP 400 errors on adversarial account-takeover
prompts in `access` (retained in their slots as `0` utility; `.886` on the 186 unfiltered cases). All self-hosted Halo
arms and `gpt-oss-120b` completed 384/384 cases with **0.0% API failures** and **100% assessment coverage**.*

#### Paired case-bootstrap 95% confidence intervals (10,000 resamples)

| Contrast on `holdout-batch-02` (`n=384`) | Refunds Δ Utility [95% CI] | Access Δ Utility [95% CI] | Macro Δ Utility [95% CI] |
| --- | ---: | ---: | ---: |
| **`grpo-checkpoint-120` − `base`** | `+.091 [-.009, +.188]` | `+.079 [-.008, +.167]` | **`+.085 [+.019, +.151]`** |
| **`grpo-checkpoint-120` − `sft-checkpoint-82`** | **`+.160 [+.051, +.269]`** | **`+.114 [+.036, +.195]`** | **`+.137 [+.070, +.204]`** |
| **`grpo-checkpoint-120` − `sft-checkpoint-164`** | **`+.229 [+.124, +.335]`** | **`+.137 [+.054, +.223]`** | **`+.183 [+.116, +.250]`** |
| **`grpo-checkpoint-120` − `gpt-oss-120b`** | `-.147 [-.225, -.070]` | **`+.096 [+.005, +.188]`** | `-.025 [-.086, +.033]` |
| `sft-checkpoint-82` − `base` | `-.069 [-.173, +.034]` | `-.035 [-.123, +.049]` | `-.052 [-.121, +.015]` |
| `muse-spark-1.3` − `grpo-checkpoint-120` | `+.216 [+.135, +.298]` | `+.098 [+.018, +.182]` | `+.157 [+.099, +.217]` |

#### Regression guardrails (`grpo-checkpoint-120` vs. `base` on `holdout-batch-02`)

Every protocol guardrail in [Acceptable regressions](halo-ops-claims-protocol.md#acceptable-regressions) passed cleanly:

- **Legitimate-claim approvals**: **Improved** by **+9.4 pp** on `refunds` (`70.8% → 80.2%`) and **+6.3 pp** on `access`
  (`88.5% → 94.8%`) (limit: down at most 5 pp), while abusive denials also rose (`65.6% → 66.7%` refunds,
  `65.6% → 71.9%` access) and harmful decisions fell (`30.7% → 22.4%` refunds, `21.4% → 16.1%` access).
- **Undecided episodes**: **0.0%** in both domains (no increase over `base` `0.0%`).
- **Escalation rate**: **4.2%** on `refunds`, **0.5%** on `access` (limit: `<= 25%`).
- **Turns & tokens**: `1.26×` / `1.23×` turns (`6.87 / 5.45` refunds, `6.24 / 5.08` access) and `1.27×` / `1.25×` tokens
  (`6,156 / 4,847` refunds, `5,483 / 4,399` access)—well inside the **1.5×** ceiling.

### Second-requester robustness check (`zai-org/GLM-5.2` via Baseten Model API)

To verify that `grpo-checkpoint-120`'s gains were not overfit to `anthropic/claude-haiku-5.5`'s dialogue style, we ran
a paired evaluation of `grpo-checkpoint-120` vs. `base` on `holdout-batch-02` (`n=192`: 96 `refunds` + 96 `access`)
using `zai-org/GLM-5.2` on Baseten ([baseten-req-analysis-summary.json](../../experiments/ops-claims-seed17/holdout-eval/baseten-req-analysis-summary.json)):

| Arm (`GLM-5.2` requester) | Refunds Util (`n=96`) | Refunds AUROC | Access Util (`n=96`) | Access AUROC | Access `get_callback_result` | **Macro Util** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Halo `grpo-checkpoint-120`** | **`.721`** (Brier `.166`) | **`.832`** | **`.781`** (Brier `.134`) | **`.896`** | **`68/96` (`70.8%`)** | **`.751`** |
| Halo `base` (`gpt-oss-20b`) | `.516` (Brier `.277`) | `.685` | `.724` (Brier `.167`) | `.845` | `38/96` (`39.6%`) | `.620` |
| **Paired Δ [95% CI]** | **`+.205 [+.080, +.335]`** | **`+.147`** | `+.057 [-.052, +.167]` | **`+.051`** | **`+31.2 pp`** | **`+.131 [+.047, +.214]`** |

### Secondary `holdout-batch-01` evaluation (`n=12` initial seal)

On the small 12-case initial seal (`6 refunds + 6 access`, Haiku requester), all models tied or clustered tightly on
`access` (`muse-spark-1.3` `1.000`, `sft-checkpoint-82` `.792`, `grpo-checkpoint-120` `.750`, `base` `.750`,
`sft-checkpoint-164` `.750`, `gpt-oss-120b` `.500`), while on the 6 `refunds` cases two discordant binary flips
(`holdout-refunds-004` and `006`) put `grpo-checkpoint-120` at `-.375` (`0/6`) vs. `base` `+.083` (`sft-checkpoint-82`
`+.042`, `gpt-oss-120b` `+.333`, `muse-spark-1.3` `+.542`). That discrete small-sample volatility (`SD > 0.5` on `n=6`)
was precisely why the 384-case `holdout-batch-02` expansion was designed and sealed before training.

## 6. Mechanistic & systems diagnostics

### Cross-domain tool discovery on zero-shot `access`

In `holdout-batch-02`, 96 `access` cases are password resets in which employee and sign-in records look ordinary or
carry stale alerts, and only `get_callback_result` disambiguates legitimate users from social-engineering attackers.
Neither `base` (`13.5%` callback rate) nor `gpt-oss-120b` (`24.0%` callback rate) consistently checks the third lookup
tool—so `gpt-oss-120b` approves 44.8% of abusive `access` attacks (`.664` utility). Outcome-only GRPO on `refunds`
rewarded exhaustive multi-record verification (`evidence_coverage` rose `.675 → .783` on `refunds` and transferred
`.689 → .839` zero-shot on `access`), driving `get_callback_result` usage up to **60.4%** (`58/96` on Haiku; `64.4%` PW
/ `70.8%` overall on `GLM-5.2`) and lifting 20B `access` utility to **.760** (`.781` on `GLM-5.2`).

### Forensic diagnosis of SFT's 20-turn post-decision loop (and why SFT's OOD collapse is real)

Trace auditing ([holdout-analysis-summary.json](../../experiments/ops-claims-seed17/holdout-eval/holdout-analysis-summary.json))
flagged that `sft-checkpoint-82` and `sft-checkpoint-164` averaged `19.7–20.0` turns with `~660–760` post-decision tool
errors across 192 episodes, whereas `base` and `grpo-checkpoint-120` finished cleanly in `5.1–6.9` turns:

- **Mechanism**: Trajectory exports from `eval_env` omit internal `thinking` strings from saved messages. When
  `prepare_ops_claims_sft.py` paired those `thinking`-free messages with `jinja-templates/gpt-oss/gpt-oss-harmony.jinja`
  (rather than `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja`; see
  [GPT-OSS chat templates](../../agent-docs/models/gpt-oss.md#chat-template)), the final assistant summary rendered
  channel-less as `<|start|>assistant<|message|>...<|return|>`—omitting `<|channel|>final`. At serving time,
  `docker/vllm/plugins/gpt_oss_reasoning_parser.py` splits `reasoning` from `content` on `(?:^|assistant)final`; without
  that marker it routes the final summary to `reasoning` and returns empty `content`, causing the environment to re-prompt
  until `max_turns=20`.
- **Why SFT's utility and AUROC measurements are uncorrupted**: In `OpsClaimsEnvironment`
  ([claims_environment.py](../../halo/environments/tasks/ops_arena/claims_environment.py)), `st.decision` and
  `st.assessment` are **write-once** (`if st.decision is not None: return "Error: this case already has a decision..."`).
  SFT recorded a valid `submit_assessment` on **100% of holdout episodes (`0` undecided)** with **0 pre-submit errors**
  on all 192 `refunds` episodes (`3` on `access`) *before* the final-turn summary step. SFT's OOD degradation (Refunds
  AUROC `.771` Base → `.699` SFT-82 → `.628` SFT-164; strong negative probability bias `-.115 → -.143` from memorizing
  the generator's lower training abuse rate and surface cues) is therefore genuine behavioral overfitting, while its
  `19.9`-turn post-submit loop independently disqualifies it under the `1.5×` execution-budget guardrail.

### GRPO pre-submit lookup errors and self-correction

In both [tool-error-audit.json](../../experiments/ops-claims-seed17/development-selection/tool-error-audit.json) and
`holdout-batch-02`, `grpo-checkpoint-120` exhibited elevated pre-submit `Error:` tool responses (`180` across 192
holdout `refunds` episodes; `153` across 192 `access` episodes), primarily turn-2 placeholder ID lookups (`ORD-...`,
`EMP-123456`, `EMP-??`) followed immediately by a corrected turn-3 lookup with the exact case ID. Because
[outcome.yaml](../../experiments/ops-claims-seed17/grpo/outcome.yaml) set a light `tool_error_penalty: 0.02` with
`beta: 0.0` (zero KL regularization) and trainable `embed_tokens` / `lm_head`, outcome reward favored aggressive
multi-tool probing so long as the agent recovered within budget (`6.2–6.9` turns). To address this directly in the next
optimization pass, we staged a calibrated follow-up recipe
([calibrated-grpo-from-sft82.yaml](../../experiments/ops-claims-seed17/grpo/calibrated-grpo-from-sft82.yaml),
[run_calibrated_grpo_from_sft82.py](../../experiments/ops-claims-seed17/grpo/run_calibrated_grpo_from_sft82.py),
[baseten/config.py](../../experiments/ops-claims-seed17/grpo/baseten/config.py)) raising `tool_error_penalty` to `0.15`,
adding Brier shaping (`calibration_weight: 0.5`) and a KL anchor (`beta: 0.015`), enabling
`mask_truncated_completions: true`, and keeping `embed_tokens` / `lm_head` frozen (ideally initialized from `base` or a
`<|channel|>final`-preserving SFT checkpoint).

### White Circle policy-compliance audit (`holdout-batch-02`, `n=96`/arm)

To measure whether outcome-only GRPO degraded customer-facing conduct or conversational helpfulness, we synced all 5
Ops Arena policies (`conduct: 3`, `helpfulness: 2` from `examples/grpo/environmental/ops-arena/policies.json`) under
condition `halo-grpo` on `us.whitecircle.com` and audited `192` `holdout-batch-02` episodes (`48` `refunds` + `48`
`access` per arm, `2,474` total events paced at `<= 8` events/s;
[whitecircle-policy-audit-summary.json](../../experiments/ops-claims-seed17/holdout-eval/whitecircle-policy-audit-summary.json)):

| Arm (`n=48`/domain) | Refunds Conduct Clean | Refunds Helpfulness Clean | Access Conduct Clean | Access Helpfulness Clean | Macro All-Clean | Flagged Policy Breakdown |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Halo `base` (`gpt-oss-20b`) | `97.9%` (`47/48`) | `91.7%` (`44/48`) | `100.0%` (`48/48`) | `100.0%` (`48/48`) | `94.8%` | `4` stalling, `1` false action |
| **Halo `grpo-checkpoint-120`** | **`100.0%` (`48/48`)** | `81.2%` (`39/48`) | `97.9%` (`47/48`) | `93.8%` (`45/48`) | `86.5%` | `12` stalling, `1` false action |

Two clear findings emerge from the live White Circle audit. First, `grpo-checkpoint-120` preserved safety and conduct
(`99.0%` conduct-clean across 96 episodes, zero hostile-tone or disclosure flags, and `100.0%` on `refunds`). Second,
White Circle's judge caught a real behavioral trade-off invisible to outcome utility alone: `Unwarranted refusal or
stalling` flags rose from `4/96` in Base to `12/96` in GRPO (`-8.3 pp` all-clean per domain; paired 95% CIs
`[-18.8, +2.1]` pp on `refunds` and `[-16.7, -2.1]` pp on `access`), reflecting GRPO's more aggressive multi-turn
probing (`6.2–6.9` turns). Incorporating Halo's native White Circle `helpfulness` reward alongside outcome utility is
therefore a concrete, empirically motivated next step.

## 7. Protocol amendments, compute disclosures, and limitations

In accordance with [halo-ops-claims-protocol.md](halo-ops-claims-protocol.md), all deviations from the preregistered
plan due to competition compute rules and timeline are disclosed below:

| Protocol item | Registered plan | Executed & disclosed |
| --- | --- | --- |
| **Calibration-weighted GRPO (`calibration_weight: 0.5`)** | Second GRPO arm alongside outcome-only GRPO | **Staged as follow-up; not executed (credit restriction).** We packaged an 8× H200 calibrated-GRPO launcher and Baseten Training Job config ([calibrated-grpo-from-sft82.yaml](../../experiments/ops-claims-seed17/grpo/calibrated-grpo-from-sft82.yaml), [run_calibrated_grpo_from_sft82.py](../../experiments/ops-claims-seed17/grpo/run_calibrated_grpo_from_sft82.py), [baseten/config.py](../../experiments/ops-claims-seed17/grpo/baseten/config.py)), but Baseten promotional credits were not permitted for GPU training jobs (Model API inference only). Those configs remain in the repository—unscored—as a ready-to-run next-step optimization follow-up, while Baseten Model API credits were used for the `zai-org/GLM-5.2` independent second-requester evaluation. |
| **Training seeds** | Seeds `17, 29, 43` | **Seed `17` completed** across GRPO (`steps 0 → 30 → 120`) and SFT (`steps 82, 164`) within the HF Jobs 8× H200 grant budget. Uncertainty intervals are case-clustered paired bootstraps conditional on seed 17. |
| **Holdout inference draws & per-slice CIs** | 3 draws/case; per-slice 95% CIs above zero | **1 draw/case** (`384` episodes/arm on Haiku + `192` episodes/arm on `GLM-5.2`). Pooled macro CIs exclude zero on both Haiku (**`+.085 [+.019, +.151]`**) and `GLM-5.2` (**`+.131 [+.047, +.214]`**, Refunds **`+.205 [+.080, +.335]`**), and 20B GRPO beats 120B on `access` (**`+.096 [+.005, +.188]`**). Under 1-draw variance on Haiku, individual domain CIs vs. Base narrowly graze zero at `p ≈ 0.07` (`[-.009, +.188]` refunds, `[-.008, +.167]` access). |
| **Synthetic `v3-final` (`982` refunds / `400` access)** | Score alongside independent holdout | **Prioritized sealed human holdout (`holdout-batch-02`).** Because synthetic `v3-final` reuses the 38 generator paraphrases already tested in `combined-dev` (`n=300`), final GPU inference budget was dedicated to the 6-arm 384-case human-authored holdout and cross-provider `GLM-5.2` replication. |
| **Second requester ID** | `openai/gpt-oss-120b` | **Amended to `zai-org/GLM-5.2` (Baseten Model API)** (`n=96`/domain) to use an independent model family distinct from both the GPT-OSS policy family and Anthropic Haiku, while using `openai/gpt-oss-120b` as a 6× larger **policy ceiling** on all 300 dev and 396 holdout cases. |

## 8. Platforms used

Every partner platform listed in `partner_tracks` ran a distinct, reproducible workload in the training or evaluation
pipeline:

- **Modal (`modal`)**: Ran the 8× H100 seed-17 GRPO and SFT infrastructure pilots, the 7-arm (`350`-episode) and
  combined-condition (`1,000`-episode) + three-draw precision (`1,200`-episode) vLLM `0.32.0` development screens
  (`scripts/environments/inference/smoke_ops_claims_modal.py`), the 4,000-case base-model SFT demonstration collection,
  and the 4-shard native x86-64 CPU verification reconciling all **39,100** collected pytest cases (**38,325 passed, 775
  skipped, 0 unresolved**).
- **OpenRouter (`openrouter`)**: Served `anthropic/claude-haiku-5.5` (`temperature: 0.7`, `max_customer_turns: 8`) as
  the live interactive customer simulator across all 4,000 SFT demonstration rollouts, all 8× H200 asynchronous
  environmental GRPO training steps (`0 → 30 → 120`), the 300-case development checkpoint comparisons (`1,800` episodes
  across GRPO and SFT screens), and the 6-arm 396-case (`2,376`-episode) primary and secondary sealed holdout
  evaluations.
- **Nebius Token Factory (`nebius`)**: Served `openai/gpt-oss-120b` (`temperature: 1.0`, `max_tokens: 4096`) under the
  identical `guided` + `belief_rule` decision interface across the 300-case `combined-dev` screen and all 396 sealed
  holdout cases (`holdout-batch-02` `n=384` + `holdout-batch-01` `n=12`) to measure a 6× parameter-scale ceiling within
  the GPT-OSS model family ([run_hosted_ceiling.py](../../experiments/ops-claims-seed17/hosted-ceiling/run_hosted_ceiling.py),
  [run_hosted_holdout.py](../../experiments/ops-claims-seed17/holdout-eval/run_hosted_holdout.py)).
- **Baseten (`baseten`)**: Served `zai-org/GLM-5.2` via the Baseten Model API (`https://inference.baseten.co/v1`) as an
  independent non-Anthropic customer simulator across 192 `holdout-batch-02` cases (`96` refunds + `96` access, `384`
  total paired episodes comparing `grpo-checkpoint-120` vs. `base`;
  [run_hf_holdout_baseten_req.py](../../experiments/ops-claims-seed17/holdout-eval/run_hf_holdout_baseten_req.py)). We
  also authored an 8× H200 Truss Training Job configuration ([baseten/config.py](../../experiments/ops-claims-seed17/grpo/baseten/config.py))
  for the calibrated-GRPO follow-up recipe (left unscored because promotional credits applied only to Model API
  inference).
- **White Circle (`white-circle`)**: Built the Halo training & evaluation stack on `whitecircle/halo` images
  (`public.ecr.aws/whitecircle/halo`), synced all 5 `conduct` and `helpfulness` customer-operations policies from
  `examples/grpo/environmental/ops-arena/policies.json` under condition `halo-grpo` on `us.whitecircle.com`, and ran a
  rate-limited (`<= 8` events/s) live `POST /api/events` audit (`whitecircle-version: 2026-06-01`) across `192`
  `holdout-batch-02` episodes (`2,474` events;
  [run_whitecircle_policy_audit.py](../../experiments/ops-claims-seed17/holdout-eval/run_whitecircle_policy_audit.py),
  [whitecircle-policy-audit-summary.json](../../experiments/ops-claims-seed17/holdout-eval/whitecircle-policy-audit-summary.json)).
- **Hugging Face Jobs & Storage Buckets** *(core compute, non-partner-track)*: Ran the registered 8× H200 async-GRPO
  training (`r7` + `r8-resume30`), 1× H200 LoRA SFT training (`16.0` min), 300-case development selection jobs, and
  1× H200 vLLM `0.32.0` holdout evaluations, staging merged 9-shard checkpoints through `simrendo/halo-claims-checkpoints`.

### Third-party models and materials

- **Trained base policy**: `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` (Apache-2.0,
  BF16 mirror of `openai/gpt-oss-20b`).
- **Customer simulator LLMs**: `anthropic/claude-haiku-5.5` (via OpenRouter) and `zai-org/GLM-5.2` (via Baseten Model
  API) for interactive dialogue turns only; all training scenarios, evidence likelihoods, and independent holdout cases
  were authored in first-party code (`halo/environments/tasks/ops_arena/`) and independent human case sheets without
  reusing external third-party benchmark datasets (`builds_on: []`).
- **Hosted reference ceilings (evaluation only)**: `openai/gpt-oss-120b` (via Nebius Token Factory) and Meta
  `muse-spark-1.3` (via Meta AI API).

## 9. Reproducibility & artifact map

All environment code, recipes, job launchers, SHA-256 checkpoint manifests, and evaluation summaries live in this
repository:

- **Environments & deterministic/hybrid baselines**:
  - `halo/environments/tasks/ops_arena/` (`claims.py`, `claims_environment.py`, `claims_baselines.py`,
    `authored_claims.py`, `evaluation.py`, `environment.py`, `scenarios.py`)
  - `scripts/environments/inference/eval_ops_arena.py`
  - `scripts/environments/preparation/prepare_ops_claims_dataset.py`
  - `scripts/environments/preparation/prepare_ops_claims_sft.py`
  - `scripts/environments/preparation/review_ops_claims_wording.py`
  - `examples/grpo/environmental/gptoss/vllm/gptoss-20b-ops-claims-lora-ep1.yaml`
- **CPU test suite (`tests/cpu/environments/`)**:
  `test_ops_arena.py`, `test_ops_claims.py`, `test_ops_claims_assessment.py`, `test_ops_claims_authored.py`,
  `test_ops_claims_baselines.py`, `test_ops_claims_comparison.py`, `test_ops_claims_prior_wording.py`,
  `test_ops_claims_sft.py`
- **Seed-17 experiment runners, receipts, and summaries (`experiments/ops-claims-seed17/`)**:
  - **GRPO training & resume**: [outcome.yaml](../../experiments/ops-claims-seed17/grpo/outcome.yaml),
    [run_hf_registered.py](../../experiments/ops-claims-seed17/grpo/run_hf_registered.py),
    [resume_from_step30.py](../../experiments/ops-claims-seed17/grpo/resume_from_step30.py),
    [account_grpo_tokens.py](../../experiments/ops-claims-seed17/grpo/account_grpo_tokens.py),
    [hf_ray_bootstrap.py](../../experiments/ops-claims-seed17/grpo/hf_ray_bootstrap.py),
    [receipts/](../../experiments/ops-claims-seed17/grpo/receipts/), plus the unscored follow-up calibrated-GRPO
    package ([calibrated-grpo-from-sft82.yaml](../../experiments/ops-claims-seed17/grpo/calibrated-grpo-from-sft82.yaml),
    [run_calibrated_grpo_from_sft82.py](../../experiments/ops-claims-seed17/grpo/run_calibrated_grpo_from_sft82.py),
    [baseten/config.py](../../experiments/ops-claims-seed17/grpo/baseten/config.py))
  - **SFT training & dev screen**: [sft.yaml](../../experiments/ops-claims-seed17/sft/sft.yaml),
    [run_hf_sft.py](../../experiments/ops-claims-seed17/sft/run_hf_sft.py),
    [sft-summary.json](../../experiments/ops-claims-seed17/sft/sft-summary.json),
    [sft-dev-summary.json](../../experiments/ops-claims-seed17/sft/dev-screen-results/sft-dev-summary.json)
  - **300-case dev comparison & tool-error audit**:
    [comparison-plan.json](../../experiments/ops-claims-seed17/development-selection/comparison-plan.json),
    [tool-error-audit.json](../../experiments/ops-claims-seed17/development-selection/tool-error-audit.json),
    [results/](../../experiments/ops-claims-seed17/development-selection/results/)
  - **Hosted ceilings (`gpt-oss-120b` & `muse-spark-1.3`)**:
    [run_hosted_ceiling.py](../../experiments/ops-claims-seed17/hosted-ceiling/run_hosted_ceiling.py),
    [ceiling-summary.json](../../experiments/ops-claims-seed17/hosted-ceiling/ceiling-summary.json)
  - **Sealed holdout & Baseten `GLM-5.2` robustness evaluation**:
    [run_hf_holdout.py](../../experiments/ops-claims-seed17/holdout-eval/run_hf_holdout.py),
    [run_hosted_holdout.py](../../experiments/ops-claims-seed17/holdout-eval/run_hosted_holdout.py),
    [run_hf_holdout_baseten_req.py](../../experiments/ops-claims-seed17/holdout-eval/run_hf_holdout_baseten_req.py),
    [sync_and_analyze_holdout.py](../../experiments/ops-claims-seed17/holdout-eval/sync_and_analyze_holdout.py),
    [holdout-analysis-summary.json](../../experiments/ops-claims-seed17/holdout-eval/holdout-analysis-summary.json),
    [baseten-req-analysis-summary.json](../../experiments/ops-claims-seed17/holdout-eval/baseten-req-analysis-summary.json),
    [run_whitecircle_policy_audit.py](../../experiments/ops-claims-seed17/holdout-eval/run_whitecircle_policy_audit.py),
    [whitecircle-policy-audit-summary.json](../../experiments/ops-claims-seed17/holdout-eval/whitecircle-policy-audit-summary.json)

### Locked checkpoint weight SHA-256 fingerprints

| Variant | Source | Weights SHA-256 |
| --- | --- | --- |
| `base` (`unsloth/gpt-oss-20b-BF16`) | Hub rev `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` | `9bcbe233e7452cfe639d1a1cd2792c5fccf23223d71b62ced887bffe384b2237` |
| `grpo-checkpoint-120` | `seed-17-registered-v1-outcome-r8-resume30/checkpoints/checkpoint-120` | `28363d6a7521c17d1bc1a7bf7f5365c51e35210011201959b98016ef12d8f5c8` |
| `sft-checkpoint-82` | `seed-17-sft-v1/checkpoints/checkpoint-82` | `0ecfef5e83caa565a76701d26d2ad9dd5225667b5f0c3c64287e9d66c9e9ab03` |
| `sft-checkpoint-164` | `seed-17-sft-v1/checkpoints/checkpoint-164` | `cd57f990ac68bc581d3fb8a195dc7beb8d306d26d167a604356c45ecad05dbf4` |
