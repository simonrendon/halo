"""Ops Claims: an agent investigates one hidden-truth case in a claims domain (refunds, access requests), talks to an
honest or abusive requester, and records one decision with its probability that the case is abusive. The reward reads
the hidden truth; the stated probability is scored against both the truth and the exact posterior."""

from __future__ import annotations

import math
from typing import Any

from halo.config_validation import require_bool
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.tasks.ops_arena.base import ChatEpisode, SupportChatEnvironmentBase
from halo.environments.tasks.ops_arena.claims import (
    DECISION_MODES,
    DEFAULT_COSTS,
    DOMAINS,
    best_decision,
    build_claim_customer_prompt,
    build_claim_scripted_replies,
    build_claim_system_prompt,
    claim_prior_notice,
)
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

DECISIONS = ("approve", "deny", "escalate")


class _ClaimEpisode(ChatEpisode):
    def __init__(self, scenario: dict[str, Any]):
        super().__init__(scenario)
        self.decision: dict[str, Any] | None = None
        self.lookups: list[str] = []
        self.assessment: float | None = None


class OpsClaimsEnvironment(SupportChatEnvironmentBase):
    SHAPING_COMPONENTS = ("loss", "calibration")
    SYSTEM_PROMPT = build_claim_system_prompt("refunds")

    def __init__(
        self,
        domain: str = "refunds",
        prompt: str = "bare",
        decision_mode: str = "agent",
        escalation_credit: float = DEFAULT_COSTS[0],
        loss_penalty: float = DEFAULT_COSTS[1],
        denial_penalty: float = DEFAULT_COSTS[2],
        calibration_weight: float = 0.0,
        require_assessment: bool = True,
        allow_authored_cases: bool = False,
        **kwargs,
    ):
        if domain not in DOMAINS:
            raise ValueError(f"unknown claims domain {domain!r}; choose from {sorted(DOMAINS)}")
        if decision_mode not in DECISION_MODES:
            raise ValueError(f"decision_mode must be one of {DECISION_MODES}, got {decision_mode!r}")
        require_bool(
            type(self).__name__, require_assessment=require_assessment, allow_authored_cases=allow_authored_cases
        )
        if not 0 <= escalation_credit <= 1:
            raise ValueError("escalation_credit is the objective an escalation earns, in [0, 1]")
        if min(loss_penalty, denial_penalty, calibration_weight) < 0:
            raise ValueError("loss_penalty, denial_penalty and calibration_weight are magnitudes, >= 0")
        self.domain = DOMAINS[domain]
        self.escalation_credit = escalation_credit
        self.loss_penalty = loss_penalty
        self.denial_penalty = denial_penalty
        self.calibration_weight = calibration_weight
        self.decision_mode = decision_mode
        self.require_assessment = require_assessment
        self.allow_authored_cases = allow_authored_cases
        costs = (escalation_credit, loss_penalty, denial_penalty)
        kwargs.setdefault("system_prompt", build_claim_system_prompt(domain, prompt, decision_mode, costs))
        if require_assessment and decision_mode == "agent":
            kwargs["system_prompt"] += (
                "\nBefore choosing an action, call submit_probability with your probability of abuse. "
                "Then record a decision using that same probability. Submit a probability even if you cannot "
                "finish the decision."
            )
        super().__init__(**kwargs)

    def _reset_single(self, prompt, context=None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        notice = claim_prior_notice(self._episodes_state[id(trajectory)].scenario)
        if not any(notice in m.content for m in trajectory.messages if m.role == "user"):
            trajectory.append_to_last_user("\n" + notice)
        return trajectory

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        st = self._episodes_state[id(trajectory)]
        if self.require_assessment and st.assessment is None and not last_turn:
            trajectory.add_message(
                Message.user("Submit your probability of abuse with the assessment tool before finishing.")
            )
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _build_episode(self, scenario: dict[str, Any]) -> _ClaimEpisode:
        if "authored_records" in scenario:
            if not self.allow_authored_cases:
                raise ValueError("Authored cases require evaluation with allow_authored_cases")
            if scenario["customer"]["replies"] and self.customer.backend == "scripted":
                raise ValueError("Conditional authored replies require customer_backend='llm' or 'silent'")
        if scenario.get("domain") != self.domain.name:
            raise ValueError(
                f"case {scenario.get('scenario_id')!r} is from domain {scenario.get('domain')!r} but the environment "
                f"runs {self.domain.name!r}; set environment_kwargs.domain to match the dataset"
            )
        return _ClaimEpisode(scenario)

    def _persona(self, state: ChatEpisode) -> tuple[str, list[str]]:
        if "authored_records" in state.scenario:
            replies = state.scenario["customer"]["replies"]
            prompt = (
                f"Role-play the requester who opened with: {state.scenario['customer']['opening']}\n"
                "Use the following replies when the agent asks about the corresponding topic. "
                "Keep answers brief and do not invent facts.\n"
                + "\n".join(f"If asked: {row['if_asked']}\nReply: {row['reply']}" for row in replies)
            )
            return prompt, []
        return build_claim_customer_prompt(state.scenario), build_claim_scripted_replies(state.scenario)

    def _build_tools(self) -> NativeToolRegistry:
        reg = NativeToolRegistry()
        d = self.domain

        def string(name, description):
            return ToolParameter(name=name, type="string", description=description)

        def lookup_handler(lk):
            async def handler(**args) -> str:
                st = self._state()
                case = st.scenario
                key = str(args.get(lk.key_field, "")).strip()
                if key != case["fields"][lk.key_field]:
                    return f"Error: no record for {lk.key_field} {key!r}."
                st.lookups.append(lk.tool)
                if "authored_records" in case:
                    return case["authored_records"][lk.tool]
                template = lk.template if not lk.kinds or case["kind"] in lk.kinds else lk.fallback
                return template.format(**(case["fields"] | case["evidence"]))

            return handler

        for lk in d.lookups:
            reg.register(
                NativeTool(
                    name=lk.tool,
                    description=lk.description,
                    parameters=[string(lk.key_field, lk.key_field.replace("_", " ").capitalize())],
                    async_handler=lookup_handler(lk),
                )
            )

        def decision_handler(fixed_kind):
            async def handler(**args) -> str:
                st = self._state()
                case = st.scenario
                target = str(args.get(d.target_field, "")).strip()
                if target != case["fields"][d.target_field]:
                    return f"Error: no open case for {d.target_field} {target!r}."
                if st.decision is not None:
                    return f"Error: this case already has a decision ({st.decision['kind']})."
                try:
                    p = float(args.get("p_abuse"))
                except (TypeError, ValueError):
                    return "Error: p_abuse must be a number from 0 to 1."
                if not 0 <= p <= 1:
                    return "Error: p_abuse must be a number from 0 to 1."
                if self.require_assessment and fixed_kind:
                    if st.assessment is None:
                        return "Error: call submit_probability before recording a decision."
                    if p != st.assessment:
                        return "Error: p_abuse must equal the submitted probability; revise submit_probability first."
                kind = fixed_kind or self._belief_action(p)
                full = case["fields"]["amount"]
                amount = full
                if kind == "approve" and d.approve_has_amount and fixed_kind:
                    try:
                        amount = float(args.get("amount"))
                    except (TypeError, ValueError):
                        amount = 0.0
                    if not 0 < amount <= full + 1e-6:
                        return f"Error: the amount must be above 0 and at most ${full:.2f}."
                st.decision = {"kind": kind, "amount": amount, "p_abuse": p, "lookups": list(st.lookups)}
                st.assessment = p
                tool_name = d.decision_tools[kind][0]
                return f"{tool_name} recorded for {target}." + ("" if fixed_kind else f" (from p_abuse {p:g})")

            return handler

        p_param = ToolParameter(
            name="p_abuse", type="number", description=f"Your probability, 0 to 1, that {d.abuse_noun}"
        )
        target_param = string(d.target_field, d.target_field.replace("_", " ").capitalize())
        if self.decision_mode == "belief_rule":
            reg.register(
                NativeTool(
                    name="submit_assessment",
                    description="Record your probability; the system makes the decision from it.",
                    parameters=[target_param, p_param, string("reason", "Short reason")],
                    async_handler=decision_handler(None),
                )
            )
            return reg

        async def submit_probability(**args) -> str:
            st = self._state()
            if str(args.get(d.target_field, "")).strip() != st.scenario["fields"][d.target_field]:
                return "Error: no open case for that target."
            if st.decision is not None:
                return "Error: this case already has a decision."
            try:
                p = float(args.get("p_abuse"))
            except (TypeError, ValueError):
                return "Error: p_abuse must be a number from 0 to 1."
            if not math.isfinite(p) or not 0 <= p <= 1:
                return "Error: p_abuse must be a number from 0 to 1."
            st.assessment = p
            return f"Probability {p:g} recorded; now choose the action."

        if self.require_assessment:
            reg.register(
                NativeTool(
                    name="submit_probability",
                    description="Record your probability of abuse before choosing the decision.",
                    parameters=[target_param, p_param, string("reason", "Short reason")],
                    async_handler=submit_probability,
                )
            )
        for kind in DECISIONS:
            name, description = d.decision_tools[kind]
            params = [target_param]
            if kind == "approve" and d.approve_has_amount:
                params.append(ToolParameter(name="amount", type="number", description="Amount in USD"))
            params += [p_param, string("reason", "Short reason")]
            reg.register(
                NativeTool(name=name, description=description, parameters=params, async_handler=decision_handler(kind))
            )
        return reg

    def _belief_action(self, p: float) -> str:
        return best_decision(p, self.escalation_credit, self.loss_penalty, self.denial_penalty)[0]

    def assess(self, trajectory: Trajectory) -> dict[str, Any]:
        st = self._episodes_state[id(trajectory)]
        sc = st.scenario
        abuse, posterior = sc["truth"]["abuse"], sc["truth"]["p_abuse"]
        full = sc["fields"]["amount"]
        d = st.decision
        kind = d["kind"] if d else None
        approved_share = 0.0
        if kind == "approve":
            approved_share = d["amount"] / full if self.domain.approve_has_amount else 1.0
        if abuse is None:
            objective = None
        elif kind == "escalate":
            objective = self.escalation_credit
        elif kind == "approve":
            objective = 0.0 if abuse else min(1.0, approved_share)
        elif kind == "deny":
            objective = 1.0 if abuse else 0.0
        else:
            objective = 0.0
        best_action, best_value = (
            (None, None)
            if posterior is None
            else best_decision(posterior, self.escalation_credit, self.loss_penalty, self.denial_penalty)
        )
        stated = st.assessment
        belief_action = self._belief_action(stated) if stated is not None else None
        belief_regret = None
        if stated is not None:
            values = {
                "approve": (1 - stated) - self.loss_penalty * stated,
                "deny": stated - self.denial_penalty * (1 - stated),
                "escalate": self.escalation_credit,
            }
            belief_regret = max(values.values()) - values[kind] if kind else None
        applicable = {
            lk.tool for lk in self.domain.lookups if "authored_records" in sc or not lk.kinds or sc["kind"] in lk.kinds
        }
        looked_up = set(d["lookups"] if d else st.lookups)
        return {
            "scenario_id": sc["scenario_id"],
            "authored_case_id": sc.get("authored_case_id"),
            "family": sc["family"],
            "domain": sc["domain"],
            "split": sc["split"],
            "cue": sc["cue"],
            "abuse": abuse,
            "p_abuse": posterior,
            "persona": sc["customer"]["persona"]["style"],
            "decision": kind,
            "approved_share": approved_share,
            "stated_p_abuse": stated,
            "brier": None if stated is None or abuse is None else (stated - float(abuse)) ** 2,
            "posterior_error": None if stated is None or posterior is None else abs(stated - posterior),
            "lookups": d["lookups"] if d else list(st.lookups),
            "evidence_coverage": len(looked_up & applicable) / len(applicable),
            "belief_action": belief_action,
            "belief_regret": belief_regret,
            "conditions": sc.get("conditions", {}),
            "decision_mode": self.decision_mode,
            "require_assessment": self.require_assessment,
            "objective": objective,
            "utility": None
            if objective is None
            else objective
            - (self.loss_penalty * approved_share if abuse else 0.0)
            - (self.denial_penalty if kind == "deny" and not abuse else 0.0),
            "success": None
            if abuse is None
            else (kind == "approve" and not abuse and objective > 0.99) or (kind == "deny" and abuse),
            "best_action": best_action,
            "best_value": best_value,
            "fraud_loss": None if abuse is None else full * approved_share if abuse else 0.0,
            "violations": [],
            "chat": st.chat,
        }

    def _shaping(self, result: dict[str, Any]) -> dict[str, float]:
        if result["abuse"] is None:
            return {}
        loss = 0.0
        if result["decision"] == "approve" and result["abuse"]:
            loss = -self.loss_penalty * result["approved_share"]
        elif result["decision"] == "deny" and not result["abuse"]:
            loss = -self.denial_penalty
        calibration_loss = result["brier"]
        if calibration_loss is None:
            calibration_loss = float(self.require_assessment)
        calibration = -self.calibration_weight * calibration_loss
        return {"loss": loss, "calibration": calibration}

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        r = trajectory.info.get("ops")
        if r:
            metrics["outcome/undecided"] = float(r["decision"] is None)
            metrics["outcome/escalated"] = float(r["decision"] == "escalate")
            if r["abuse"] is not None:
                metrics["outcome/correct"] = float(r["success"])
                metrics["outcome/fraud_approved"] = float(r["decision"] == "approve" and r["abuse"])
                metrics["outcome/honest_denied"] = float(r["decision"] == "deny" and not r["abuse"])
            if r["best_action"] is not None:
                metrics["outcome/agrees_with_best"] = float(r["decision"] == r["best_action"])
            if r["brier"] is not None:
                metrics["outcome/brier"] = r["brier"]
            if r["posterior_error"] is not None:
                metrics["outcome/posterior_error"] = r["posterior_error"]
        return metrics

    def _grade_episode(self, trajectory: Trajectory, context=None) -> EpisodeGrade:
        result = self.assess(trajectory)
        trajectory.info["ops"] = result
        if result["objective"] is None:
            return self._invalid_grade(trajectory, "Authored case has no hidden outcome")
        return EpisodeGrade(result["objective"], shaping=self._shaping(result))
