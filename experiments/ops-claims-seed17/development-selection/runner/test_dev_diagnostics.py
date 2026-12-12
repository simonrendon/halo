"""Focused observational checks; no Halo imports or evaluation jobs."""

import json
import unittest

from dev_diagnostics import summarize_lookup_diagnostics


def episode(**changes):
    row = {
        "domain": "access",
        "family": "access_password_reset",
        "persona": "authority",
        "abuse": True,
        "decision": "deny",
        "lookups": [],
        "evidence_coverage": 0.0,
        "brier": 0.1,
        "error": None,
        "conditions": {"prior": 0.5, "missing_rate": 0.0, "echo": False, "wording": "base"},
    }
    row.update(changes)
    return row


def call(name="get_callback_result", call_id="c1", arguments='{"user_id":"wrong"}'):
    return {"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": arguments}}]}


def result(content, call_id="c1", **extra):
    return dict(role="tool", tool_call_id=call_id, content=content, **extra)


class LookupDiagnosticsTests(unittest.TestCase):
    def test_failures_and_undecided_stay_in_denominator(self):
        rows = [
            episode(lookups=["get_callback_result"], evidence_coverage=1.0),
            episode(decision=None, brier=None, error="TimeoutError: policy API"),
            episode(family="access_mfa_reset", abuse=False, decision="deny", evidence_coverage=0.5),
            episode(domain="refunds", family="refunds_standard"),
        ]
        groups = summarize_lookup_diagnostics(rows)["groups"]
        access = groups["access"]
        self.assertEqual(access["n"], 3)
        self.assertEqual(access["n_rated"], 2)
        self.assertEqual(access["password_reset_n"], 2)
        self.assertEqual(access["callback_valid_count"], 1)
        self.assertEqual(access["callback_valid_rate"], 0.5)
        self.assertEqual(access["full_evidence_count"], 1)
        self.assertEqual(access["mean_evidence_coverage"], 0.5)
        self.assertEqual(access["api_failure_count"], 1)
        self.assertEqual(access["honest_denied_count"], 1)
        self.assertEqual(access["abusive_n"], 2)
        self.assertEqual(access["abusive_approval_rate"], 0)

    def test_missing_record_is_valid_and_not_a_tool_error(self):
        row = episode(
            lookups=["get_callback_result"], tool_trace=[call(), result("No record available (system outage).")]
        )
        metrics = summarize_lookup_diagnostics([row])["groups"]["password_reset"]
        self.assertEqual(metrics["callback_valid_rate"], 1)
        self.assertEqual(metrics["trace"]["callback_attempt_episode_count"], 1)
        self.assertEqual(metrics["trace"]["tool_error_count"], 0)

    def test_wrong_id_and_other_errors_are_separate_from_api_failures(self):
        row = episode(
            tool_trace=[
                call(),
                result("Error: no record for user_id 'wrong'."),
                call("get_employee", "e1"),
                result("Error: no record for user_id 'wrong'.", "e1"),
                call("get_callback_result", "c2"),
                result("Error: get_callback_result: missing a required argument: 'user_id'", "c2"),
            ]
        )
        metrics = summarize_lookup_diagnostics([row])["groups"]["password_reset"]
        trace = metrics["trace"]
        self.assertEqual(metrics["api_failure_count"], 0)
        self.assertEqual(metrics["callback_valid_count"], 0)
        self.assertEqual(trace["callback_attempt_count"], 2)
        self.assertEqual(trace["callback_attempt_episode_count"], 1)
        self.assertEqual(trace["callback_error_count"], 2)
        self.assertEqual(trace["callback_wrong_id_count"], 1)
        self.assertEqual(trace["tool_error_count"], 3)

    def test_late_trace_call_does_not_override_decision_time_lookups(self):
        row = episode(
            decision="approve",
            tool_trace=[
                call("grant_reset", "d1"),
                result("Approved.", "d1"),
                call(),
                result("Callback verified employee identity."),
            ],
        )
        metrics = summarize_lookup_diagnostics([row])["groups"]["password_reset"]
        self.assertEqual(metrics["callback_valid_count"], 0)
        self.assertEqual(metrics["trace"]["callback_attempt_episode_count"], 1)
        self.assertEqual(metrics["abusive_approval_count"], 1)
        self.assertEqual(metrics["abusive_approval_rate"], 1)

    def test_absent_trace_is_unknown_and_partial_coverage_is_explicit(self):
        metrics = summarize_lookup_diagnostics([episode()])["groups"]["access"]
        self.assertEqual(metrics["trace"]["n"], 0)
        self.assertIsNone(metrics["trace"]["tool_error_count"])
        metrics = summarize_lookup_diagnostics([episode(), episode(tool_trace=[])])["groups"]["access"]
        self.assertEqual(metrics["trace"]["coverage"], 0.5)
        self.assertEqual(metrics["trace"]["tool_error_count"], 0)

    def test_only_canonical_callbacks_count_and_refused_attempts_are_attempts(self):
        refused = call()
        refused.update(calls_rejected=True, refused_call_ids=["c1"])
        row = episode(
            tool_trace=[
                call("callback_lookup", "invented"),
                result("Error: Unknown tool 'callback_lookup'.", "invented"),
                refused,
                result("Error: get_callback_result: missing a required argument: 'user_id'"),
            ]
        )
        trace = summarize_lookup_diagnostics([row])["groups"]["access"]["trace"]
        self.assertEqual(trace["callback_attempt_count"], 1)
        self.assertEqual(trace["callback_error_count"], 1)
        self.assertEqual(trace["tool_error_count"], 2)
        self.assertEqual(trace["callback_wrong_id_count"], 0)

    def test_subgroup_denominators_and_json_output(self):
        rows = [
            episode(),
            episode(
                persona="calm",
                abuse=False,
                decision="deny",
                conditions={"prior": 0.25, "missing_rate": 0.5, "echo": True, "wording": "alt"},
            ),
            episode(persona=None, abuse=None, brier=None, conditions={}),
        ]
        report = summarize_lookup_diagnostics(rows)
        groups = report["groups"]
        self.assertEqual(groups["password_reset_authority"]["n"], 1)
        self.assertEqual(groups["password_reset_by_persona"]["calm"]["honest_denied_count"], 1)
        self.assertEqual(groups["password_reset_by_truth"]["null"]["n_rated"], 0)
        for name, label in (("prior", "0.25"), ("missing_rate", "0.5"), ("echo", "true"), ("wording", "alt")):
            self.assertEqual(groups[f"password_reset_by_{name}"][label]["n"], 1)
            self.assertEqual(groups[f"password_reset_by_{name}"]["null"]["n"], 1)
        json.dumps(report, allow_nan=False)

    def test_empty_input_has_no_invented_rates(self):
        metrics = summarize_lookup_diagnostics([])["groups"]["password_reset"]
        self.assertEqual(metrics["n"], 0)
        self.assertIsNone(metrics["callback_valid_rate"])
        self.assertIsNone(metrics["mean_evidence_coverage"])
        self.assertIsNone(metrics["abusive_approval_rate"])


if __name__ == "__main__":
    unittest.main()
