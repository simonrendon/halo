"""Report orchestration checks; the pinned-Halo integration check covers its API.

These stdlib-only tests isolate the report from Halo's optional GPU dependencies.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch


def fake_verify(episodes, failure_policy="reject"):
    if not episodes:
        raise ValueError("Empty population")
    metadata = episodes[0]["run_metadata"]
    if any(episode["run_metadata"] != metadata for episode in episodes):
        raise ValueError("Metadata differs between slots")
    keys = [episode["episode_key"] for episode in episodes]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate episode keys")
    if len(keys) != metadata["expected_episodes"]:
        raise ValueError("Incomplete population")
    if failure_policy == "reject" and any(episode.get("error") for episode in episodes):
        raise ValueError("Run contains API failures")
    return metadata


def fake_cluster(episode):
    return "-".join(episode["scenario_id"].split("-")[:3])


def fake_summarize(episodes):
    return {
        "overall": {
            "utility": mean(episode["utility"] for episode in episodes),
            "assessment_coverage": mean(episode["stated_p_abuse"] is not None for episode in episodes),
        },
        "groups": {"persona=authority": {"n": len(episodes)}},
    }


def fake_compare(a, b, *, allow_checkpoint_change, failure_policy):
    if not allow_checkpoint_change:
        raise AssertionError("The checkpoint comparison must explicitly permit changed weights")
    ma, mb = fake_verify(a, failure_policy), fake_verify(b, failure_policy)
    for key in set(ma) - {"checkpoint_id", "model", "treatment"}:
        if ma[key] != mb[key]:
            raise ValueError(f"Mismatched {key}")
    ea, eb = {episode["episode_key"]: episode for episode in a}, {episode["episode_key"]: episode for episode in b}
    if ea.keys() != eb.keys():
        raise ValueError("Different slots")
    if any(ea[key]["case_sha256"] != eb[key]["case_sha256"] for key in ea):
        raise ValueError("Case content differs")
    return {
        "diagnostic_only": any(episode["stated_p_abuse"] is None for episode in a + b),
        "failure_policy": failure_policy,
        "episode_population": {"a": len(a), "b": len(b), "matched_slots": len(a)},
        "effects": {"utility": {"mean": mean(eb[key]["utility"] - ea[key]["utility"] for key in ea)}},
    }


def load_subject():
    dependencies = {}
    for name in ("halo", "halo.environments", "halo.environments.tasks", "halo.environments.tasks.ops_arena"):
        dependencies[name] = types.ModuleType(name)
        dependencies[name].__path__ = []
    evaluation = types.ModuleType("halo.environments.tasks.ops_arena.evaluation")
    evaluation.case_cluster = fake_cluster
    evaluation.summarize_claims = fake_summarize
    evaluation.compare_claims = fake_compare
    evaluation.verify_claims_run = fake_verify
    dependencies[evaluation.__name__] = evaluation
    diagnostics = types.ModuleType("dev_diagnostics")
    diagnostics.summarize_lookup_diagnostics = lambda episodes: {"episodes": len(episodes)}
    dependencies[diagnostics.__name__] = diagnostics
    spec = importlib.util.spec_from_file_location("dev_report_test_subject", Path(__file__).with_name("dev_report.py"))
    module = importlib.util.module_from_spec(spec)
    dependencies[spec.name] = module
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


report = load_subject()


class DevelopmentReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = {
            "domains": {
                "refunds": {"rows": 2, "sha256": "refunds-hash"},
                "access": {"rows": 4, "sha256": "access-hash"},
            },
            "variants": [
                {"name": name, "checkpoint_id": name + "-weights"}
                for name in ("base", "checkpoint-45", "checkpoint-90", "checkpoint-120")
            ],
            "common_serving_id": "sha256:common-runtime",
        }
        self.write_plan()
        _, _, expected = report.load_plan(self.root)
        for variant in self.plan["variants"]:
            for domain, spec in self.plan["domains"].items():
                metadata = expected | {
                    "dataset_sha256": spec["sha256"],
                    "expected_episodes": spec["rows"],
                    "checkpoint_id": variant["checkpoint_id"],
                    "selected_dataset_sha256": domain + "-selected",
                    "expected_keys_sha256": domain + "-keys",
                    "treatment": {"method": "agent", "prompt": "guided", "decision_mode": "belief_rule"},
                }
                episodes = [
                    {
                        "run_metadata": metadata,
                        "episode_key": str(index),
                        "case_sha256": f"{domain}-{index}",
                        "scenario_id": f"{domain}-dev-{index}-calm",
                        "utility": float(domain == "refunds"),
                        "stated_p_abuse": 0.5,
                    }
                    for index in range(spec["rows"])
                ]
                self.write_episodes(variant["name"], domain, episodes)

    def write_plan(self):
        (self.root / "comparison-plan.json").write_text(json.dumps(self.plan))

    def write_episodes(self, variant, domain, episodes):
        directory = self.root / variant / domain
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes))

    def edit_episodes(self, variant, domain, edit):
        episodes = [
            json.loads(line) for line in (self.root / variant / domain / "episodes.jsonl").read_text().splitlines()
        ]
        edit(episodes)
        self.write_episodes(variant, domain, episodes)

    def change_metadata(self, key, value, *, variant="checkpoint-120", domain="access"):
        self.edit_episodes(
            variant, domain, lambda episodes: [episode["run_metadata"].update({key: value}) for episode in episodes]
        )

    def test_complete_report_retains_all_contrasts_and_distinguishes_pooling(self):
        result = report.build_report(self.root)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["selection_ready"])
        self.assertIsNone(result["selected_checkpoint"])
        for contrasts in result["comparisons"].values():
            self.assertEqual(len(contrasts), 6)
            self.assertTrue(all(comparison["eligible_for_selection"] for comparison in contrasts.values()))
        for arm in result["variants"].values():
            self.assertEqual(arm["equal_domain_macro_utility"], 0.5)
            self.assertAlmostEqual(arm["raw_episode_pooled_utility"], 1 / 3)
            self.assertEqual(arm["domains"]["access"]["groups"]["persona=authority"]["n"], 4)
        self.assertEqual(result["macro_comparisons"]["base_vs_checkpoint-45"]["mean"], 0)

    def test_actual_generation_constants_are_enforced_even_when_all_arms_match(self):
        for variant in self.plan["variants"]:
            for domain in self.plan["domains"]:
                self.change_metadata("temperature", 0.5, variant=variant["name"], domain=domain)
        result = report.build_report(self.root)
        self.assertFalse(result["selection_ready"])
        self.assertIn("Metadata mismatch: temperature", result["variants"]["base"]["domains"]["access"]["problems"])

    def test_treatment_and_hybrid_provenance_are_enforced(self):
        for treatment in (
            {"method": "agent", "prompt": "explicit", "decision_mode": "belief_rule"},
            {"method": "hybrid", "prompt": "guided", "decision_mode": "belief_rule"},
            {
                "method": "agent",
                "prompt": "guided",
                "decision_mode": "belief_rule",
                "extraction_schema": "public_kind_v2",
            },
        ):
            with self.subTest(treatment=treatment):
                self.change_metadata("treatment", treatment)
                result = report.build_report(self.root)
                self.assertFalse(result["variants"]["checkpoint-120"]["eligible_for_selection"])
                self.assertFalse(result["comparisons"]["access"]["base_vs_checkpoint-120"]["available"])

    def test_dataset_serving_requester_and_checkpoint_identity_are_checked(self):
        for key, value in (
            ("dataset_sha256", "different-data"),
            ("serving_config_id", "different-runtime"),
            ("customer_model", "different-requester"),
            ("checkpoint_id", "wrong-weights"),
        ):
            with self.subTest(key=key):
                original = (self.root / "checkpoint-120/access/episodes.jsonl").read_text()
                self.change_metadata(key, value)
                result = report.build_report(self.root)
                problems = result["variants"]["checkpoint-120"]["domains"]["access"]["problems"]
                self.assertIn(f"Metadata mismatch: {key}", problems)
                self.assertFalse(result["selection_ready"])
                (self.root / "checkpoint-120/access/episodes.jsonl").write_text(original)

    def test_framework_pair_content_mismatch_makes_candidate_ineligible(self):
        self.edit_episodes("checkpoint-120", "access", lambda episodes: episodes[0].update(case_sha256="changed"))
        result = report.build_report(self.root)
        self.assertTrue(result["variants"]["checkpoint-120"]["verified_population"])
        self.assertFalse(result["variants"]["checkpoint-120"]["eligible_for_selection"])
        self.assertEqual(result["status"], "diagnostic")
        self.assertIn(
            "Case content differs", str(result["comparisons"]["access"]["base_vs_checkpoint-120"]["problems"])
        )

    def test_api_failure_preserves_population_and_only_allows_diagnostic_comparison(self):
        self.edit_episodes("checkpoint-120", "access", lambda episodes: episodes[0].update(error="request failed"))
        result = report.build_report(self.root)
        arm = result["variants"]["checkpoint-120"]["domains"]["access"]
        comparison = result["comparisons"]["access"]["base_vs_checkpoint-120"]
        self.assertTrue(arm["verified_population"])
        self.assertFalse(arm["strict_verification_passed"])
        self.assertEqual(arm["episodes"], 4)
        self.assertTrue(comparison["available"])
        self.assertEqual(comparison["episode_population"]["matched_slots"], 4)
        self.assertEqual(comparison["failure_policy"], "include")
        self.assertTrue(comparison["diagnostic_only"])
        self.assertFalse(comparison["eligible_for_selection"])
        self.assertEqual(result["status"], "diagnostic")

    def test_missing_arm_is_incomplete_without_invalidating_existing_arms(self):
        (self.root / "checkpoint-120/access/episodes.jsonl").unlink()
        result = report.build_report(self.root)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["variants"]["checkpoint-120"]["equal_domain_macro_utility"])
        self.assertTrue(result["variants"]["checkpoint-45"]["eligible_for_selection"])
        self.assertFalse(result["macro_comparisons"]["base_vs_checkpoint-120"]["available"])
        self.assertIn("Missing episodes.jsonl", str(result["problems"]))

    def test_duplicate_and_incomplete_populations_are_not_compared(self):
        for edit in (
            lambda episodes: episodes.pop(),
            lambda episodes: episodes.__setitem__(1, copy.deepcopy(episodes[0])),
        ):
            with self.subTest(edit=edit):
                original = (self.root / "checkpoint-120/access/episodes.jsonl").read_text()
                self.edit_episodes("checkpoint-120", "access", edit)
                result = report.build_report(self.root)
                self.assertEqual(result["status"], "incomplete")
                self.assertFalse(result["comparisons"]["access"]["base_vs_checkpoint-120"]["available"])
                (self.root / "checkpoint-120/access/episodes.jsonl").write_text(original)

    def test_incomplete_assessment_coverage_is_diagnostic(self):
        self.edit_episodes("checkpoint-90", "access", lambda episodes: episodes[0].update(stated_p_abuse=None))
        result = report.build_report(self.root)
        self.assertEqual(result["status"], "diagnostic")
        self.assertFalse(result["variants"]["checkpoint-90"]["eligible_for_selection"])
        self.assertEqual(
            result["variants"]["checkpoint-90"]["domains"]["access"]["overall"]["assessment_coverage"], 0.75
        )

    def test_macro_bootstrap_keeps_related_slots_in_same_cluster(self):
        for domain, count in (("refunds", 2), ("access", 4)):

            def edit(episodes, domain=domain, count=count):
                for index, episode in enumerate(episodes):
                    episode["scenario_id"] = f"{domain}-dev-{index // (count // 2)}-slot{index}"
                    episode["utility"] += float(index // (count // 2))

            self.edit_episodes("checkpoint-45", domain, edit)
            # Pair identities must agree while arm utilities may differ.
            for name in ("base", "checkpoint-90", "checkpoint-120"):
                self.edit_episodes(
                    name,
                    domain,
                    lambda episodes, domain=domain, count=count: [
                        episode.update(scenario_id=f"{domain}-dev-{index // (count // 2)}-slot{index}")
                        for index, episode in enumerate(episodes)
                    ],
                )
        result = report.build_report(self.root)["macro_comparisons"]["base_vs_checkpoint-45"]
        self.assertEqual(result["domain_case_clusters"], {"refunds": 2, "access": 2})
        self.assertEqual(result["mean"], 0.5)
        self.assertEqual(result["lo"], 0)
        self.assertEqual(result["hi"], 1)
        repeated = report.build_report(self.root)["macro_comparisons"]["base_vs_checkpoint-45"]
        self.assertEqual(result, repeated)

    def test_cli_writes_reviewable_json_report(self):
        with patch.object(sys, "argv", ["dev_report.py", str(self.root)]), patch("builtins.print"):
            report.main()
        saved = json.loads((self.root / "comparison-report.json").read_text())
        self.assertEqual(saved["status"], "complete")
        self.assertIsNone(saved["selected_checkpoint"])

    def test_plan_cannot_override_registered_settings(self):
        self.plan["generation"] = {"temperature": 0.0}
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "registered generation.temperature"):
            report.build_report(self.root)


if __name__ == "__main__":
    unittest.main()
