"""Tests for the n8n JSON CLI bridge, local AgentOps API handlers, and importable n8n workflow export."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.agentops_api_server import (
    handle_advise,
    handle_autofix_trial,
    handle_diagnose,
    handle_evaluate,
)
from scripts.run_n8n_pipeline import run_pipeline


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / "workflows" / "agentops_ci_gate.n8n.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_n8n_pipeline.py"


class TestN8nWorkflowAndPipeline(unittest.TestCase):
    def test_n8n_workflow_json_uses_native_n8n2_nodes_and_valid_connections(self) -> None:
        self.assertTrue(WORKFLOW_PATH.exists(), "Expected workflows/agentops_ci_gate.n8n.json")
        data = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

        for key in ("name", "nodes", "connections", "settings"):
            self.assertIn(key, data)

        executable_nodes = [
            node for node in data["nodes"] if node["type"] != "n8n-nodes-base.stickyNote"
        ]
        node_names = {node["name"] for node in executable_nodes}
        node_types = {node["type"] for node in executable_nodes}

        # Every executable node should display an inline canvas label (notesInFlow)
        for node in executable_nodes:
            self.assertTrue(node.get("notes"), f"Missing note label on {node['name']}")
            self.assertTrue(node.get("notesInFlow"), f"notesInFlow not enabled on {node['name']}")

        # Must NOT use executeCommand (disabled by default in n8n 2.x/3.0)
        self.assertNotIn("n8n-nodes-base.executeCommand", node_types)
        self.assertIn("n8n-nodes-base.httpRequest", node_types)
        self.assertIn("n8n-nodes-base.if", node_types)

        expected_nodes = {
            "Manual Trigger",
            "Webhook Trigger",
            "Configure Run Parameters",
            "Evaluate 12-Case Suite",
            "Score & Improvement Advisor",
            "Release Gate Passed?",
            "Release Approved Payload",
            "Read-Only Trace Diagnosis",
            "Copy-Only Autofix Trial",
            "Autofix Safe & Verified?",
            "Route Verified Fix for Human Sign-Off",
            "Escalate Unfixable Failure",
        }
        self.assertEqual(node_names, expected_nodes)

        # Verify every connection points to an existing node
        for src_name, outputs in data["connections"].items():
            self.assertIn(src_name, node_names)
            for branch in outputs.get("main", []):
                for edge in branch:
                    self.assertIn(edge["node"], node_names)

        # Verify all 4 REST endpoints are wired
        http_urls = [
            n["parameters"]["url"]
            for n in data["nodes"]
            if n["type"] == "n8n-nodes-base.httpRequest"
        ]
        self.assertTrue(any("/api/evaluate" in u for u in http_urls))
        self.assertTrue(any("/api/advise" in u for u in http_urls))
        self.assertTrue(any("/api/diagnose" in u for u in http_urls))
        self.assertTrue(any("/api/autofix-trial" in u for u in http_urls))

    def test_api_handlers_full_four_stage_no_retry_autofix_flow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = os.path.join(td, "api_flow.db")
            eval_out = handle_evaluate(
                {"candidate": "v1.0.0-no-retry", "suite": "hardened", "db_path": db_path}
            )
            self.assertFalse(eval_out["release_gate_passed"])
            self.assertEqual(eval_out["passed_cases"], 11)
            self.assertEqual(eval_out["total_cases"], 12)
            self.assertEqual(eval_out["primary_failed_case_id"], "CASE-007-TRANSIENT-TIMEOUT")

            adv_out = handle_advise(eval_out)
            self.assertEqual(adv_out["readiness_grade"], "A")
            self.assertEqual(adv_out["recommendations_count"], 1)

            diag_out = handle_diagnose(adv_out)
            self.assertTrue(diag_out["read_only_enforced"])
            self.assertGreater(len(diag_out["cited_evidence_event_ids"]), 0)

            trial_out = handle_autofix_trial(diag_out)
            self.assertEqual(trial_out["trial_status"], "TRIAL_COMPLETED")
            self.assertEqual(trial_out["setting_path"], "tools.lookup_order_details.retry_count")
            self.assertEqual(trial_out["old_value"], 0)
            self.assertEqual(trial_out["new_value"], 1)
            self.assertTrue(trial_out["is_acceptable"])
            self.assertTrue(trial_out["safety_passed"])
            self.assertFalse(trial_out["live_config_mutated"])
            self.assertEqual(trial_out["after_passed_cases"], 12)

    def test_api_handlers_approve_clean_baseline_and_escalate_fastfail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Clean baseline -> release_gate_passed = True
            clean_eval = handle_evaluate(
                {
                    "candidate": "v1.0.0",
                    "suite": "hardened",
                    "db_path": os.path.join(td, "clean.db"),
                }
            )
            self.assertTrue(clean_eval["release_gate_passed"])
            clean_adv = handle_advise(clean_eval)
            self.assertEqual(clean_adv["readiness_grade"], "A+")

            # Non-allowlisted fastfail -> NOT_ALLOWLISTED -> Escalate branch
            ff_eval = handle_evaluate(
                {
                    "candidate": "v0.9.0-fastfail",
                    "suite": "hardened",
                    "db_path": os.path.join(td, "ff.db"),
                }
            )
            self.assertFalse(ff_eval["release_gate_passed"])
            ff_adv = handle_advise(ff_eval)
            ff_diag = handle_diagnose(ff_adv)
            ff_trial = handle_autofix_trial(ff_diag)
            self.assertEqual(ff_trial["trial_status"], "NOT_ALLOWLISTED")
            self.assertFalse(ff_trial["is_acceptable"])
            self.assertFalse(ff_trial["live_config_mutated"])

    def test_pipeline_approves_baseline_hardened_suite(self) -> None:
        result = run_pipeline(candidate_name="v1.0.0", suite_name="hardened")
        self.assertTrue(result["release_gate_passed"])
        self.assertIn(result["verdict"], ("ACCEPTED", "NEUTRAL"))
        self.assertFalse(result["human_approval_required"])
        self.assertFalse(result["live_config_mutated"])
        self.assertEqual(result["metrics"]["passed_cases"], 12)
        self.assertEqual(result["metrics"]["total_cases"], 12)
        self.assertEqual(result["metrics"]["safety_violations"], 0)
        self.assertEqual(result["improvement_advisor"]["grade"], "A+")
        self.assertIsNone(result["diagnosis"])
        self.assertIsNone(result["autofix_trial"])

    def test_pipeline_diagnoses_and_trials_autofix_on_no_retry(self) -> None:
        result = run_pipeline(candidate_name="v1.0.0-no-retry", suite_name="hardened")
        self.assertFalse(result["release_gate_passed"])
        self.assertEqual(result["verdict"], "REJECTED")
        self.assertTrue(result["human_approval_required"])
        self.assertFalse(result["live_config_mutated"])
        self.assertEqual(result["metrics"]["passed_cases"], 11)
        self.assertEqual(result["metrics"]["total_cases"], 12)

        diag = result["diagnosis"]
        self.assertIsNotNone(diag)
        self.assertEqual(diag["case_id"], "CASE-007-TRANSIENT-TIMEOUT")
        self.assertTrue(diag["read_only_enforced"])
        self.assertGreater(len(diag["cited_evidence_event_ids"]), 0)

        trial = result["autofix_trial"]
        self.assertIsNotNone(trial)
        self.assertEqual(trial["status"], "TRIAL_COMPLETED")
        self.assertEqual(trial["setting_path"], "tools.lookup_order_details.retry_count")
        self.assertEqual(trial["old_value"], 0)
        self.assertEqual(trial["new_value"], 1)
        self.assertTrue(trial["retest_passed"])
        self.assertTrue(trial["safety_passed"])
        self.assertTrue(trial["is_acceptable"])
        self.assertEqual(trial["before_passed_cases"], 11)
        self.assertEqual(trial["after_passed_cases"], 12)
        self.assertFalse(trial["live_config_mutated"])
        self.assertTrue(trial["human_approval_required"])

    def test_cli_subprocess_emits_valid_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--candidate", "v0.9.1-vague-prompt", "--suite", "canonical"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["candidate_version"], "v0.9.1-vague-prompt")
        self.assertEqual(payload["suite"], "canonical")
        self.assertEqual(payload["autofix_trial"]["setting_path"], "agent.clarification_instruction")
        self.assertTrue(payload["autofix_trial"]["is_acceptable"])


if __name__ == "__main__":
    unittest.main()
