"""Tests for the n8n JSON CLI bridge and importable n8n workflow export."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.run_n8n_pipeline import run_pipeline


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / "workflows" / "agentops_ci_gate.n8n.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_n8n_pipeline.py"


class TestN8nWorkflowAndPipeline(unittest.TestCase):
    def test_n8n_workflow_json_structure_and_connections(self) -> None:
        self.assertTrue(WORKFLOW_PATH.exists(), "Expected workflows/agentops_ci_gate.n8n.json")
        data = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

        for key in ("name", "nodes", "connections", "settings"):
            self.assertIn(key, data)

        node_names = {node["name"] for node in data["nodes"]}
        self.assertGreaterEqual(len(node_names), 6)
        self.assertIn("Run AgentOps Pipeline", node_names)
        self.assertIn("Release Gate Passed?", node_names)
        self.assertIn("Block Release & Route to Human Sign-Off", node_names)

        # Verify every connection points to an existing node
        for src_name, outputs in data["connections"].items():
            self.assertIn(src_name, node_names)
            for branch in outputs.get("main", []):
                for edge in branch:
                    self.assertIn(edge["node"], node_names)

        # Verify executeCommand node invokes scripts/run_n8n_pipeline.py
        exec_nodes = [n for n in data["nodes"] if n["type"] == "n8n-nodes-base.executeCommand"]
        self.assertEqual(len(exec_nodes), 1)
        self.assertIn("scripts/run_n8n_pipeline.py", exec_nodes[0]["parameters"]["command"])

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

    def test_pipeline_handles_non_allowlisted_fastfail_cleanly(self) -> None:
        result = run_pipeline(candidate_name="v0.9.0-fastfail", suite_name="hardened")
        self.assertFalse(result["release_gate_passed"])
        self.assertEqual(result["verdict"], "REJECTED")
        self.assertIsNotNone(result["diagnosis"])
        self.assertEqual(result["autofix_trial"]["status"], "NOT_ALLOWLISTED")
        self.assertFalse(result["autofix_trial"]["live_config_mutated"])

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
