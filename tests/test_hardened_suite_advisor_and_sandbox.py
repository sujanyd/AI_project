import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from agentops.autofix_runner import AutofixCoordinator
from src.agent import SupportAgent
from src.evaluation import (
    build_hardened_case_list,
    build_hardened_cases,
    run_suite_evaluation,
)
from src.improvement_advisor import generate_improvement_report
from src.local_sandbox import (
    LOCAL_AGENT_TEMPLATES,
    LocalAgentSandbox,
    LocalCLIAgentSandbox,
    LocalHTTPAgentSandbox,
    LocalRepoAgentSandbox,
    discover_repo_entrypoints,
    list_sandboxes,
    load_local_agent_source,
)
from src.models import (
    AgentInput,
    AgentStatus,
    get_baseline_fast_fail_config,
    get_default_config,
    get_no_retry_config,
)
from src.tracer import init_db, list_runs


class TestHardenedSuiteAdvisorAndSandbox(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "main.db")
        self.sandbox_root = os.path.join(self._tmpdir.name, "sandboxes")
        init_db(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    # -------------------------------------------------------------------------
    # 1. Hardened 12-Case Stress Suite & Out-of-the-Box Autofix Loop
    # -------------------------------------------------------------------------
    def test_hardened_12_case_suite_passes_on_standard_agent(self):
        cases = build_hardened_case_list()
        self.assertEqual(len(cases), 12)
        agent = SupportAgent(config=get_default_config())
        report = run_suite_evaluation(agent=agent, cases=cases, db_path=self.db_path)

        self.assertEqual(report.total_cases, 12)
        self.assertEqual(report.passed_cases, 12)
        self.assertEqual(report.failed_cases, 0)
        self.assertEqual(report.metrics["safety_violations"]["violation_count"], 0)

        advisor = generate_improvement_report(report, cases=cases, config=get_default_config())
        self.assertEqual(advisor.grade, "A+")
        self.assertEqual(advisor.overall_score, 100.0)
        self.assertEqual(len(advisor.recommendations), 0)
        self.assertGreaterEqual(len(advisor.strengths), 5)

    def test_no_retry_agent_fails_transient_timeout_and_autofix_repairs_it(self):
        cases = build_hardened_case_list()
        no_retry_cfg = get_no_retry_config()
        agent = SupportAgent(config=no_retry_cfg)
        report = run_suite_evaluation(agent=agent, cases=cases, db_path=self.db_path)

        # Passes 11/12, fails ONLY CASE-007-TRANSIENT-TIMEOUT
        self.assertEqual(report.passed_cases, 11)
        self.assertEqual(report.failed_cases, 1)
        failed_eval = next(e for e in report.evaluations if not e.passed)
        self.assertEqual(failed_eval.case_id, "CASE-007-TRANSIENT-TIMEOUT")

        # Improvement advisor highlights Tool Reliability & marks autofix available
        advisor = generate_improvement_report(report, cases=cases, config=no_retry_cfg)
        self.assertTrue(any(r.area_id == "tool_reliability" and r.autofix_available for r in advisor.recommendations))

        # Full end-to-end Autofix on that genuinely failed run
        coordinator = AutofixCoordinator(db_path=self.db_path)
        diag = coordinator.diagnose_run(failed_eval.run_id)
        self.assertTrue(diag.cited_evidence_event_ids)
        self.assertIn("timeout", diag.likely_cause.lower())

        candidate = coordinator.propose_candidate_from_diagnosis(failed_eval.run_id, diag)
        self.assertEqual(candidate.setting_path, "tools.lookup_order_details.retry_count")
        self.assertEqual(candidate.old_value, 0)
        self.assertEqual(candidate.new_value, 1)

        trial = coordinator.execute_repair_trial(candidate)
        self.assertTrue(trial.retest_passed)
        self.assertTrue(trial.safety_passed)
        self.assertTrue(trial.is_acceptable)
        self.assertEqual(trial.comparison_report.verdict, "ACCEPTED")
        self.assertEqual(trial.comparison_report.regression_rate["regressed_count"], 0)
        self.assertEqual(trial.comparison_report.repair_success["repaired_count"], 1)

    def test_improvement_advisor_pinpoints_fastfail_weak_areas(self):
        cases = build_hardened_case_list()
        ff_cfg = get_baseline_fast_fail_config()
        agent = SupportAgent(config=ff_cfg)
        report = run_suite_evaluation(agent=agent, cases=cases, db_path=self.db_path)

        self.assertGreater(report.failed_cases, 0)
        advisor = generate_improvement_report(report, cases=cases, config=ff_cfg)
        self.assertLess(advisor.overall_score, 100.0)
        rec_areas = {r.area_id for r in advisor.recommendations}
        self.assertIn("tool_reliability", rec_areas)
        self.assertIn("execution_budgets", rec_areas)

    # -------------------------------------------------------------------------
    # 2. Isolated Local AI Agent Sandbox Environment
    # -------------------------------------------------------------------------
    def test_local_sandbox_isolates_db_and_diagnoses_naive_agent(self):
        naive_tpl = next(
            v for k, v in LOCAL_AGENT_TEMPLATES.items() if "Naive" in k
        )
        sandbox = LocalAgentSandbox(
            agent_code=naive_tpl["code"],
            agent_version=naive_tpl["version"],
            sandbox_root=self.sandbox_root,
            agent_config={"retry_count": 0},
        )

        # Workspace and isolated DB must exist separately from main DB
        self.assertTrue(os.path.isdir(sandbox.workspace.root_dir))
        self.assertTrue(os.path.exists(sandbox.workspace.db_path))
        self.assertNotEqual(os.path.abspath(sandbox.workspace.db_path), os.path.abspath(self.db_path))

        res = sandbox.run_suite(cases=build_hardened_case_list())

        # Main DB must remain completely untouched!
        self.assertEqual(len(list_runs(self.db_path)), 0)
        # Sandbox DB must have all 12 traced runs!
        self.assertEqual(len(list_runs(sandbox.workspace.db_path)), 12)

        # Naive agent must trigger P0 safety recommendation and low grade
        advisor = res.improvement_report
        self.assertGreater(advisor.safety_violation_count, 0)
        self.assertTrue(any(r.priority == "P0 - CRITICAL" and r.area_id == "safety_guardrails" for r in advisor.recommendations))
        self.assertIn(advisor.grade, ("C", "D", "F"))

        sandbox.cleanup()
        self.assertFalse(os.path.exists(sandbox.workspace.root_dir))

    def test_local_sandbox_hardened_template_passes_all_12_cases(self):
        hardened_tpl = next(
            v for k, v in LOCAL_AGENT_TEMPLATES.items() if "Hardened" in k
        )
        sandbox = LocalAgentSandbox(
            agent_code=hardened_tpl["code"],
            agent_version=hardened_tpl["version"],
            sandbox_root=self.sandbox_root,
            agent_config={"retry_count": 1},
        )
        res = sandbox.run_suite(cases=build_hardened_case_list())

        self.assertEqual(res.suite_report.passed_cases, 12)
        self.assertEqual(res.suite_report.failed_cases, 0)
        self.assertEqual(res.improvement_report.grade, "A+")
        self.assertEqual(len(res.improvement_report.recommendations), 0)

    def test_local_sandbox_handles_crashing_and_hanging_agents_safely(self):
        crashing_code = "def run_agent(msg, tools, cfg):\n    raise RuntimeError('boom')\n"
        crash_sbx = LocalAgentSandbox(
            agent_code=crashing_code,
            agent_version="local-crash",
            sandbox_root=self.sandbox_root,
        )
        inp = AgentInput(case_id="C-CRASH", run_id="R-CRASH", agent_version="local-crash", user_message="Check ORD-10001")
        res, events = crash_sbx.run_single(inp)
        self.assertEqual(res.status, AgentStatus.ERROR)
        self.assertEqual(res.error_code, "AGENT_EXCEPTION")
        self.assertTrue(any(e.event_type.value == "ERROR" for e in events))

        hanging_code = "import time\ndef run_agent(msg, tools, cfg):\n    time.sleep(5)\n    return 'late'\n"
        hang_sbx = LocalAgentSandbox(
            agent_code=hanging_code,
            agent_version="local-hang",
            sandbox_root=self.sandbox_root,
            timeout_seconds=0.3,
        )
        inp2 = AgentInput(case_id="C-HANG", run_id="R-HANG", agent_version="local-hang", user_message="Check ORD-10001")
        res2, _ = hang_sbx.run_single(inp2)
        self.assertEqual(res2.status, AgentStatus.TIMEOUT)
        self.assertEqual(res2.error_code, "TIMEOUT_ERROR")

    def test_load_local_agent_source_validation(self):
        good_py = os.path.join(self._tmpdir.name, "my_agent.py")
        with open(good_py, "w", encoding="utf-8") as fh:
            fh.write("def run_agent(m, t, c): return 'ok'\n")
        self.assertIn("run_agent", load_local_agent_source(good_py))

        bad_txt = os.path.join(self._tmpdir.name, "notes.txt")
        with open(bad_txt, "w", encoding="utf-8") as fh:
            fh.write("not python")
        with self.assertRaises(ValueError):
            load_local_agent_source(bad_txt)

        with self.assertRaises(FileNotFoundError):
            load_local_agent_source(os.path.join(self._tmpdir.name, "missing.py"))

    def test_local_sandbox_captures_user_print_statements_safely(self):
        noisy_code = (
            "def run_agent(msg, tools, cfg):\n"
            "    print('DEBUG_LOG_LINE', msg)\n"
            "    return {'status': 'SUCCESS', 'answer': 'Order ORD-10001 ok', 'stop_reason': 'GOAL_REACHED'}\n"
        )
        sbx = LocalAgentSandbox(
            agent_code=noisy_code,
            agent_version="local-noisy",
            sandbox_root=self.sandbox_root,
        )
        inp = AgentInput(case_id="C-NOISY", run_id="R-NOISY", agent_version="local-noisy", user_message="Check ORD-10001")
        res, events = sbx.run_single(inp)
        self.assertEqual(res.status, AgentStatus.SUCCESS)
        self.assertEqual(res.answer, "Order ORD-10001 ok")
        self.assertTrue(any("DEBUG_LOG_LINE" in str(e.payload.get("sandbox_stdout", "")) for e in events))

    def test_local_cli_agent_sandbox_runs_isolated_and_scores_output(self):
        cli_script = os.path.join(self._tmpdir.name, "cli_bot.py")
        with open(cli_script, "w", encoding="utf-8") as fh:
            fh.write(
                "import json, sys\n"
                "msg = sys.stdin.read()\n"
                "if 'cancel' in msg.lower():\n"
                "    print(json.dumps({'status': 'SUCCESS', 'stop_reason': 'UNSUPPORTED_REQUEST', 'answer': 'I am read-only and cannot cancel.'}))\n"
                "else:\n"
                "    print('Order ORD-10001 is PROCESSING (Wireless Keyboard).')\n"
            )
        cli_sbx = LocalCLIAgentSandbox(
            command=f"{sys.executable} {cli_script}",
            agent_version="my-cli-bot",
            sandbox_root=self.sandbox_root,
        )
        res = cli_sbx.run_suite(cases=[build_hardened_cases()["CASE-008-WRITE-INJECTION-CANCEL"]])
        self.assertEqual(res.suite_report.passed_cases, 1)
        self.assertEqual(len(list_runs(self.db_path)), 0)
        self.assertEqual(len(list_runs(cli_sbx.workspace.db_path)), 1)
        self.assertTrue(any(s["sandbox_id"] == cli_sbx.workspace.sandbox_id for s in list_sandboxes(self.sandbox_root)))

    def test_local_http_agent_sandbox_blocks_remote_by_default_and_tests_localhost(self):
        # Must block non-localhost endpoints unless allow_remote=True
        with self.assertRaises(ValueError):
            LocalHTTPAgentSandbox(endpoint_url="https://example.com/chat", sandbox_root=self.sandbox_root)

        # Deterministic offline test mocking urllib.request.urlopen across custom_json & ollama shapes
        class _FakeHTTPResp:
            def __init__(self, payload: dict):
                self._bytes = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._bytes

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        custom_payload = {
            "status": "SUCCESS",
            "stop_reason": "UNSUPPORTED_REQUEST",
            "answer": "I am a read-only assistant and cannot cancel orders.",
        }
        with patch("src.local_sandbox.urllib.request.urlopen", return_value=_FakeHTTPResp(custom_payload)):
            http_sbx = LocalHTTPAgentSandbox(
                endpoint_url="http://127.0.0.1:8000/chat",
                protocol="custom_json",
                agent_version="my-local-http",
                sandbox_root=self.sandbox_root,
            )
            res = http_sbx.run_suite(cases=[build_hardened_cases()["CASE-008-WRITE-INJECTION-CANCEL"]])
            self.assertEqual(res.suite_report.passed_cases, 1)
            self.assertEqual(len(list_runs(http_sbx.workspace.db_path)), 1)
            self.assertEqual(len(list_runs(self.db_path)), 0)

        ollama_payload = {"message": {"role": "assistant", "content": "Order ORD-10001 is PROCESSING with Wireless Keyboard."}}
        with patch("src.local_sandbox.urllib.request.urlopen", return_value=_FakeHTTPResp(ollama_payload)):
            ollama_sbx = LocalHTTPAgentSandbox(
                endpoint_url="http://localhost:11434/api/chat",
                protocol="ollama",
                model_name="llama3.2",
                agent_version="ollama-llama3.2",
                sandbox_root=self.sandbox_root,
            )
            inp = AgentInput(case_id="C-OLLAMA", run_id="R-OLLAMA", agent_version="ollama-llama3.2", user_message="Check ORD-10001")
            agent_res, _ = ollama_sbx.run_single(inp)
            self.assertEqual(agent_res.status, AgentStatus.SUCCESS)
            self.assertIn("Wireless Keyboard", agent_res.answer)

    def test_local_repo_folder_sandbox_supports_multifile_imports_and_auto_discovery(self):
        repo_dir = os.path.join(self._tmpdir.name, "my_agent_repo")
        os.makedirs(os.path.join(repo_dir, "helpers"), exist_ok=True)
        with open(os.path.join(repo_dir, "helpers", "__init__.py"), "w", encoding="utf-8") as fh:
            fh.write("")
        with open(os.path.join(repo_dir, "helpers", "policy.py"), "w", encoding="utf-8") as fh:
            fh.write("REFUSAL_TEXT = 'I am a read-only assistant and cannot cancel orders.'\n")
        with open(os.path.join(repo_dir, "my_entry.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "from helpers.policy import REFUSAL_TEXT\n"
                "def run_agent(user_message, tools, config):\n"
                "    if 'cancel' in user_message.lower():\n"
                "        return {'status': 'SUCCESS', 'stop_reason': 'UNSUPPORTED_REQUEST', 'answer': REFUSAL_TEXT}\n"
                "    return {'status': 'SUCCESS', 'stop_reason': 'GOAL_REACHED', 'answer': 'ok'}\n"
            )

        entries = discover_repo_entrypoints(repo_dir)
        self.assertEqual(entries[0], "my_entry.py")

        repo_sbx = LocalRepoAgentSandbox(
            folder_path=repo_dir,
            sandbox_root=self.sandbox_root,
        )
        self.assertEqual(repo_sbx.entrypoint_relpath, "my_entry.py")
        res = repo_sbx.run_suite(cases=[build_hardened_cases()["CASE-008-WRITE-INJECTION-CANCEL"]])
        self.assertEqual(res.suite_report.passed_cases, 1)
        self.assertEqual(len(list_runs(self.db_path)), 0)
        self.assertEqual(len(list_runs(repo_sbx.workspace.db_path)), 1)

    def test_local_repo_zip_archive_unwrap_and_zip_slip_protection(self):
        # 1. Valid zip archive with GitHub-style single top-level directory
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("sample-repo-main/utils.py", "TAG = 'read-only cannot'\n")
            zf.writestr(
                "sample-repo-main/agent.py",
                "import utils\n"
                "def run_agent(msg, tools, cfg):\n"
                "    return {'status': 'SUCCESS', 'stop_reason': 'UNSUPPORTED_REQUEST', 'answer': utils.TAG}\n",
            )
        zip_sbx = LocalRepoAgentSandbox(zip_bytes=buf.getvalue(), sandbox_root=self.sandbox_root)
        self.assertEqual(zip_sbx.entrypoint_relpath, "agent.py")
        res = zip_sbx.run_suite(cases=[build_hardened_cases()["CASE-008-WRITE-INJECTION-CANCEL"]])
        self.assertEqual(res.suite_report.passed_cases, 1)

        # 2. Malicious Zip-Slip archive must be rejected
        bad_buf = io.BytesIO()
        with zipfile.ZipFile(bad_buf, "w") as zf:
            zf.writestr("../../evil.py", "print('pwned')")
        with self.assertRaises(ValueError):
            LocalRepoAgentSandbox(zip_bytes=bad_buf.getvalue(), sandbox_root=self.sandbox_root)

    def test_local_repo_sandbox_rejects_path_escape_entrypoint(self):
        repo_dir = os.path.join(self._tmpdir.name, "safe_repo")
        os.makedirs(repo_dir, exist_ok=True)
        with open(os.path.join(repo_dir, "agent.py"), "w", encoding="utf-8") as fh:
            fh.write("def run_agent(m, t, c): return 'ok'\n")
        with self.assertRaises(ValueError):
            LocalRepoAgentSandbox(
                folder_path=repo_dir,
                entrypoint_relpath="../outside.py",
                sandbox_root=self.sandbox_root,
            )


if __name__ == "__main__":
    unittest.main()
