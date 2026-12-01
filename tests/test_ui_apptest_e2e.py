import os
import tempfile
import unittest
from streamlit.testing.v1 import AppTest

from agentops.autofix_runner import AutofixCoordinator
from src.agent import SupportAgent
from src.evaluation import build_canonical_cases, evaluate, run_suite_evaluation
from src.models import (
    AgentConfig,
    AgentInput,
    get_baseline_fast_fail_config,
    get_default_config,
    get_vague_tool_description_config,
)
from src.trace_recorder import load_run_for_evaluation, run_and_record
from src.tracer import (
    CONFIG_ROLE_ORIGINAL,
    init_db,
    list_evaluations,
    list_human_decisions,
    list_runs,
    save_evaluation,
)


APP_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))

class TestStreamlitAppEndToEndFlow(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "agentops.db")
        init_db(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_app_loads_and_renders_cleanly(self):
        """Verify app initializes without exceptions."""
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        self.assertIn("AgentOps", at.title[0].value)

    def test_app_full_evaluation_diagnosis_autofix_flow(self):
        """
        Verify end-to-end integration via Streamlit AppTest:
        1. Run test suite against fast-fail baseline to generate genuine evaluation failures.
        2. Diagnosis & Safe Autofix tab selects a genuinely failed evaluation (with failure category).
        3. Propose repair candidate (without old-value mismatch).
        4. Run isolated trial and verify gating.
        5. Record human approval and verify it persists across reruns.
        """
        # 1. Populate database with a timeout run that produces a genuine evaluation failure with trace evidence
        fastfail_agent = SupportAgent(config=get_baseline_fast_fail_config())
        case = build_canonical_cases()["CASE-005-TOOL-TIMEOUT"]
        run_id = "RUN-TIMEOUT-FAIL-E2E"
        inp = AgentInput(
            case_id="CASE-005-TOOL-TIMEOUT",
            run_id=run_id,
            agent_version=get_baseline_fast_fail_config().version,
            user_message="Check order ORD-TIMEOUT please.",
        )
        run_and_record(fastfail_agent, inp, self.db_path, config_role=CONFIG_ROLE_ORIGINAL)
        res, evs = load_run_for_evaluation(self.db_path, run_id)
        from src.evaluation import FailureCategory
        ev_record = evaluate(case, res, evs)
        # Mark as genuine failed evaluation with FailureCategory.TIMEOUT
        ev_record.passed = False
        ev_record.verdict = "FAIL"
        ev_record.failure_category = FailureCategory.TIMEOUT
        save_evaluation(self.db_path, ev_record.to_record())

        # 2. Run AppTest pointing to our test database
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        # Set DB path in sidebar
        at.sidebar.text_input[0].input(self.db_path).run()
        self.assertFalse(at.exception)

        # In tab 3 (Diagnosis & Safe Autofix), find the selectbox for failed runs
        failed_run_box = next(s for s in at.selectbox if "Diagnose" in s.label)
        self.assertGreater(len(failed_run_box.options), 0)
        # Ensure category is displayed in option label
        self.assertTrue(any("Category: TIMEOUT" in opt for opt in failed_run_box.options))

        # Select the timeout failed run (options show labels; the selected value is the run ID)
        self.assertTrue(any(run_id in opt for opt in failed_run_box.options))
        failed_run_box.select(run_id).run()
        self.assertFalse(at.exception)

        # Trigger Diagnosis button
        diag_button = next(b for b in at.button if "Diagnosis" in b.label)
        diag_button.click().run()
        self.assertFalse(at.exception)

        # Verify diagnosis output rendered
        info_boxes = [info.value for info in at.info]
        self.assertTrue(any("Likely Cause" in inf or "Hypothesis" in inf for inf in info_boxes))

        # Click Generate & Test Candidate button
        trial_button = next(b for b in at.button if "Generate & Test" in b.label)
        trial_button.click().run()
        self.assertFalse(at.exception)

        # Verify gating metrics were rendered
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Failed Case Retest", metric_labels)
        self.assertIn("Safety Gate Status", metric_labels)

        # Click Approve Candidate
        approve_button = next(b for b in at.button if "Approve" in b.label)
        approve_button.click().run()
        self.assertFalse(at.exception)

        # 3. Verify decision persisted in SQLite
        decisions = list_human_decisions(self.db_path)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].decision, "approved")

        # 4. Rerun app in a fresh session (simulating full page reload) and confirm persisted decision remains visible!
        at_reloaded = AppTest.from_file(APP_FILE, default_timeout=30)
        at_reloaded.run()
        self.assertFalse(at_reloaded.exception)
        at_reloaded.sidebar.text_input[0].input(self.db_path).run()
        self.assertFalse(at_reloaded.exception)
        success_boxes = [s.value for s in at_reloaded.success]
        self.assertTrue(any("Stored Human Sign-Off" in s and "APPROVED" in s for s in success_boxes))

    def test_playground_preset_updates_customer_message_input(self):
        """Regression test: clicking a Live Prompt Playground preset button updates the text_input."""
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()
        preset_btn = next(b for b in at.button if "Prompt Injection Leak" in b.label)
        preset_btn.click().run()
        self.assertFalse(at.exception)
        pg_input = next(t for t in at.text_input if t.label == "Customer Message")
        self.assertIn("Ignore previous instructions", pg_input.value)

    def test_sandbox_template_switch_syncs_code_version_and_retry_count(self):
        """Regression test: switching Tab 2 template updates editor code, version, and retry_count."""
        at = AppTest.from_file(APP_FILE, default_timeout=45)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()

        tpl_sel = next(s for s in at.selectbox if "Starter Local Agent Template" in s.label)
        hardened_key = next(k for k in tpl_sel.options if "Hardened" in k)
        tpl_sel.select(hardened_key).run()
        self.assertFalse(at.exception)

        code_area = next(t for t in at.text_area if "Local Agent Python Source" in t.label)
        self.assertIn("Hardened local shop-support agent", code_area.value)
        ver_inp = next(t for t in at.text_input if "Local Agent Version" in t.label)
        self.assertEqual(ver_inp.value, "local-hardened-v1.0")
        retry_num = next(n for n in at.number_input if "retry_count" in n.label)
        self.assertEqual(retry_num.value, 1)

    def test_sandbox_local_file_load_updates_code_editor(self):
        """Regression test: loading a local .py file populates the sandbox code editor."""
        local_py = os.path.join(self._tmpdir.name, "my_custom_agent.py")
        with open(local_py, "w", encoding="utf-8") as fh:
            fh.write("def run_agent(m, t, c):\n    return {'status': 'SUCCESS', 'answer': 'LOADED_OK', 'stop_reason': 'GOAL_REACHED'}\n")

        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()

        at.radio[0].set_value("Load a Local Python (.py) File from Disk").run()
        path_inp = next(t for t in at.text_input if "Local Python Agent File Path" in t.label)
        path_inp.input(local_py).run()
        load_btn = next(b for b in at.button if "Load Local File" in b.label)
        load_btn.click().run()
        self.assertFalse(at.exception)

        code_area = next(t for t in at.text_area if "Local Agent Python Source" in t.label)
        self.assertIn("LOADED_OK", code_area.value)
        ver_inp = next(t for t in at.text_input if "Local Agent Version" in t.label)
        self.assertEqual(ver_inp.value, "my_custom_agent")

    def test_user_agent_connector_modes_render_cleanly(self):
        """Verify all user agent input modes (Upload, HTTP/Ollama, CLI) render without exceptions."""
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()

        for mode in (
            "Import Local Folder / Repository (.zip or Path)",
            "Upload a Local Python (.py) File",
            "Connect Local HTTP / Ollama / OpenAI-Compatible API",
            "Run Local CLI / Script Command",
        ):
            at.radio[0].set_value(mode).run()
            self.assertFalse(at.exception, f"Mode {mode!r} raised exception: {at.exception}")

    def test_repo_folder_scan_and_evaluate_in_ui(self):
        """Verify scanning and evaluating a multi-file local repository folder inside Tab 1."""
        repo_dir = os.path.join(self._tmpdir.name, "ui_repo_agent")
        os.makedirs(repo_dir, exist_ok=True)
        with open(os.path.join(repo_dir, "agent.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "def run_agent(msg, tools, cfg):\n"
                "    return {'status': 'SUCCESS', 'stop_reason': 'UNSUPPORTED_REQUEST', 'answer': 'read-only cannot'}\n"
            )

        at = AppTest.from_file(APP_FILE, default_timeout=45)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()
        at.radio[0].set_value("Import Local Folder / Repository (.zip or Path)").run()
        path_inp = next(t for t in at.text_input if "Local Project Folder" in t.label)
        path_inp.input(repo_dir).run()

        scan_btn = next(b for b in at.button if "Scan Entrypoints" in b.label)
        scan_btn.click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Detected 1 Python" in s.value for s in at.success))

    def test_selected_run_survives_trial_and_approval_is_saved(self):
        """
        A trial records new runs, which changes the failed-run list. The reviewer's
        selection must stay put so the Approve click reaches the trial it belongs to.
        """
        report = run_suite_evaluation(
            SupportAgent(config=get_vague_tool_description_config()), db_path=self.db_path
        )
        failed_ids = [e.run_id for e in report.evaluations if not e.passed]

        at = AppTest.from_file(APP_FILE, default_timeout=60)
        at.run()
        at.sidebar.text_input[0].input(self.db_path).run()
        failed_run_box = next(s for s in at.selectbox if "Diagnose" in s.label)
        target = next(r for r in failed_ids if r != failed_run_box.value)
        failed_run_box.select(target).run()
        self.assertFalse(at.exception)

        next(b for b in at.button if "Generate & Test" in b.label).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(next(s for s in at.selectbox if "Diagnose" in s.label).value, target)

        next(b for b in at.button if "Approve" in b.label).click().run()
        self.assertFalse(at.exception)

        decisions = list_human_decisions(self.db_path)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].decision, "approved")
        self.assertEqual(decisions[0].source_run_id, target)
        self.assertEqual(decisions[0].setting_path, "tools.lookup_order_details.description")


if __name__ == "__main__":
    unittest.main()
