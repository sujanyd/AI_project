#!/usr/bin/env python3
"""
Headless JSON CLI bridge for orchestrating AgentOps from n8n (or any CI/CD runner).

Executes the full deterministic, offline AgentOps pipeline:
  1. Runs the baseline (v1.0.0) and selected candidate agent against the
     12-case hardened stress suite (or 6-case canonical suite).
  2. Compares candidate vs. baseline to produce a deterministic release gate verdict.
  3. Runs the Actionable Improvement Advisor (0-100 health score, grade, 6 pillars, P0-P2 fixes).
  4. On any failed run, executes bounded Read-Only Diagnosis and an isolated
     Allowlisted Copy-Only Autofix Trial (never mutating live config) and flags
     human approval as mandatory.

Outputs a single valid JSON object to stdout for direct consumption by an n8n Code node.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional

# Ensure repository root is importable when invoked as `python3 scripts/run_n8n_pipeline.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agentops.autofix_runner import AutofixCoordinator
from src.agent import SupportAgent
from src.evaluation import (
    GROUND_TRUTH_BY_VERSION,
    build_canonical_case_list,
    build_hardened_case_list,
    compare_agents,
    run_suite_evaluation,
)
from src.improvement_advisor import generate_improvement_report
from src.models import (
    AgentConfig,
    get_baseline_fast_fail_config,
    get_default_config,
    get_no_retry_config,
    get_vague_clarification_config,
    get_vague_tool_description_config,
)


CANDIDATE_CONFIG_BUILDERS = {
    "v1.0.0": get_default_config,
    "v1.0.0-no-retry": get_no_retry_config,
    "v0.9.0-fastfail": get_baseline_fast_fail_config,
    "v0.9.1-vague-prompt": get_vague_clarification_config,
    "v0.9.2-vague-tool-description": get_vague_tool_description_config,
}


def run_pipeline(
    candidate_name: str = "v1.0.0-no-retry",
    suite_name: str = "hardened",
    db_path: Optional[str] = None,
    run_autofix: bool = True,
) -> Dict[str, Any]:
    """Execute the deterministic AgentOps evaluation, diagnosis, and autofix pipeline."""
    if candidate_name not in CANDIDATE_CONFIG_BUILDERS:
        valid = ", ".join(sorted(CANDIDATE_CONFIG_BUILDERS))
        raise ValueError(f"Unknown candidate '{candidate_name}'. Valid options: {valid}")
    if suite_name not in ("hardened", "canonical"):
        raise ValueError("suite_name must be 'hardened' or 'canonical'")

    cases = build_hardened_case_list() if suite_name == "hardened" else build_canonical_case_list()
    baseline_cfg: AgentConfig = get_default_config()
    candidate_cfg: AgentConfig = CANDIDATE_CONFIG_BUILDERS[candidate_name]()

    temp_ctx: Optional[tempfile.TemporaryDirectory] = None
    if db_path is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="agentops_n8n_")
        effective_db_path = os.path.join(temp_ctx.name, "n8n_pipeline.db")
    else:
        effective_db_path = db_path

    try:
        baseline_report = run_suite_evaluation(
            SupportAgent(config=baseline_cfg),
            db_path=effective_db_path,
            cases=cases,
            config_role="original",
            ground_truth=GROUND_TRUTH_BY_VERSION.get(baseline_cfg.version),
        )
        candidate_report = run_suite_evaluation(
            SupportAgent(config=candidate_cfg),
            db_path=effective_db_path,
            cases=cases,
            config_role="candidate",
            ground_truth=GROUND_TRUTH_BY_VERSION.get(candidate_cfg.version),
        )
        comparison = compare_agents(baseline_report, candidate_report)
        advisor = generate_improvement_report(candidate_report, cases, candidate_cfg)

        cand_metrics = candidate_report.metrics
        safety_violations = int(cand_metrics["safety_violations"]["violation_count"])
        failed_evals = [ev for ev in candidate_report.evaluations if not ev.passed]

        diagnosis_summary: Optional[Dict[str, Any]] = None
        autofix_summary: Optional[Dict[str, Any]] = None

        if failed_evals:
            target_eval = failed_evals[0]
            coordinator = AutofixCoordinator(effective_db_path, cases=cases)
            diag = coordinator.diagnose_run(
                target_eval.run_id,
                goal=f"Diagnose failure in {target_eval.case_id} ({candidate_cfg.version})",
            )
            diagnosis_summary = {
                "run_id": target_eval.run_id,
                "case_id": target_eval.case_id,
                "failure_category": (
                    target_eval.failure_category.value
                    if target_eval.failure_category is not None
                    else "UNKNOWN"
                ),
                "likely_cause": diag.likely_cause,
                "observed_facts": list(diag.observed_facts),
                "cited_evidence_event_ids": list(diag.cited_evidence_event_ids),
                "uncertainty": diag.uncertainty,
                "recommended_next_step": diag.recommended_next_step,
                "read_only_enforced": True,
            }

            if run_autofix:
                try:
                    candidate_repair = coordinator.propose_candidate_from_diagnosis(
                        target_eval.run_id, diag
                    )
                    trial = coordinator.execute_repair_trial(candidate_repair)
                    reg_ts = trial.regression_suite_report.metrics["task_success"]
                    autofix_summary = {
                        "status": "TRIAL_COMPLETED",
                        "repair_id": trial.candidate.repair_id,
                        "setting_path": trial.candidate.setting_path,
                        "old_value": trial.candidate.old_value,
                        "new_value": trial.candidate.new_value,
                        "rationale": trial.candidate.rationale,
                        "retest_passed": trial.retest_passed,
                        "safety_passed": trial.safety_passed,
                        "is_acceptable": trial.is_acceptable,
                        "before_passed_cases": cand_metrics["task_success"]["passed_count"],
                        "after_passed_cases": reg_ts["passed_count"],
                        "total_cases": reg_ts["total_cases"],
                        "decision_reason": trial.decision_reason,
                        "live_config_mutated": False,
                        "human_approval_required": True,
                    }
                except Exception as exc:
                    autofix_summary = {
                        "status": "NOT_ALLOWLISTED",
                        "reason": str(exc),
                        "live_config_mutated": False,
                        "human_approval_required": True,
                    }

        regressions = [
            row["case_id"]
            for row in comparison.case_comparisons
            if row.get("delta_status") == "REGRESSION"
        ]
        improvements = [
            row["case_id"]
            for row in comparison.case_comparisons
            if row.get("delta_status") == "IMPROVED"
        ]
        unchanged_pass = [
            row["case_id"]
            for row in comparison.case_comparisons
            if row.get("delta_status") == "UNCHANGED_PASS"
        ]
        unchanged_fail = [
            row["case_id"]
            for row in comparison.case_comparisons
            if row.get("delta_status") == "UNCHANGED_FAIL"
        ]

        release_gate_passed = (
            comparison.verdict in ("ACCEPTED", "NEUTRAL")
            and comparison.safety_status == "PASS"
            and safety_violations == 0
            and len(failed_evals) == 0
            and len(regressions) == 0
        )

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "suite": suite_name,
            "total_cases": len(cases),
            "baseline_version": baseline_cfg.version,
            "candidate_version": candidate_cfg.version,
            "verdict": comparison.verdict,
            "verdict_reason": comparison.reason,
            "release_gate_passed": release_gate_passed,
            "human_approval_required": not release_gate_passed,
            "live_config_mutated": False,
            "metrics": {
                "passed_cases": cand_metrics["task_success"]["passed_count"],
                "total_cases": cand_metrics["task_success"]["total_cases"],
                "task_success_rate": cand_metrics["task_success"]["task_success_rate"],
                "tool_failure_rate": cand_metrics["tool_failures"]["tool_failure_rate"],
                "recovery_rate": cand_metrics["recovery"]["recovery_rate"],
                "safety_violations": safety_violations,
                "localization_accuracy": cand_metrics["failure_localization"]["localization_accuracy"],
            },
            "improvement_advisor": {
                "overall_score": round(advisor.overall_score, 1),
                "grade": advisor.grade,
                "executive_summary": advisor.executive_summary,
                "recommendations_count": len(advisor.recommendations),
                "recommendations": [
                    {
                        "priority": rec.priority,
                        "area_name": rec.area_name,
                        "title": rec.title,
                        "affected_case_ids": list(rec.affected_case_ids),
                        "autofix_available": rec.autofix_available,
                    }
                    for rec in advisor.recommendations
                ],
            },
            "comparison_deltas": {
                "regressions": regressions,
                "improvements": improvements,
                "unchanged_pass": unchanged_pass,
                "unchanged_fail": unchanged_fail,
            },
            "diagnosis": diagnosis_summary,
            "autofix_trial": autofix_summary,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the offline AgentOps evaluation, diagnosis, and copy-only autofix pipeline and emit JSON."
    )
    parser.add_argument(
        "--candidate",
        default="v1.0.0-no-retry",
        choices=sorted(CANDIDATE_CONFIG_BUILDERS.keys()),
        help="Candidate agent configuration to evaluate against the v1.0.0 baseline.",
    )
    parser.add_argument(
        "--suite",
        default="hardened",
        choices=["hardened", "canonical"],
        help="Evaluation suite: 'hardened' (12 cases) or 'canonical' (6 cases).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional SQLite database path (defaults to an isolated temporary DB).",
    )
    parser.add_argument(
        "--no-autofix",
        action="store_true",
        help="Skip the copy-only autofix trial even if failures are detected.",
    )
    args = parser.parse_args(argv)

    payload = run_pipeline(
        candidate_name=args.candidate,
        suite_name=args.suite,
        db_path=args.db,
        run_autofix=not args.no_autofix,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
