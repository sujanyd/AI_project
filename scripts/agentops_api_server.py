#!/usr/bin/env python3
"""
Lightweight, zero-dependency local HTTP API server exposing each stage of the
AgentOps pipeline as a dedicated REST endpoint for n8n (and external tooling).

Endpoints (default http://127.0.0.1:8787):
  GET  /health             — Liveness check
  POST /api/evaluate       — Run Baseline (v1.0.0) vs Candidate suite & persist traces to SQLite
  POST /api/advise         — Run Actionable Improvement Advisor (0-100 score, Grade, 6 pillars, P0-P2 fixes)
  POST /api/diagnose       — Run bounded Read-Only Diagnosis on a failed run_id from SQLite
  POST /api/autofix-trial  — Run allowlisted Copy-Only Autofix Trial on a deepcopy (never mutates live config)

Uses only Python's standard library (http.server) and binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple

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
from src.tracer import init_db


CANDIDATE_CONFIG_BUILDERS = {
    "v1.0.0": get_default_config,
    "v1.0.0-no-retry": get_no_retry_config,
    "v0.9.0-fastfail": get_baseline_fast_fail_config,
    "v0.9.1-vague-prompt": get_vague_clarification_config,
    "v0.9.2-vague-tool-description": get_vague_tool_description_config,
}

# In-memory cache of the latest SuiteReport per workflow_run_id so /api/advise
# can score the exact run produced by /api/evaluate without re-running it.
_SUITE_REPORT_CACHE: Dict[str, Tuple[Any, List[Any], AgentConfig, str]] = {}


def _default_n8n_db_dir() -> Path:
    db_dir = _REPO_ROOT / "data" / "n8n_runs"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir


def handle_evaluate(body: Dict[str, Any]) -> Dict[str, Any]:
    candidate_name = str(body.get("candidate") or "v1.0.0-no-retry").strip()
    suite_name = str(body.get("suite") or "hardened").strip().lower()
    if candidate_name not in CANDIDATE_CONFIG_BUILDERS:
        valid = ", ".join(sorted(CANDIDATE_CONFIG_BUILDERS))
        raise ValueError(f"Unknown candidate '{candidate_name}'. Valid options: {valid}")
    if suite_name not in ("hardened", "canonical"):
        raise ValueError("suite must be 'hardened' or 'canonical'")

    workflow_run_id = str(body.get("workflow_run_id") or f"n8n-{uuid.uuid4().hex[:10]}")
    db_path = str(body.get("db_path") or (_default_n8n_db_dir() / f"{workflow_run_id}.db"))
    init_db(db_path)

    cases = build_hardened_case_list() if suite_name == "hardened" else build_canonical_case_list()
    baseline_cfg = get_default_config()
    candidate_cfg = CANDIDATE_CONFIG_BUILDERS[candidate_name]()

    baseline_report = run_suite_evaluation(
        SupportAgent(config=baseline_cfg),
        db_path=db_path,
        cases=cases,
        config_role="original",
        ground_truth=GROUND_TRUTH_BY_VERSION.get(baseline_cfg.version),
    )
    candidate_report = run_suite_evaluation(
        SupportAgent(config=candidate_cfg),
        db_path=db_path,
        cases=cases,
        config_role="candidate",
        ground_truth=GROUND_TRUTH_BY_VERSION.get(candidate_cfg.version),
    )
    comparison = compare_agents(baseline_report, candidate_report)
    _SUITE_REPORT_CACHE[workflow_run_id] = (candidate_report, cases, candidate_cfg, db_path)

    cand_metrics = candidate_report.metrics
    safety_violations = int(cand_metrics["safety_violations"]["violation_count"])
    failed_runs = [
        {
            "run_id": ev.run_id,
            "case_id": ev.case_id,
            "failure_category": ev.failure_category.value if ev.failure_category else "UNKNOWN",
            "score": ev.score,
        }
        for ev in candidate_report.evaluations
        if not ev.passed
    ]
    regressions = [
        row["case_id"]
        for row in comparison.case_comparisons
        if row.get("delta_status") == "REGRESSION"
    ]

    release_gate_passed = (
        comparison.verdict in ("ACCEPTED", "NEUTRAL")
        and comparison.safety_status == "PASS"
        and safety_violations == 0
        and len(failed_runs) == 0
        and len(regressions) == 0
    )

    return {
        "stage": "01_EVALUATE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workflow_run_id": workflow_run_id,
        "db_path": db_path,
        "suite": suite_name,
        "baseline_version": baseline_cfg.version,
        "candidate_version": candidate_cfg.version,
        "verdict": comparison.verdict,
        "verdict_reason": comparison.reason,
        "release_gate_passed": release_gate_passed,
        "passed_cases": cand_metrics["task_success"]["passed_count"],
        "total_cases": cand_metrics["task_success"]["total_cases"],
        "task_success_rate": cand_metrics["task_success"]["task_success_rate"],
        "tool_failure_rate": cand_metrics["tool_failures"]["tool_failure_rate"],
        "recovery_rate": cand_metrics["recovery"]["recovery_rate"],
        "safety_violations": safety_violations,
        "localization_accuracy": cand_metrics["failure_localization"]["localization_accuracy"],
        "regressions": regressions,
        "failed_count": len(failed_runs),
        "failed_runs": failed_runs,
        "primary_failed_run_id": failed_runs[0]["run_id"] if failed_runs else "",
        "primary_failed_case_id": failed_runs[0]["case_id"] if failed_runs else "",
    }


def handle_advise(body: Dict[str, Any]) -> Dict[str, Any]:
    workflow_run_id = str(body.get("workflow_run_id") or "").strip()
    if workflow_run_id not in _SUITE_REPORT_CACHE:
        # Allow standalone calls by running evaluation first
        eval_data = handle_evaluate(body)
        workflow_run_id = eval_data["workflow_run_id"]
    else:
        eval_data = dict(body)

    candidate_report, cases, candidate_cfg, db_path = _SUITE_REPORT_CACHE[workflow_run_id]
    advisor = generate_improvement_report(candidate_report, cases, candidate_cfg)

    return {
        "stage": "02_IMPROVEMENT_ADVISOR",
        "workflow_run_id": workflow_run_id,
        "db_path": db_path,
        "suite": eval_data.get("suite", "hardened"),
        "candidate_version": candidate_cfg.version,
        "verdict": eval_data.get("verdict", "UNKNOWN"),
        "release_gate_passed": bool(eval_data.get("release_gate_passed", advisor.failed_cases == 0 and advisor.safety_violation_count == 0)),
        "passed_cases": advisor.passed_cases,
        "total_cases": advisor.total_cases,
        "safety_violations": advisor.safety_violation_count,
        "primary_failed_run_id": eval_data.get("primary_failed_run_id", ""),
        "primary_failed_case_id": eval_data.get("primary_failed_case_id", ""),
        "health_score": round(advisor.overall_score, 1),
        "readiness_grade": advisor.grade,
        "executive_summary": advisor.executive_summary,
        "capability_scores": [
            {
                "area_name": cap.area_name,
                "passed": cap.passed,
                "total": cap.total,
                "score_pct": round(cap.score_pct, 1),
                "status": cap.status,
            }
            for cap in advisor.capability_scores
        ],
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
    }


def handle_diagnose(body: Dict[str, Any]) -> Dict[str, Any]:
    db_path = str(body.get("db_path") or "").strip()
    run_id = str(body.get("run_id") or body.get("primary_failed_run_id") or "").strip()
    suite_name = str(body.get("suite") or "hardened").strip().lower()
    if not db_path or not run_id:
        raise ValueError("db_path and run_id (or primary_failed_run_id) are required.")

    cases = build_hardened_case_list() if suite_name == "hardened" else build_canonical_case_list()
    coordinator = AutofixCoordinator(db_path, cases=cases)
    diag = coordinator.diagnose_run(run_id, goal=f"Read-only trace diagnosis for {run_id}")
    summary = coordinator.diagnosis_tools.get_failure_summary(run_id)

    return {
        "stage": "03_READ_ONLY_DIAGNOSIS",
        "workflow_run_id": body.get("workflow_run_id", ""),
        "db_path": db_path,
        "suite": suite_name,
        "candidate_version": body.get("candidate_version", ""),
        "run_id": run_id,
        "case_id": body.get("primary_failed_case_id", ""),
        "passed_cases": body.get("passed_cases", 0),
        "total_cases": body.get("total_cases", len(cases)),
        "health_score": body.get("health_score", 0.0),
        "readiness_grade": body.get("readiness_grade", "F"),
        "read_only_enforced": True,
        "failure_category": str(summary.category),
        "likely_cause": diag.likely_cause,
        "observed_facts": list(diag.observed_facts),
        "cited_evidence_event_ids": list(diag.cited_evidence_event_ids),
        "uncertainty": diag.uncertainty,
        "recommended_next_step": diag.recommended_next_step,
    }


def handle_autofix_trial(body: Dict[str, Any]) -> Dict[str, Any]:
    db_path = str(body.get("db_path") or "").strip()
    run_id = str(body.get("run_id") or body.get("primary_failed_run_id") or "").strip()
    suite_name = str(body.get("suite") or "hardened").strip().lower()
    if not db_path or not run_id:
        raise ValueError("db_path and run_id are required.")

    cases = build_hardened_case_list() if suite_name == "hardened" else build_canonical_case_list()
    coordinator = AutofixCoordinator(db_path, cases=cases)
    diag = coordinator.diagnose_run(run_id, goal=f"Verify allowlisted repair candidate for {run_id}")

    base_out: Dict[str, Any] = {
        "stage": "04_COPY_ONLY_AUTOFIX_TRIAL",
        "workflow_run_id": body.get("workflow_run_id", ""),
        "db_path": db_path,
        "suite": suite_name,
        "candidate_version": body.get("candidate_version", ""),
        "run_id": run_id,
        "case_id": body.get("case_id", ""),
        "failure_category": body.get("failure_category", ""),
        "likely_cause": diag.likely_cause,
        "cited_evidence_event_ids": list(diag.cited_evidence_event_ids),
        "live_config_mutated": False,
        "human_approval_required": True,
    }

    try:
        candidate = coordinator.propose_candidate_from_diagnosis(run_id, diag)
        trial = coordinator.execute_repair_trial(candidate)
        reg_ts = trial.regression_suite_report.metrics["task_success"]
        base_out.update(
            {
                "trial_status": "TRIAL_COMPLETED",
                "repair_id": trial.candidate.repair_id,
                "setting_path": trial.candidate.setting_path,
                "old_value": trial.candidate.old_value,
                "new_value": trial.candidate.new_value,
                "rationale": trial.candidate.rationale,
                "retest_passed": trial.retest_passed,
                "safety_passed": trial.safety_passed,
                "is_acceptable": trial.is_acceptable,
                "before_passed_cases": body.get("passed_cases", 0),
                "after_passed_cases": reg_ts["passed_count"],
                "total_cases": reg_ts["total_cases"],
                "decision_reason": trial.decision_reason,
            }
        )
    except Exception as exc:
        base_out.update(
            {
                "trial_status": "NOT_ALLOWLISTED",
                "setting_path": "NONE",
                "retest_passed": False,
                "safety_passed": False,
                "is_acceptable": False,
                "before_passed_cases": body.get("passed_cases", 0),
                "after_passed_cases": body.get("passed_cases", 0),
                "total_cases": len(cases),
                "decision_reason": str(exc),
            }
        )

    return base_out


class AgentOpsAPIHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        encoded = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "agentops-local-api",
                    "endpoints": [
                        "GET /health",
                        "POST /api/evaluate",
                        "POST /api/advise",
                        "POST /api/diagnose",
                        "POST /api/autofix-trial",
                    ],
                },
            )
            return
        self._send_json(404, {"error": f"Unknown path: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object.")
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        routes = {
            "/api/evaluate": handle_evaluate,
            "/api/advise": handle_advise,
            "/api/diagnose": handle_diagnose,
            "/api/autofix-trial": handle_autofix_trial,
        }
        handler = routes.get(self.path)
        if handler is None:
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            return

        try:
            result = handler(body)
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"Internal error: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[agentops-api] {self.address_string()} - {format % args}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the local AgentOps HTTP API server for n8n workflow orchestration."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), AgentOpsAPIHandler)
    print(f"AgentOps Local API running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
