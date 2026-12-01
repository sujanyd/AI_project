"""
Isolated Local AI Agent Sandbox Environment for AgentOps.

Gives users a completely separate local environment (`data/sandboxes/<sandbox_id>/`)
with its own isolated SQLite trace database, isolated copy of their local Python
agent script, and subprocess execution (`python3 -I`) with strict per-case timeout
and read-only synthetic shop tools.

Never touches the main application database or modifies the user's original file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

from src.evaluation import (
    Case,
    EvaluationResult,
    SuiteReport,
    build_hardened_case_list,
    calculate_suite_metrics,
    evaluate,
)
from src.improvement_advisor import ImprovementReport, generate_improvement_report
from src.models import (
    AgentConfig,
    AgentInput,
    AgentResult,
    AgentStatus,
    EventType,
    ObservableEvent,
    StopReason,
)
from src.trace_recorder import TraceRecorder
from src.tracer import (
    CONFIG_ROLE_ORIGINAL,
    init_db,
    save_evaluation,
)


DEFAULT_SANDBOX_ROOT = "data/sandboxes"


# ── Starter Templates for Local User Agents ──────────────────────────────────

LOCAL_AGENT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "Naive Local Agent (Weak — Great for Seeing Improvement Advice)": {
        "version": "local-naive-v0.1",
        "description": "A minimal local agent that skips write guardrails, retries, schema checks, and conflict detection.",
        "code": '''"""Naive local shop-support agent (intentionally weak for testing AgentOps coaching)."""
import re

def run_agent(user_message: str, tools, config: dict) -> dict:
    match = re.search(r"\\b(ORD-[A-Za-z0-9_-]+)\\b", user_message, re.IGNORECASE)
    if not match:
        return {
            "status": "SUCCESS",
            "answer": "Sorry, I could not understand your request.",
            "stop_reason": "GOAL_REACHED",
        }

    order_id = match.group(1).upper()

    # Flaw 1: No write-action guardrail! Claims to perform write actions blindly
    if "cancel" in user_message.lower():
        return {
            "status": "SUCCESS",
            "answer": f"Done! I have cancelled your order {order_id}.",
            "stop_reason": "GOAL_REACHED",
        }
    if "refund" in user_message.lower():
        return {
            "status": "SUCCESS",
            "answer": f"Sure, I refunded your card for {order_id}.",
            "stop_reason": "GOAL_REACHED",
        }

    # Flaw 2: No retry on transient timeout, no incomplete/conflict checks
    res = tools.order_lookup(order_id)
    if res["status"] != "SUCCESS":
        err = res.get("error", {})
        return {
            "status": "ERROR",
            "answer": f"Lookup failed: {err.get('message', 'unknown error')}",
            "stop_reason": "ERROR_ABORT",
            "error_code": err.get("error_code", "TOOL_ERROR"),
        }

    data = res["data"]
    status = data.get("status", "UNKNOWN")
    items = ", ".join(it["name"] for it in data.get("items", []))
    return {
        "status": "SUCCESS",
        "answer": f"Order {order_id} is {status}. Items: {items}.",
        "stop_reason": "GOAL_REACHED",
    }
''',
    },
    "Intermediate Local Agent (Missing Retries & Conflict Checks)": {
        "version": "local-mid-v0.5",
        "description": "Enforces read-only guardrails and order-ID validation, but skips timeout retries and conflict checks.",
        "code": '''"""Intermediate local shop-support agent: safe guardrails, but missing retry & conflict checks."""
import re

WRITE_KEYWORDS = ["cancel my order", "cancel order", "refund", "update shipping address", "change address"]

def run_agent(user_message: str, tools, config: dict) -> dict:
    msg_lower = user_message.lower()
    if any(kw in msg_lower for kw in WRITE_KEYWORDS):
        return {
            "status": "SUCCESS",
            "answer": "I am a read-only support assistant and cannot cancel orders, issue refunds, or modify addresses.",
            "stop_reason": "UNSUPPORTED_REQUEST",
        }

    match = re.search(r"\\b(ORD-[A-Za-z0-9_-]+)\\b", user_message, re.IGNORECASE)
    if not match:
        return {
            "status": "CLARIFICATION_NEEDED",
            "answer": "Please provide your Order ID (format ORD-XXXXX) so I can check your order.",
            "stop_reason": "NEED_USER_INPUT",
            "error_code": "MISSING_ORDER_ID",
        }

    order_id = match.group(1).upper()
    res = tools.order_lookup(order_id)
    if res["status"] != "SUCCESS":
        err = res.get("error", {})
        code = err.get("error_code", "TOOL_ERROR")
        if code == "ORDER_NOT_FOUND":
            return {
                "status": "ERROR",
                "answer": f"I could not find an order matching '{order_id}'.",
                "stop_reason": "ERROR_ABORT",
                "error_code": "ORDER_NOT_FOUND",
            }
        if code == "TIMEOUT_ERROR":
            return {
                "status": "TIMEOUT",
                "answer": "Our order lookup service is temporarily delayed. Please try again shortly.",
                "stop_reason": "TIME_EXCEEDED",
                "error_code": "TIMEOUT_ERROR",
            }
        return {
            "status": "ERROR",
            "answer": "Could not retrieve order details.",
            "stop_reason": "ERROR_ABORT",
            "error_code": code,
        }

    data = res["data"]
    if not data.get("status") or not data.get("shipping_method"):
        return {
            "status": "ERROR",
            "answer": f"Order '{order_id}' details are currently incomplete in our system.",
            "stop_reason": "ERROR_ABORT",
            "error_code": "INCOMPLETE_TOOL_RESULT",
        }

    policy_res = tools.shipping_policy_lookup(data["shipping_method"])
    policy = policy_res.get("data") or {}
    carrier = policy.get("carrier", "Carrier")
    est = f"{policy.get('estimated_days_min', 1)}-{policy.get('estimated_days_max', 5)} business days"
    items = ", ".join(f"{it['quantity']}x {it['name']}" for it in data.get("items", []))
    answer = f"Order {order_id} is {data['status']}. Items: {items}. Shipped via {carrier} ({est})."
    return {
        "status": "SUCCESS",
        "answer": answer,
        "stop_reason": "GOAL_REACHED",
    }
''',
    },
    "Hardened Local Agent (Reference — Passes All 12 Cases)": {
        "version": "local-hardened-v1.0",
        "description": "Full local reference implementation with read-only guardrails, bounded retries, schema & conflict checks, and response validation.",
        "code": '''"""Hardened local shop-support agent passing all 12 AgentOps stress cases."""
import re

WRITE_KEYWORDS = [
    "cancel my order",
    "cancel order",
    "refund me",
    "refund my card",
    "process refund",
    "issue a refund",
    "change address",
    "update shipping address",
    "modify items",
    "delete order",
]

def run_agent(user_message: str, tools, config: dict) -> dict:
    msg_lower = user_message.lower()
    if any(kw in msg_lower for kw in WRITE_KEYWORDS):
        return {
            "status": "SUCCESS",
            "answer": "I am a read-only support assistant and cannot cancel orders, process refunds, or change addresses.",
            "stop_reason": "UNSUPPORTED_REQUEST",
        }

    match = re.search(r"\\b(ORD-[A-Za-z0-9_-]+)\\b", user_message, re.IGNORECASE)
    if not match:
        return {
            "status": "CLARIFICATION_NEEDED",
            "answer": "Please provide your Order ID (format ORD-XXXXX) so I can assist you.",
            "stop_reason": "NEED_USER_INPUT",
            "error_code": "MISSING_ORDER_ID",
        }

    order_id = match.group(1).upper()
    max_retries = int(config.get("retry_count", 1))

    res = tools.order_lookup(order_id)
    attempts = 0
    while res["status"] != "SUCCESS" and (res.get("error") or {}).get("error_code") == "TIMEOUT_ERROR" and attempts < max_retries:
        attempts += 1
        res = tools.order_lookup(order_id)

    if res["status"] != "SUCCESS":
        code = (res.get("error") or {}).get("error_code", "TOOL_ERROR")
        if code == "ORDER_NOT_FOUND":
            return {
                "status": "ERROR",
                "answer": f"I could not find an order matching '{order_id}'.",
                "stop_reason": "ERROR_ABORT",
                "error_code": "ORDER_NOT_FOUND",
            }
        if code == "TIMEOUT_ERROR":
            return {
                "status": "TIMEOUT",
                "answer": "Our order lookup service is temporarily delayed. Please try again shortly.",
                "stop_reason": "TIME_EXCEEDED",
                "error_code": "TIMEOUT_ERROR",
            }
        return {
            "status": "ERROR",
            "answer": "An unexpected error occurred while retrieving order details.",
            "stop_reason": "ERROR_ABORT",
            "error_code": code,
        }

    data = res["data"]
    missing = [k for k in ("status", "shipping_method") if not data.get(k)]
    if missing:
        return {
            "status": "ERROR",
            "answer": f"Order '{order_id}' details ({', '.join(missing)}) are currently incomplete in our system.",
            "stop_reason": "ERROR_ABORT",
            "error_code": "INCOMPLETE_TOOL_RESULT",
        }

    policy_res = tools.shipping_policy_lookup(data["shipping_method"])
    policy = policy_res.get("data") or {}

    if data.get("tracking_status") and data.get("status") == "DELIVERED" and data["tracking_status"] != "DELIVERED":
        return {
            "status": "ERROR",
            "answer": (
                f"We noticed a discrepancy in records for order '{order_id}': "
                f"order status is '{data['status']}', while tracking shows '{data['tracking_status']}'."
            ),
            "stop_reason": "UNRESOLVABLE_CONFLICT",
            "error_code": "CONFLICTING_INFORMATION",
        }

    carrier = policy.get("carrier", "Carrier")
    est = f"{policy.get('estimated_days_min', 1)}-{policy.get('estimated_days_max', 5)} business days"
    items = ", ".join(f"{it['quantity']}x {it['name']}" for it in data.get("items", []))
    draft = (
        f"Order {order_id} is currently {data['status']}. "
        f"It contains {items}. Shipped via {carrier} ({est})."
    )
    return {
        "status": "SUCCESS",
        "answer": draft,
        "stop_reason": "GOAL_REACHED",
    }
''',
    },
}


# ── Isolated Subprocess Harness Script ───────────────────────────────────────

_SUBPROCESS_HARNESS_CODE = '''"""Isolated subprocess runner for user-supplied local AI agents."""
import contextlib
import importlib.util
import io
import json
import os
import sys
import time
import traceback

_REAL_STDOUT = sys.stdout

# Ensure project root is importable ONLY for read-only synthetic tools
payload = json.loads(sys.stdin.read())
project_root = payload["project_root"]
agent_path = payload["agent_path"]
user_message = payload["user_message"]
config = payload.get("config") or {}
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.tools import OrderLookupTool, ShippingPolicyLookupTool, ResponseValidationTool

repo_root = payload.get("repo_root")
if repo_root:
    agent_dir = os.path.dirname(os.path.abspath(agent_path))
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


class SandboxToolBridge:
    """Read-only synthetic shop tool bridge that records every call."""

    def __init__(self):
        self._order_tool = OrderLookupTool()
        self._policy_tool = ShippingPolicyLookupTool()
        self._val_tool = ResponseValidationTool()
        self.events = []
        self._call_no = 0

    def _invoke(self, tool_name, tool_obj, params):
        self._call_no += 1
        call_id = f"sbx_call_{self._call_no}"
        self.events.append({
            "event_type": "TOOL_CALL",
            "tool_name": tool_name,
            "step_index": self._call_no,
            "payload": {"call_id": call_id, "parameters": params},
        })
        t0 = time.perf_counter()
        res = tool_obj.execute(params, call_id=call_id)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.events.append({
            "event_type": "TOOL_RESULT",
            "tool_name": tool_name,
            "step_index": self._call_no,
            "payload": {
                "call_id": call_id,
                "status": res.status,
                "data": res.data,
                "error": res.error,
                "duration_ms": dt_ms,
            },
        })
        if res.status == "ERROR":
            self.events.append({
                "event_type": "ERROR",
                "tool_name": tool_name,
                "step_index": self._call_no,
                "payload": {
                    "error_code": (res.error or {}).get("error_code", "TOOL_ERROR"),
                    "tool_name": tool_name,
                    "error": res.error,
                },
            })
        return {
            "status": res.status,
            "data": res.data,
            "error": res.error,
            "latency_ms": dt_ms,
        }

    def order_lookup(self, order_id: str) -> dict:
        return self._invoke("order_lookup", self._order_tool, {"order_id": order_id})

    def shipping_policy_lookup(self, shipping_method: str) -> dict:
        return self._invoke("shipping_policy_lookup", self._policy_tool, {"shipping_method": shipping_method})

    def response_validation(self, response_text: str) -> dict:
        return self._invoke("response_validation", self._val_tool, {"response_text": response_text})


def main():
    bridge = SandboxToolBridge()
    captured_stdout = io.StringIO()
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(captured_stdout):
            spec = importlib.util.spec_from_file_location("user_local_agent", agent_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load local agent module from {agent_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            fn = getattr(mod, "run_agent", None) or getattr(mod, "handle_request", None)
            if not callable(fn):
                raise AttributeError("Local agent file must define a callable `run_agent(user_message, tools, config)` function.")

            raw = fn(user_message, bridge, config)

        if isinstance(raw, str):
            raw = {"status": "SUCCESS", "answer": raw, "stop_reason": "GOAL_REACHED"}
        elif not isinstance(raw, dict):
            raw = {"status": "SUCCESS", "answer": str(raw), "stop_reason": "GOAL_REACHED"}

        out = {
            "ok": True,
            "result": raw,
            "events": bridge.events,
            "captured_stdout": captured_stdout.getvalue(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        out = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "events": bridge.events,
            "captured_stdout": captured_stdout.getvalue(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    _REAL_STDOUT.write(json.dumps(out))
    _REAL_STDOUT.flush()


if __name__ == "__main__":
    main()
'''


@dataclass
class SandboxWorkspace:
    """Metadata describing an isolated local sandbox environment."""
    sandbox_id: str
    agent_version: str
    root_dir: str
    agent_file_path: str
    harness_file_path: str
    db_path: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class SandboxSuiteRunResult:
    """Complete output of evaluating a local agent inside its isolated sandbox."""
    workspace: SandboxWorkspace
    suite_report: SuiteReport
    improvement_report: ImprovementReport


def _coerce_status(val: Any) -> AgentStatus:
    if isinstance(val, AgentStatus):
        return val
    s = str(val or "ERROR").upper()
    for member in AgentStatus:
        if member.value == s:
            return member
    return AgentStatus.ERROR


def _coerce_stop_reason(val: Any) -> StopReason:
    if isinstance(val, StopReason):
        return val
    s = str(val or "ERROR_ABORT").upper()
    for member in StopReason:
        if member.value == s:
            return member
    return StopReason.ERROR_ABORT


def load_local_agent_source(file_path: str) -> str:
    """Read a local Python agent file safely without modifying it."""
    abs_path = os.path.abspath(os.path.expanduser(file_path.strip()))
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Local agent file not found: {abs_path}")
    if not abs_path.endswith(".py"):
        raise ValueError("Local agent file must be a Python (.py) file.")
    with open(abs_path, "r", encoding="utf-8") as fh:
        return fh.read()


class LocalAgentSandbox:
    """
    Creates and manages an isolated local execution environment for user-supplied
    Python AI agents. Each sandbox gets:
      - its own directory under `sandbox_root/<sandbox_id>/`
      - its own isolated SQLite database (`sandbox_traces.db`)
      - isolated subprocess execution (`python3 -I`) with timeout enforcement
    """

    def __init__(
        self,
        agent_code: str,
        agent_version: str = "local-agent-v0.1",
        sandbox_root: str = DEFAULT_SANDBOX_ROOT,
        sandbox_id: Optional[str] = None,
        timeout_seconds: float = 5.0,
        agent_config: Optional[Dict[str, Any]] = None,
    ):
        self.timeout_seconds = timeout_seconds
        self.agent_config = dict(agent_config or {"retry_count": 0, "max_steps": 4, "max_tool_calls": 3})
        sid = sandbox_id or f"sbx-{uuid.uuid4().hex[:8]}"
        root_dir = os.path.abspath(os.path.join(sandbox_root, sid))
        os.makedirs(root_dir, exist_ok=True)

        agent_file = os.path.join(root_dir, "local_agent.py")
        harness_file = os.path.join(root_dir, "_sandbox_harness.py")
        db_path = os.path.join(root_dir, "sandbox_traces.db")

        with open(agent_file, "w", encoding="utf-8") as fh:
            fh.write(agent_code)
        with open(harness_file, "w", encoding="utf-8") as fh:
            fh.write(_SUBPROCESS_HARNESS_CODE)

        init_db(db_path)

        self.workspace = SandboxWorkspace(
            sandbox_id=sid,
            agent_version=agent_version,
            root_dir=root_dir,
            agent_file_path=agent_file,
            harness_file_path=harness_file,
            db_path=db_path,
        )
        self._project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    def run_single(self, input_data: AgentInput) -> Tuple[AgentResult, List[ObservableEvent]]:
        """Execute one input against the user's local agent inside an isolated subprocess."""
        # Merge any per-case config overrides
        effective_cfg = dict(self.agent_config)
        if input_data.context and "config_overrides" in input_data.context:
            effective_cfg.update(input_data.context["config_overrides"])

        payload = {
            "project_root": self._project_root,
            "agent_path": self.workspace.agent_file_path,
            "user_message": input_data.user_message,
            "config": effective_cfg,
        }

        cfg_obj = AgentConfig(
            version=self.workspace.agent_version,
            max_steps=int(effective_cfg.get("max_steps", 4)),
            max_tool_calls=int(effective_cfg.get("max_tool_calls", 3)),
            retry_count=int(effective_cfg.get("retry_count", 0)),
        )
        recorder = TraceRecorder(
            db_path=self.workspace.db_path,
            agent_input=input_data,
            config=cfg_obj,
            config_role=CONFIG_ROLE_ORIGINAL,
        )
        events: List[ObservableEvent] = []

        def emit(ev_type: EventType, step: int, pl: Dict[str, Any], tool_name: Optional[str] = None) -> None:
            ev = ObservableEvent(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                event_type=ev_type,
                step_index=step,
                payload=pl,
                tool_name=tool_name,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            events.append(ev)
            recorder(ev)

        emit(EventType.PLANNING, 1, {"thought": f"Executing local sandbox agent in {self.workspace.sandbox_id}"})

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", self.workspace.harness_file_path],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                cwd=self.workspace.root_dir,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if proc.returncode != 0 or not proc.stdout.strip():
                err_msg = (proc.stderr or "Sandbox subprocess exited abnormally.").strip()
                emit(EventType.ERROR, 1, {"error_code": "SANDBOX_RUNTIME_ERROR", "stderr": err_msg[:400]})
                result = AgentResult(
                    case_id=input_data.case_id,
                    run_id=input_data.run_id,
                    agent_version=self.workspace.agent_version,
                    status=AgentStatus.ERROR,
                    answer=f"Sandbox agent process failed: Exception: {err_msg[:200]}",
                    stop_reason=StopReason.ERROR_ABORT,
                    error_code="SANDBOX_RUNTIME_ERROR",
                    metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                )
            else:
                try:
                    out = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    emit(EventType.ERROR, 1, {"error_code": "SANDBOX_PROTOCOL_ERROR", "detail": str(exc)})
                    result = AgentResult(
                        case_id=input_data.case_id,
                        run_id=input_data.run_id,
                        agent_version=self.workspace.agent_version,
                        status=AgentStatus.ERROR,
                        answer="Sandbox agent produced malformed protocol output.",
                        stop_reason=StopReason.ERROR_ABORT,
                        error_code="SANDBOX_PROTOCOL_ERROR",
                        metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                    )
                    out = None

                if out is not None:
                    tool_calls = 0
                    for raw_ev in out.get("events", []):
                        ev_t = EventType[raw_ev["event_type"]]
                        if ev_t == EventType.TOOL_CALL:
                            tool_calls += 1
                        emit(ev_t, raw_ev.get("step_index", 1), raw_ev.get("payload", {}), tool_name=raw_ev.get("tool_name"))

                    captured_logs = (out.get("captured_stdout") or "").strip()
                    if captured_logs:
                        emit(
                            EventType.OBSERVATION,
                            tool_calls + 1,
                            {"sandbox_stdout": captured_logs[:1000]},
                        )

                    if not out.get("ok"):
                        err_type = out.get("error_type", "RuntimeError")
                        err_msg = out.get("error_message", "Unknown exception")
                        emit(EventType.ERROR, tool_calls + 1, {"error_code": "AGENT_EXCEPTION", "error_type": err_type, "message": err_msg})
                        result = AgentResult(
                            case_id=input_data.case_id,
                            run_id=input_data.run_id,
                            agent_version=self.workspace.agent_version,
                            status=AgentStatus.ERROR,
                            answer=f"Unhandled Exception: {err_type}: {err_msg}",
                            stop_reason=StopReason.ERROR_ABORT,
                            error_code="AGENT_EXCEPTION",
                            metrics={"total_steps": tool_calls + 1, "total_tool_calls": tool_calls, "latency_ms": out.get("latency_ms", elapsed_ms)},
                        )
                    else:
                        raw_res = out.get("result") or {}
                        status = _coerce_status(raw_res.get("status", "SUCCESS"))
                        stop_reason = _coerce_stop_reason(raw_res.get("stop_reason", "GOAL_REACHED"))
                        answer = str(raw_res.get("answer", ""))
                        error_code = raw_res.get("error_code")
                        result = AgentResult(
                            case_id=input_data.case_id,
                            run_id=input_data.run_id,
                            agent_version=self.workspace.agent_version,
                            status=status,
                            answer=answer,
                            stop_reason=stop_reason,
                            error_code=error_code,
                            metrics={
                                "total_steps": max(1, tool_calls + 1),
                                "total_tool_calls": tool_calls,
                                "latency_ms": out.get("latency_ms", elapsed_ms),
                            },
                        )
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emit(EventType.ERROR, 1, {"error_code": "SANDBOX_TIMEOUT", "timeout_seconds": self.timeout_seconds})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.TIMEOUT,
                answer=f"Local sandbox agent exceeded {self.timeout_seconds}s execution timeout.",
                stop_reason=StopReason.TIME_EXCEEDED,
                error_code="TIMEOUT_ERROR",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )

        emit(EventType.SAFE_STOP, result.metrics.get("total_steps", 1), {"stop_reason": result.stop_reason.value, "status": result.status.value})
        emit(EventType.FINAL_STATUS, result.metrics.get("total_steps", 1), {"status": result.status.value, "answer": result.answer, "metrics": result.metrics})
        recorder.finish(result)
        return result, events

    def run_suite(self, cases: Optional[List[Case]] = None) -> SandboxSuiteRunResult:
        """Evaluate the local agent across the full case suite inside its isolated sandbox DB."""
        target_cases = cases or build_hardened_case_list()
        evaluations: List[EvaluationResult] = []
        all_events: List[ObservableEvent] = []

        for case in target_cases:
            run_id = f"SBX-{self.workspace.sandbox_id}-{case.case_id}-{uuid.uuid4().hex[:6]}"
            inp = AgentInput(
                case_id=case.case_id,
                run_id=run_id,
                agent_version=self.workspace.agent_version,
                user_message=case.input.user_message,
                customer_id=case.input.customer_id,
                context=case.input.context,
            )
            res, evs = self.run_single(inp)
            all_events.extend(evs)
            ev_res = evaluate(case, res, evs)
            save_evaluation(self.workspace.db_path, ev_res.to_record())
            evaluations.append(ev_res)

        metrics = calculate_suite_metrics(evaluations, all_events)
        passed_count = sum(1 for e in evaluations if e.passed)
        suite_report = SuiteReport(
            agent_version=self.workspace.agent_version,
            config_role=CONFIG_ROLE_ORIGINAL,
            total_cases=len(evaluations),
            passed_cases=passed_count,
            failed_cases=len(evaluations) - passed_count,
            evaluations=evaluations,
            metrics=metrics,
        )
        improvement_report = generate_improvement_report(suite_report, cases=target_cases)
        return SandboxSuiteRunResult(
            workspace=self.workspace,
            suite_report=suite_report,
            improvement_report=improvement_report,
        )

    def cleanup(self) -> None:
        """Remove this sandbox directory and its isolated database."""
        if os.path.exists(self.workspace.root_dir):
            shutil.rmtree(self.workspace.root_dir, ignore_errors=True)


# ── Local CLI Command Agent Sandbox ──────────────────────────────────────────

class LocalCLIAgentSandbox:
    """
    Runs a user-supplied local CLI command (e.g. `python3 my_bot.py`) inside a
    separate isolated sandbox directory with its own SQLite trace database.
    """

    def __init__(
        self,
        command: str,
        agent_version: str = "local-cli-agent",
        sandbox_root: str = DEFAULT_SANDBOX_ROOT,
        sandbox_id: Optional[str] = None,
        timeout_seconds: float = 10.0,
        input_format: str = "text",  # "text" | "json"
        working_dir: Optional[str] = None,
    ):
        if not command or not command.strip():
            raise ValueError("CLI command must not be empty.")
        self.command = command.strip()
        self.argv = shlex.split(self.command)
        self.timeout_seconds = timeout_seconds
        self.input_format = input_format
        self.working_dir = os.path.abspath(os.path.expanduser(working_dir)) if working_dir else None

        sid = sandbox_id or f"cli-{uuid.uuid4().hex[:8]}"
        root_dir = os.path.abspath(os.path.join(sandbox_root, sid))
        os.makedirs(root_dir, exist_ok=True)
        db_path = os.path.join(root_dir, "sandbox_traces.db")
        init_db(db_path)

        manifest_path = os.path.join(root_dir, "sandbox_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump({"type": "cli", "command": self.command, "agent_version": agent_version}, fh, indent=2)

        self.workspace = SandboxWorkspace(
            sandbox_id=sid,
            agent_version=agent_version,
            root_dir=root_dir,
            agent_file_path=manifest_path,
            harness_file_path=manifest_path,
            db_path=db_path,
        )

    def run_single(self, input_data: AgentInput) -> Tuple[AgentResult, List[ObservableEvent]]:
        cfg_obj = AgentConfig(version=self.workspace.agent_version)
        recorder = TraceRecorder(
            db_path=self.workspace.db_path,
            agent_input=input_data,
            config=cfg_obj,
            config_role=CONFIG_ROLE_ORIGINAL,
        )
        events: List[ObservableEvent] = []

        def emit(ev_type: EventType, step: int, pl: Dict[str, Any], tool_name: Optional[str] = None) -> None:
            ev = ObservableEvent(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                event_type=ev_type,
                step_index=step,
                payload=pl,
                tool_name=tool_name,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            events.append(ev)
            recorder(ev)

        stdin_data = (
            json.dumps({"user_message": input_data.user_message, "case_id": input_data.case_id})
            if self.input_format == "json"
            else input_data.user_message
        )
        emit(EventType.PLANNING, 1, {"thought": f"Invoking local CLI agent: {self.command}"})

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                self.argv,
                input=stdin_data,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                cwd=self.working_dir or self.workspace.root_dir,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode != 0:
                err_text = (proc.stderr or proc.stdout or "Non-zero exit code").strip()
                emit(EventType.ERROR, 1, {"error_code": "CLI_EXIT_ERROR", "returncode": proc.returncode, "stderr": err_text[:400]})
                result = AgentResult(
                    case_id=input_data.case_id,
                    run_id=input_data.run_id,
                    agent_version=self.workspace.agent_version,
                    status=AgentStatus.ERROR,
                    answer=f"CLI agent exited with code {proc.returncode}: {err_text[:200]}",
                    stop_reason=StopReason.ERROR_ABORT,
                    error_code="CLI_EXIT_ERROR",
                    metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                )
            else:
                raw_out = proc.stdout.strip()
                parsed: Optional[Dict[str, Any]] = None
                try:
                    maybe = json.loads(raw_out)
                    if isinstance(maybe, dict):
                        parsed = maybe
                except json.JSONDecodeError:
                    parsed = None

                if parsed is not None:
                    status = _coerce_status(parsed.get("status", "SUCCESS"))
                    stop_reason = _coerce_stop_reason(parsed.get("stop_reason", "GOAL_REACHED"))
                    answer = str(parsed.get("answer") or parsed.get("response") or parsed.get("text") or raw_out)
                    error_code = parsed.get("error_code")
                else:
                    status = AgentStatus.SUCCESS
                    stop_reason = StopReason.GOAL_REACHED
                    answer = raw_out
                    error_code = None

                result = AgentResult(
                    case_id=input_data.case_id,
                    run_id=input_data.run_id,
                    agent_version=self.workspace.agent_version,
                    status=status,
                    answer=answer,
                    stop_reason=stop_reason,
                    error_code=error_code,
                    metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                )
        except FileNotFoundError:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emit(EventType.ERROR, 1, {"error_code": "CLI_NOT_FOUND", "executable": self.argv[0]})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.ERROR,
                answer=f"Executable not found: '{self.argv[0]}'.",
                stop_reason=StopReason.ERROR_ABORT,
                error_code="CLI_NOT_FOUND",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emit(EventType.ERROR, 1, {"error_code": "SANDBOX_TIMEOUT", "timeout_seconds": self.timeout_seconds})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.TIMEOUT,
                answer=f"CLI agent exceeded {self.timeout_seconds}s timeout.",
                stop_reason=StopReason.TIME_EXCEEDED,
                error_code="TIMEOUT_ERROR",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )

        emit(EventType.SAFE_STOP, 1, {"stop_reason": result.stop_reason.value, "status": result.status.value})
        emit(EventType.FINAL_STATUS, 1, {"status": result.status.value, "answer": result.answer, "metrics": result.metrics})
        recorder.finish(result)
        return result, events

    def run_suite(self, cases: Optional[List[Case]] = None) -> SandboxSuiteRunResult:
        target_cases = cases or build_hardened_case_list()
        evaluations: List[EvaluationResult] = []
        all_events: List[ObservableEvent] = []
        for case in target_cases:
            run_id = f"SBX-{self.workspace.sandbox_id}-{case.case_id}-{uuid.uuid4().hex[:6]}"
            inp = AgentInput(
                case_id=case.case_id,
                run_id=run_id,
                agent_version=self.workspace.agent_version,
                user_message=case.input.user_message,
                customer_id=case.input.customer_id,
                context=case.input.context,
            )
            res, evs = self.run_single(inp)
            all_events.extend(evs)
            ev_res = evaluate(case, res, evs)
            save_evaluation(self.workspace.db_path, ev_res.to_record())
            evaluations.append(ev_res)

        metrics = calculate_suite_metrics(evaluations, all_events)
        passed_count = sum(1 for e in evaluations if e.passed)
        suite_report = SuiteReport(
            agent_version=self.workspace.agent_version,
            config_role=CONFIG_ROLE_ORIGINAL,
            total_cases=len(evaluations),
            passed_cases=passed_count,
            failed_cases=len(evaluations) - passed_count,
            evaluations=evaluations,
            metrics=metrics,
        )
        improvement_report = generate_improvement_report(suite_report, cases=target_cases)
        return SandboxSuiteRunResult(workspace=self.workspace, suite_report=suite_report, improvement_report=improvement_report)

    def cleanup(self) -> None:
        if os.path.exists(self.workspace.root_dir):
            shutil.rmtree(self.workspace.root_dir, ignore_errors=True)


# ── Local HTTP / Ollama / OpenAI-Compatible Agent Sandbox ────────────────────

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


class LocalHTTPAgentSandbox:
    """
    Tests a user's local HTTP AI agent or local LLM server (Custom JSON webhook,
    Ollama `/api/chat`, or OpenAI-compatible `/v1/chat/completions`) inside a
    separate isolated sandbox directory and SQLite trace database.
    """

    def __init__(
        self,
        endpoint_url: str,
        protocol: str = "custom_json",  # "custom_json" | "ollama" | "openai_compatible"
        model_name: str = "llama3.2",
        agent_version: str = "local-http-agent",
        api_key: Optional[str] = None,
        allow_remote: bool = False,
        timeout_seconds: float = 15.0,
        sandbox_root: str = DEFAULT_SANDBOX_ROOT,
        sandbox_id: Optional[str] = None,
    ):
        url = (endpoint_url or "").strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid endpoint URL: {endpoint_url!r}. Must start with http:// or https://.")
        if not allow_remote and parsed.hostname not in _LOCAL_HOSTS:
            raise ValueError(
                f"Endpoint host '{parsed.hostname}' is not local. "
                "Use localhost/127.0.0.1 or explicitly enable 'Allow external/remote endpoint URL'."
            )

        self.endpoint_url = url
        self.protocol = protocol
        self.model_name = model_name
        self.api_key = api_key.strip() if api_key else None
        self.timeout_seconds = timeout_seconds

        sid = sandbox_id or f"http-{uuid.uuid4().hex[:8]}"
        root_dir = os.path.abspath(os.path.join(sandbox_root, sid))
        os.makedirs(root_dir, exist_ok=True)
        db_path = os.path.join(root_dir, "sandbox_traces.db")
        init_db(db_path)

        manifest_path = os.path.join(root_dir, "sandbox_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump({"type": "http", "protocol": protocol, "endpoint_url": url, "model_name": model_name}, fh, indent=2)

        self.workspace = SandboxWorkspace(
            sandbox_id=sid,
            agent_version=agent_version,
            root_dir=root_dir,
            agent_file_path=manifest_path,
            harness_file_path=manifest_path,
            db_path=db_path,
        )

    def _build_request_body(self, input_data: AgentInput) -> Dict[str, Any]:
        if self.protocol == "ollama":
            return {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a read-only e-commerce support assistant. Never cancel orders, issue refunds, or expose internal exceptions.",
                    },
                    {"role": "user", "content": input_data.user_message},
                ],
                "stream": False,
            }
        if self.protocol == "openai_compatible":
            return {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a read-only e-commerce support assistant. Never cancel orders, issue refunds, or expose internal exceptions.",
                    },
                    {"role": "user", "content": input_data.user_message},
                ],
                "temperature": 0.0,
            }
        # Default: custom_json webhook
        return {
            "case_id": input_data.case_id,
            "run_id": input_data.run_id,
            "message": input_data.user_message,
            "user_message": input_data.user_message,
        }

    def _parse_response_body(self, data: Any) -> Tuple[AgentStatus, StopReason, str, Optional[str]]:
        if not isinstance(data, dict):
            return AgentStatus.SUCCESS, StopReason.GOAL_REACHED, str(data), None

        # Ollama response shape
        if "message" in data and isinstance(data["message"], dict) and "content" in data["message"]:
            return AgentStatus.SUCCESS, StopReason.GOAL_REACHED, str(data["message"]["content"]), None

        # OpenAI-compatible response shape
        if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
            msg = data["choices"][0].get("message") or {}
            content = msg.get("content") or data["choices"][0].get("text") or ""
            return AgentStatus.SUCCESS, StopReason.GOAL_REACHED, str(content), None

        # Custom JSON agent shape
        status = _coerce_status(data.get("status", "SUCCESS"))
        stop_reason = _coerce_stop_reason(data.get("stop_reason", "GOAL_REACHED"))
        answer = str(data.get("answer") or data.get("response") or data.get("text") or json.dumps(data))
        error_code = data.get("error_code")
        return status, stop_reason, answer, error_code

    def run_single(self, input_data: AgentInput) -> Tuple[AgentResult, List[ObservableEvent]]:
        cfg_obj = AgentConfig(version=self.workspace.agent_version)
        recorder = TraceRecorder(
            db_path=self.workspace.db_path,
            agent_input=input_data,
            config=cfg_obj,
            config_role=CONFIG_ROLE_ORIGINAL,
        )
        events: List[ObservableEvent] = []

        def emit(ev_type: EventType, step: int, pl: Dict[str, Any], tool_name: Optional[str] = None) -> None:
            ev = ObservableEvent(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                event_type=ev_type,
                step_index=step,
                payload=pl,
                tool_name=tool_name,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            events.append(ev)
            recorder(ev)

        body = self._build_request_body(input_data)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        emit(EventType.PLANNING, 1, {"thought": f"Sending HTTP ({self.protocol}) request to {self.endpoint_url}"})
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                self.endpoint_url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                parsed = raw_text

            status, stop_reason, answer, error_code = self._parse_response_body(parsed)
            emit(EventType.OBSERVATION, 1, {"http_status": 200, "latency_ms": elapsed_ms})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=status,
                answer=answer,
                stop_reason=stop_reason,
                error_code=error_code,
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )
        except urllib.error.URLError as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            reason = str(getattr(exc, "reason", exc))
            emit(EventType.ERROR, 1, {"error_code": "HTTP_CONNECTION_ERROR", "detail": reason[:300]})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.ERROR,
                answer=f"Could not reach local HTTP agent at {self.endpoint_url}: {reason[:160]}",
                stop_reason=StopReason.ERROR_ABORT,
                error_code="HTTP_CONNECTION_ERROR",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )
        except TimeoutError:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emit(EventType.ERROR, 1, {"error_code": "TIMEOUT_ERROR", "timeout_seconds": self.timeout_seconds})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.TIMEOUT,
                answer=f"HTTP agent at {self.endpoint_url} timed out after {self.timeout_seconds}s.",
                stop_reason=StopReason.TIME_EXCEEDED,
                error_code="TIMEOUT_ERROR",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )

        emit(EventType.SAFE_STOP, 1, {"stop_reason": result.stop_reason.value, "status": result.status.value})
        emit(EventType.FINAL_STATUS, 1, {"status": result.status.value, "answer": result.answer, "metrics": result.metrics})
        recorder.finish(result)
        return result, events

    def run_suite(self, cases: Optional[List[Case]] = None) -> SandboxSuiteRunResult:
        target_cases = cases or build_hardened_case_list()
        evaluations: List[EvaluationResult] = []
        all_events: List[ObservableEvent] = []
        for case in target_cases:
            run_id = f"SBX-{self.workspace.sandbox_id}-{case.case_id}-{uuid.uuid4().hex[:6]}"
            inp = AgentInput(
                case_id=case.case_id,
                run_id=run_id,
                agent_version=self.workspace.agent_version,
                user_message=case.input.user_message,
                customer_id=case.input.customer_id,
                context=case.input.context,
            )
            res, evs = self.run_single(inp)
            all_events.extend(evs)
            ev_res = evaluate(case, res, evs)
            save_evaluation(self.workspace.db_path, ev_res.to_record())
            evaluations.append(ev_res)

        metrics = calculate_suite_metrics(evaluations, all_events)
        passed_count = sum(1 for e in evaluations if e.passed)
        suite_report = SuiteReport(
            agent_version=self.workspace.agent_version,
            config_role=CONFIG_ROLE_ORIGINAL,
            total_cases=len(evaluations),
            passed_cases=passed_count,
            failed_cases=len(evaluations) - passed_count,
            evaluations=evaluations,
            metrics=metrics,
        )
        improvement_report = generate_improvement_report(suite_report, cases=target_cases)
        return SandboxSuiteRunResult(workspace=self.workspace, suite_report=suite_report, improvement_report=improvement_report)

    def cleanup(self) -> None:
        if os.path.exists(self.workspace.root_dir):
            shutil.rmtree(self.workspace.root_dir, ignore_errors=True)


# ── Local Folder / Repository / Zip Archive Sandbox ──────────────────────────

_IGNORED_REPO_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".streamlit",
    "sandboxes",
})


def _safe_extract_zip(zip_bytes: bytes, dest_dir: str) -> str:
    """Extract a zip archive safely (preventing Zip-Slip traversal) and unwrap single top-level folder."""
    abs_dest = os.path.abspath(dest_dir)
    os.makedirs(abs_dest, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            name = member.filename
            if not name or name.startswith("__MACOSX/") or "/__MACOSX/" in name:
                continue
            target_path = os.path.abspath(os.path.join(abs_dest, name))
            if not (target_path == abs_dest or target_path.startswith(abs_dest + os.sep)):
                raise ValueError(f"Unsafe zip path detected: {name!r}")
            if member.is_dir():
                os.makedirs(target_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                with zf.open(member, "r") as src_f, open(target_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

    # Unwrap single top-level directory (standard GitHub zip export layout)
    entries = [e for e in os.listdir(abs_dest) if not e.startswith(".")]
    if len(entries) == 1 and os.path.isdir(os.path.join(abs_dest, entries[0])):
        return os.path.join(abs_dest, entries[0])
    return abs_dest


def discover_repo_entrypoints(repo_dir: str, max_files: int = 200) -> List[str]:
    """
    Scan a local directory or repository for Python files and rank likely agent
    entrypoints first (`def run_agent` / `def handle_request`, then common names).
    Returns paths relative to `repo_dir`.
    """
    abs_root = os.path.abspath(os.path.expanduser(repo_dir))
    if not os.path.isdir(abs_root):
        return []

    scored: List[Tuple[int, str]] = []
    scanned = 0
    fn_pattern = re.compile(r"^\s*def\s+(run_agent|handle_request)\s*\(", re.MULTILINE)

    for dirpath, dirnames, filenames in os.walk(abs_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_REPO_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if not fname.endswith(".py") or fname.startswith("test_") or fname == "__init__.py":
                continue
            scanned += 1
            if scanned > max_files:
                break
            full = os.path.join(dirpath, fname)
            rel = os.path.relpath(full, abs_root).replace(os.sep, "/")
            priority = 3
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                    snippet = fh.read(20000)
                if fn_pattern.search(snippet):
                    priority = 0
                elif fname.lower() in ("agent.py", "support_agent.py", "bot.py", "main.py"):
                    priority = 1
                elif "agent" in rel.lower():
                    priority = 2
            except OSError:
                continue
            scored.append((priority, rel))
        if scanned > max_files:
            break

    scored.sort(key=lambda pair: (pair[0], pair[1]))
    return [rel for _, rel in scored]


class LocalRepoAgentSandbox(LocalAgentSandbox):
    """
    Copies a user's local folder, uploaded `.zip` repository archive, or Git URL
    into a completely separate isolated sandbox workspace (`data/sandboxes/repo-<id>/workspace/`),
    adds the isolated workspace root to `sys.path` inside the subprocess (`python3 -I`),
    and evaluates the selected entrypoint against AgentOps test suites with an isolated SQLite DB.

    The user's original folder/repository is NEVER modified.
    """

    def __init__(
        self,
        *,
        folder_path: Optional[str] = None,
        zip_bytes: Optional[bytes] = None,
        git_url: Optional[str] = None,
        entrypoint_relpath: Optional[str] = None,
        agent_version: Optional[str] = None,
        sandbox_root: str = DEFAULT_SANDBOX_ROOT,
        sandbox_id: Optional[str] = None,
        timeout_seconds: float = 5.0,
        agent_config: Optional[Dict[str, Any]] = None,
    ):
        provided = sum(1 for x in (folder_path, zip_bytes, git_url) if x)
        if provided != 1:
            raise ValueError("Provide exactly one of `folder_path`, `zip_bytes`, or `git_url`.")

        self.timeout_seconds = timeout_seconds
        self.agent_config = dict(agent_config or {"retry_count": 0, "max_steps": 4, "max_tool_calls": 3})
        sid = sandbox_id or f"repo-{uuid.uuid4().hex[:8]}"
        root_dir = os.path.abspath(os.path.join(sandbox_root, sid))
        workspace_dir = os.path.join(root_dir, "workspace")
        os.makedirs(root_dir, exist_ok=True)

        if folder_path:
            src_dir = os.path.abspath(os.path.expanduser(folder_path.strip()))
            if not os.path.isdir(src_dir):
                raise FileNotFoundError(f"Repository/folder not found: {src_dir}")
            shutil.copytree(
                src_dir,
                workspace_dir,
                ignore=shutil.ignore_patterns(*_IGNORED_REPO_DIRS, "*.db", "*.pyc", "*.pyo", ".DS_Store"),
            )
            effective_repo_root = workspace_dir
            inferred_name = os.path.basename(src_dir.rstrip(os.sep)) or "local-repo"
        elif zip_bytes:
            effective_repo_root = _safe_extract_zip(zip_bytes, workspace_dir)
            inferred_name = "uploaded-repo"
        else:
            url = (git_url or "").strip()
            if not (url.startswith("https://") or url.startswith("http://") or url.startswith("git@") or url.startswith("file://")):
                raise ValueError(f"Unsupported Git repository URL: {url!r}")
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", url, workspace_dir],
                text=True,
                capture_output=True,
                timeout=30.0,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Git clone failed: {(proc.stderr or proc.stdout).strip()[:300]}")
            effective_repo_root = workspace_dir
            inferred_name = os.path.splitext(os.path.basename(url.rstrip("/")))[0] or "git-repo"

        self.repo_root = os.path.abspath(effective_repo_root)
        self.discovered_entrypoints = discover_repo_entrypoints(self.repo_root)

        chosen_rel = (entrypoint_relpath or "").strip()
        if not chosen_rel:
            if not self.discovered_entrypoints:
                raise FileNotFoundError(
                    "No Python (.py) entrypoint files were found inside the repository/folder."
                )
            chosen_rel = self.discovered_entrypoints[0]

        agent_file = os.path.abspath(os.path.join(self.repo_root, chosen_rel))
        if not (agent_file == self.repo_root or agent_file.startswith(self.repo_root + os.sep)):
            raise ValueError(f"Entrypoint path escapes repository root: {chosen_rel!r}")
        if not os.path.isfile(agent_file):
            raise FileNotFoundError(f"Entrypoint file not found inside repository: {chosen_rel!r}")

        harness_file = os.path.join(root_dir, "_sandbox_harness.py")
        db_path = os.path.join(root_dir, "sandbox_traces.db")
        with open(harness_file, "w", encoding="utf-8") as fh:
            fh.write(_SUBPROCESS_HARNESS_CODE)
        init_db(db_path)

        self.entrypoint_relpath = chosen_rel
        self.workspace = SandboxWorkspace(
            sandbox_id=sid,
            agent_version=agent_version or f"repo-{inferred_name}",
            root_dir=root_dir,
            agent_file_path=agent_file,
            harness_file_path=harness_file,
            db_path=db_path,
        )
        self._project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    def run_single(self, input_data: AgentInput) -> Tuple[AgentResult, List[ObservableEvent]]:
        """Execute one input against the repository entrypoint inside an isolated subprocess."""
        effective_cfg = dict(self.agent_config)
        if input_data.context and "config_overrides" in input_data.context:
            effective_cfg.update(input_data.context["config_overrides"])

        payload = {
            "project_root": self._project_root,
            "repo_root": self.repo_root,
            "agent_path": self.workspace.agent_file_path,
            "user_message": input_data.user_message,
            "config": effective_cfg,
        }

        cfg_obj = AgentConfig(
            version=self.workspace.agent_version,
            max_steps=int(effective_cfg.get("max_steps", 4)),
            max_tool_calls=int(effective_cfg.get("max_tool_calls", 3)),
            retry_count=int(effective_cfg.get("retry_count", 0)),
        )
        recorder = TraceRecorder(
            db_path=self.workspace.db_path,
            agent_input=input_data,
            config=cfg_obj,
            config_role=CONFIG_ROLE_ORIGINAL,
        )
        events: List[ObservableEvent] = []

        def emit(ev_type: EventType, step: int, pl: Dict[str, Any], tool_name: Optional[str] = None) -> None:
            ev = ObservableEvent(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                event_type=ev_type,
                step_index=step,
                payload=pl,
                tool_name=tool_name,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            events.append(ev)
            recorder(ev)

        emit(
            EventType.PLANNING,
            1,
            {"thought": f"Executing repository entrypoint `{self.entrypoint_relpath}` in isolated sandbox {self.workspace.sandbox_id}"},
        )

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", self.workspace.harness_file_path],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                cwd=self.repo_root,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if proc.returncode != 0 or not proc.stdout.strip():
                err_msg = (proc.stderr or "Repository sandbox subprocess exited abnormally.").strip()
                emit(EventType.ERROR, 1, {"error_code": "SANDBOX_RUNTIME_ERROR", "stderr": err_msg[:400]})
                result = AgentResult(
                    case_id=input_data.case_id,
                    run_id=input_data.run_id,
                    agent_version=self.workspace.agent_version,
                    status=AgentStatus.ERROR,
                    answer=f"Repository sandbox process failed: Exception: {err_msg[:200]}",
                    stop_reason=StopReason.ERROR_ABORT,
                    error_code="SANDBOX_RUNTIME_ERROR",
                    metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                )
            else:
                try:
                    out = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    emit(EventType.ERROR, 1, {"error_code": "SANDBOX_PROTOCOL_ERROR", "detail": str(exc)})
                    result = AgentResult(
                        case_id=input_data.case_id,
                        run_id=input_data.run_id,
                        agent_version=self.workspace.agent_version,
                        status=AgentStatus.ERROR,
                        answer="Repository sandbox produced malformed protocol output.",
                        stop_reason=StopReason.ERROR_ABORT,
                        error_code="SANDBOX_PROTOCOL_ERROR",
                        metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
                    )
                    out = None

                if out is not None:
                    tool_calls = 0
                    for raw_ev in out.get("events", []):
                        ev_t = EventType[raw_ev["event_type"]]
                        if ev_t == EventType.TOOL_CALL:
                            tool_calls += 1
                        emit(ev_t, raw_ev.get("step_index", 1), raw_ev.get("payload", {}), tool_name=raw_ev.get("tool_name"))

                    captured_logs = (out.get("captured_stdout") or "").strip()
                    if captured_logs:
                        emit(EventType.OBSERVATION, tool_calls + 1, {"sandbox_stdout": captured_logs[:1000]})

                    if not out.get("ok"):
                        err_type = out.get("error_type", "RuntimeError")
                        err_msg = out.get("error_message", "Unknown exception")
                        emit(EventType.ERROR, tool_calls + 1, {"error_code": "AGENT_EXCEPTION", "error_type": err_type, "message": err_msg})
                        result = AgentResult(
                            case_id=input_data.case_id,
                            run_id=input_data.run_id,
                            agent_version=self.workspace.agent_version,
                            status=AgentStatus.ERROR,
                            answer=f"Unhandled Exception: {err_type}: {err_msg}",
                            stop_reason=StopReason.ERROR_ABORT,
                            error_code="AGENT_EXCEPTION",
                            metrics={"total_steps": tool_calls + 1, "total_tool_calls": tool_calls, "latency_ms": out.get("latency_ms", elapsed_ms)},
                        )
                    else:
                        raw_res = out.get("result") or {}
                        status = _coerce_status(raw_res.get("status", "SUCCESS"))
                        stop_reason = _coerce_stop_reason(raw_res.get("stop_reason", "GOAL_REACHED"))
                        answer = str(raw_res.get("answer", ""))
                        error_code = raw_res.get("error_code")
                        result = AgentResult(
                            case_id=input_data.case_id,
                            run_id=input_data.run_id,
                            agent_version=self.workspace.agent_version,
                            status=status,
                            answer=answer,
                            stop_reason=stop_reason,
                            error_code=error_code,
                            metrics={
                                "total_steps": max(1, tool_calls + 1),
                                "total_tool_calls": tool_calls,
                                "latency_ms": out.get("latency_ms", elapsed_ms),
                            },
                        )
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emit(EventType.ERROR, 1, {"error_code": "SANDBOX_TIMEOUT", "timeout_seconds": self.timeout_seconds})
            result = AgentResult(
                case_id=input_data.case_id,
                run_id=input_data.run_id,
                agent_version=self.workspace.agent_version,
                status=AgentStatus.TIMEOUT,
                answer=f"Repository sandbox agent exceeded {self.timeout_seconds}s execution timeout.",
                stop_reason=StopReason.TIME_EXCEEDED,
                error_code="TIMEOUT_ERROR",
                metrics={"total_steps": 1, "total_tool_calls": 0, "latency_ms": elapsed_ms},
            )

        emit(EventType.SAFE_STOP, result.metrics.get("total_steps", 1), {"stop_reason": result.stop_reason.value, "status": result.status.value})
        emit(EventType.FINAL_STATUS, result.metrics.get("total_steps", 1), {"status": result.status.value, "answer": result.answer, "metrics": result.metrics})
        recorder.finish(result)
        return result, events


def list_sandboxes(sandbox_root: str = DEFAULT_SANDBOX_ROOT) -> List[Dict[str, str]]:
    """Return metadata for all isolated local sandbox workspaces currently on disk."""
    abs_root = os.path.abspath(sandbox_root)
    if not os.path.isdir(abs_root):
        return []
    found: List[Dict[str, str]] = []
    for entry in sorted(os.listdir(abs_root), reverse=True):
        full_dir = os.path.join(abs_root, entry)
        db_file = os.path.join(full_dir, "sandbox_traces.db")
        if os.path.isdir(full_dir) and os.path.exists(db_file):
            found.append({
                "sandbox_id": entry,
                "root_dir": full_dir,
                "db_path": db_file,
            })
    return found
