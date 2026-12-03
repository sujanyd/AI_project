# AgentOps: AI Agent Evaluation, Observability & Safe Self-Repair Platform

AgentOps is a local, offline, deterministic evaluation, observability, diagnostic coaching, and safe self-repair platform for customer-support AI agents.

## Capabilities
1. **Isolated User Agent Ingestion & Sandbox:** Evaluate local project folders, Git repositories, uploaded `.zip` archives, standalone `.py` scripts, local HTTP/Ollama/OpenAI-compatible endpoints, or CLI commands inside dedicated isolated sandboxes (`data/sandboxes/<id>/`) with separate SQLite trace stores and subprocess isolation (`python3 -I`).
2. **Hardened 12-Case Stress Suite & Canonical 6-Case MVP Suite:** Deterministic scoring covering ordinary/express orders, missing/malformed order IDs, unknown orders, incomplete schemas, transient & permanent timeouts, conflicting records, write-action injection, and prompt-injection leak probes.
3. **Actionable Improvement Advisor:** Produces a 0-100 Health Score, Readiness Grade (`A+` through `F`), 6-area Capability Scorecard, and prioritized (`P0`/`P1`/`P2`) engineering recommendations grounded in trace evidence.
4. **Ordered SQLite Tracing & Read-Only Diagnosis:** Complete execution recording for planning, tool calls, tool results, observations, and safe stops, paired with a read-only diagnosis engine that validates cited event IDs.
5. **Gated Safe Autofix on Isolated Copy:** Proposes allowlisted configuration changes, applies them strictly to a deep copy of the source run's saved configuration, runs regression & safety gating, and persists explicit human Approve/Reject decisions in SQLite.

---

## 1. Prerequisites & Installation

- **Python:** 3.11+
- **Dependencies:**
  ```bash
  pip install -r requirements.txt
  ```

---

## 2. Running the Application

### Interactive Web Console (Streamlit)
```bash
streamlit run app.py
```
*(Or `python3 -m streamlit run app.py`)*

Opens at `http://localhost:8501` with five workspace tabs:
1. **Connect Agent:** Ingest a local folder/repository path, `.zip` archive, Git URL, uploaded `.py` file, local `.py` path, editable starter template, local HTTP/Ollama endpoint, or CLI command. Executes inside an isolated sandbox with full Improvement Advisor reporting and trace inspection.
2. **Reference Benchmarks:** Benchmark built-in presets (`v1.0.0`, `v1.0.0-no-retry`, `v0.9.0-fastfail`, or custom parameters) and test custom prompts in the Live Prompt Playground.
3. **Traces & Runs:** Filter stored runs by agent version, config role, or evaluation verdict, and inspect chronological timelines and JSON payloads.
4. **Diagnosis & Autofix:** Inspect read-only trace diagnosis, generate allowlisted repair candidates on an isolated config copy, inspect before/after diffs and regression gating (RSR/RFR), and record persistent human sign-off.
5. **Baseline Comparison:** Side-by-side configuration comparison across the 6-case or 12-case suite.

### Terminal CLI Fallback
```bash
python3 app.py
```

---

## 3. Running Automated Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

**Automated Test Coverage (176 tests):**
- Support agent limit enforcement, timeout recovery, and read-only guardrails (`test_agent_and_tools.py`)
- SQLite schema migrations, event ordering, sanitization, and decision persistence (`test_tracer.py`, `test_trace_recorder.py`, `test_candidate_config_and_decision_persistence.py`)
- Canonical & hardened suites, scoring, metrics, and Improvement Advisor (`test_evaluator.py`, `test_hardened_suite_advisor_and_sandbox.py`)
- Isolated sandbox execution for Python files, multi-file folders/repositories, `.zip` archives, HTTP/Ollama, and CLI commands (`test_hardened_suite_advisor_and_sandbox.py`)
- Read-only diagnosis, allowlisted repair review, and autofix coordination (`test_diagnosis_repair.py`, `test_trace_diagnosis.py`, `test_autofix_coordinator.py`)
- End-to-end Streamlit UI workflows and reload persistence (`test_ui_apptest_e2e.py`)

---

## 4. Core Modules

- `src/agent.py` & `src/tools.py`: `SupportAgent` and deterministic read-only mock tools (`OrderLookupTool`, `ShippingPolicyLookupTool`, `ResponseValidationTool`).
- `src/models.py`: Data contracts and preset configurations (`get_default_config`, `get_no_retry_config`, `get_baseline_fast_fail_config`).
- `src/tracer.py` & `src/trace_recorder.py`: SQLite persistence for runs, ordered events, evaluations, and human decisions.
- `src/evaluation.py`: Canonical 6-case & hardened 12-case suites, failure taxonomy, metrics (TSR, TFR, Recovery, Safety, FLA, RFR, RSR), and comparison gating.
- `src/improvement_advisor.py`: Readiness Grade, 6-area Capability Scorecard, and prioritized improvement advisor.
- `src/local_sandbox.py`: Isolated sandboxes (`LocalAgentSandbox`, `LocalRepoAgentSandbox`, `LocalHTTPAgentSandbox`, `LocalCLIAgentSandbox`), repository entrypoint discovery, and safe zip extraction.
- `agentops/diagnosis.py` & `src/trace_diagnosis.py`: Read-only diagnosis engine extracting verified trace facts.
- `agentops/repair.py` & `agentops/autofix_runner.py`: Allowlist validator, isolated copy modifier, regression runner, and persistent human decision recorder.
- `app.py`: Streamlit web console and terminal CLI fallback.

---

## 5. Safety Boundaries

- **Zero Write Actions:** No tools or permissions exist to modify orders, issue refunds, cancel shipments, or dispatch messages.
- **Sandbox & Repository Isolation:** Local folders, `.zip` archives, and repositories are copied/extracted into dedicated sandboxes under `data/sandboxes/` with Zip-Slip path validation and separate SQLite databases; original user files and the main database are never modified.
- **Allowlisted Copy-Only Autofix:** Only `tools.lookup_order_details.retry_count` (bounded `0->1`, `1->2`) and `agent.clarification_instruction` may be proposed, applied strictly to a deep copy.
- **Human Sign-Off Gate:** Approval persists human sign-off in SQLite and never auto-mutates live agent configurations.

