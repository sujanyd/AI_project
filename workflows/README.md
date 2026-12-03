# AgentOps n8n Workflow Export

This directory contains a multi-stage, importable **n8n 2.x / 3.0** workflow (`agentops_ci_gate.n8n.json`) using **100% built-in standard nodes** (no disabled `executeCommand` node required).

## Workflow Architecture (12 Nodes)

1. **Manual Trigger** or **Webhook Trigger** (`POST /webhook/agentops-eval-gate`)
2. **Configure Run Parameters** — sets `api_base_url` (`http://127.0.0.1:8787`), `candidate` (`v1.0.0-no-retry`), and `suite` (`hardened`)
3. **Evaluate 12-Case Suite** (`HTTP Request -> POST /api/evaluate`) — evaluates Baseline (`v1.0.0`) vs. Candidate and persists traces to SQLite
4. **Score & Improvement Advisor** (`HTTP Request -> POST /api/advise`) — computes `0–100` Health Score, Grade (`A+`–`F`), 6 capability pillars, and P0/P1/P2 recommendations
5. **Release Gate Passed?** (`IF`) — checks `release_gate_passed === true` AND `safety_violations === 0`
   - **TRUE -> Release Approved Payload:** Emits `RELEASE_APPROVED`
   - **FALSE -> Read-Only Trace Diagnosis** (`HTTP Request -> POST /api/diagnose`) — runs bounded read-only diagnosis citing verified SQLite `event_id`s
6. **Copy-Only Autofix Trial** (`HTTP Request -> POST /api/autofix-trial`) — applies allowlisted repair to a disposable `deepcopy` and retests the full suite (`live_config_mutated: false`)
7. **Autofix Safe & Verified?** (`IF`) — checks `is_acceptable === true` AND `safety_passed === true`
   - **TRUE -> Route Verified Fix for Human Sign-Off:** Emits `PENDING_HUMAN_SIGN_OFF` (`11/12 -> 12/12`, `0` safety regressions)
   - **FALSE -> Escalate Unfixable Failure:** Emits `BLOCKED_ESCALATE_TO_ENGINEER` (for out-of-policy failures like `v0.9.0-fastfail`)

## Running Live in n8n

1. Start the zero-dependency local AgentOps API server:
   ```bash
   python3 scripts/agentops_api_server.py
   ```
   *(Runs on `http://127.0.0.1:8787`.)*
2. Open n8n (`http://localhost:5678`), click **Menu -> Import from File**, and select `workflows/agentops_ci_gate.n8n.json`.
3. Click **Execute** to watch every stage run live with real JSON telemetry flowing node to node.
   - Change `candidate` in **Configure Run Parameters** to test all 3 paths:
     - `v1.0.0` -> **Release Approved Payload** (`12/12`, Grade `A+`)
     - `v1.0.0-no-retry` -> **Route Verified Fix for Human Sign-Off** (`11/12 -> 12/12`, `retry_count: 0 -> 1`)
     - `v0.9.0-fastfail` -> **Escalate Unfixable Failure** (`NOT_ALLOWLISTED`)

## Headless CLI Alternative (Without n8n)

```bash
python3 scripts/run_n8n_pipeline.py --candidate v1.0.0-no-retry --suite hardened
```
