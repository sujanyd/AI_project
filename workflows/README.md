# AgentOps n8n Workflow Export

This directory contains an importable **n8n** workflow (`agentops_ci_gate.n8n.json`) that orchestrates the offline AgentOps evaluation, read-only diagnosis, and copy-only autofix pipeline.

## Workflow Flow

1. **Manual Trigger** or **Webhook Trigger** (`POST /webhook/agentops-eval-gate`)
2. **Configure Run Parameters** (`candidate`, `suite`, `project_dir`)
3. **Run AgentOps Pipeline** — executes `python3 scripts/run_n8n_pipeline.py --candidate <candidate> --suite <suite>`
4. **Parse Telemetry & Gate Report** — parses the structured JSON report
5. **Release Gate Passed?** (`IF` node) — checks `release_gate_passed == true` and `safety_violations == 0`
   - **True -> Release Approved Payload:** Emits `RELEASE_APPROVED` with health score, grade, and pass counts.
   - **False -> Block Release & Route to Human Sign-Off:** Emits `BLOCKED_HUMAN_APPROVAL_REQUIRED` with read-only diagnosis (`likely_cause`, `cited_evidence_event_ids`) and the isolated copy-only autofix trial diff. Live agent settings are never mutated automatically.

## Importing Into n8n

1. Start local n8n (`npx n8n`).
2. Open the n8n editor, click the menu -> **Import from File**, and select `workflows/agentops_ci_gate.n8n.json`.
3. Update `project_dir` in **Configure Run Parameters** to your local checkout path (or pass it in the webhook JSON body).
4. Click **Execute Workflow** to run the full offline gate.

## Testing the CLI Bridge Directly (Without n8n)

```bash
# Default: evaluates v1.0.0-no-retry against 12-case hardened suite, diagnoses failure, and runs copy-only autofix trial
python3 scripts/run_n8n_pipeline.py --candidate v1.0.0-no-retry --suite hardened

# Evaluate passing baseline (triggers Release Approved branch)
python3 scripts/run_n8n_pipeline.py --candidate v1.0.0 --suite hardened
```
