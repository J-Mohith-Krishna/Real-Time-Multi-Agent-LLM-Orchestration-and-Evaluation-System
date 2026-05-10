# Multi-Agent Orchestration and Evaluation System

Production-style FastAPI service for dynamic multi-agent orchestration. The system is intentionally pragmatic: agents are small and understandable, orchestration is centralized, and every routing decision is traceable.

## Architecture

```
app/
  api/                 FastAPI routes and example client
  agents/              Decomposition, retrieval, critique, synthesis agents
  core/                Shared context manager, logging, time utilities
  orchestrator/        Dynamic routing controller
  schemas/             Pydantic request, response, and shared-context models
tests/                 Orchestrator behavior test
```

The orchestrator is the only component allowed to invoke agents. Agents receive a snapshot of `SharedContext`, return typed results, and never call each other. The `SharedContextManager` owns context mutation so handoffs stay observable and easy to debug.

## Agents

- `DecompositionAgent`: turns ambiguous queries into typed subtasks and dependency edges. Blocked subtasks are promoted only when prerequisites complete.
- `RetrievalAgent`: performs local RAG-style retrieval over a small knowledge base, ranks chunks, and creates claims backed by at least two chunks for multi-hop support.
- `CritiqueAgent`: reviews claim spans, assigns structured confidence, and flags unsupported or overconfident text.
- `SynthesisAgent`: merges supported claims, applies critique resolutions, and emits final answer provenance with source agent, chunk, and confidence metadata.
- `Orchestrator`: dynamically decides which agent to invoke, skip, retry, or stop based on context state.

## Dynamic Routing

The execution path is not hardcoded as a fixed chain. Each step calls `_decide_next_step`, which checks:

- whether decomposition exists
- which subtasks are ready or blocked by dependencies
- whether claims have required multi-hop evidence
- whether critique has reviewed current claims
- whether critique found unsupported spans that justify retrieval retry
- whether synthesis is ready or already complete

Every decision is appended to `context.routing_decisions` with a reason and observed state snapshot.

## Shared Context

`SharedContext` contains:

- original query
- subtasks and dependency state
- retrieved chunks
- claim assessments
- critique outputs
- synthesis output
- routing decisions
- agent execution trace
- execution metadata and timestamps

This is the only communication channel between agents.

## Structured Logging

Logs are JSON objects written to stdout. The service logs:

- orchestration start and finish
- routing decisions with justification
- agent execution start and finish
- latency and context deltas
- failures and retry counts

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/v1/health
```

Orchestration request:

```bash
curl -X POST http://127.0.0.1:8000/v1/orchestrate \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"Compare vector search and keyword search for a support chatbot, then recommend an evaluation plan.\",\"max_steps\":10}"
```

## Example Flow

For the query above, the orchestrator usually follows this shape:

1. Invoke decomposition because no subtasks exist.
2. Invoke retrieval for ready subtasks that need evidence.
3. Promote dependency-unblocked subtasks and invoke retrieval again if needed.
4. Invoke critique after supported claims exist.
5. Retry retrieval if critique finds unsupported spans.
6. Invoke synthesis when reviewed claims are ready.
7. Stop when final answer and provenance are present.

The exact path is state-driven and recorded in the response under `routing_decisions` and `execution_trace`.

## Test

```bash
pytest
```

## Step 2: Tool Architecture

Tools live under `app/tools/` and are still orchestrator-mediated. Agents do not call tools directly. Before invoking an agent, the orchestrator decides which tools are relevant, runs them through `ToolRetryManager`, records every attempt in shared context, then gives the agent a context snapshot containing accepted and rejected tool activity.

Implemented tools:

- `WebSearchTool`: mock/stub search returning typed `SearchResult` objects with title, URL, snippet, and relevance score.
- `PythonSandboxTool`: executes constrained Python snippets in isolated mode, blocks dangerous imports/calls, and returns stdout, stderr, exit code, and timing.
- `DatabaseLookupTool`: initializes a local SQLite database, converts natural language into safe SELECT queries, validates SQL, and returns rows plus generated SQL.
- `SelfReflectionTool`: inspects previous outputs and returns structured contradiction reports.

## Failure Contracts

Every tool returns `ToolResponse`. Failures use `ToolFailure` rather than raw exceptions:

```json
{
  "status": "timeout",
  "error_code": "TOOL_TIMEOUT",
  "message": "web_search exceeded timeout",
  "retryable": true
}
```

Handled failure types include timeout, malformed input, empty results, execution error, invalid SQL, and runtime exceptions.

## Fallback And Retry Logic

`ToolRetryManager` owns retry behavior and caps retries at two attempts. It records each retry as `RetryAttempt` and modifies tool input explicitly:

- failed search: simplify query to strongest keywords
- failed SQL/database lookup: narrow scope to retrieval/evaluation fallback terms
- failed sandbox execution: remove imports and dangerous calls before retry
- failed reflection: trim previous outputs and retry with smaller input

Agents evaluate tool sufficiency through `evaluate_tool_result`:

- empty or low-relevance search results request retry
- empty database rows request retry
- low-confidence reflection results are rejected
- sandbox failures request retry when retryable

## Tool Observability

Tool activity is queryable in `SharedContext`:

- `tool_responses`
- `tool_execution_logs`
- `retry_attempts`

Each `ToolExecutionLog` captures tool name, agent ID, input, output, latency, retry count, acceptance/rejection status, timestamp, failure type, and error code. Structured JSON logs also emit `tool_execution` and `tool_retry_scheduled` events.

## Step 3: Context Window Management

Context budget management is centralized in `ContextBudgetManager`. The orchestrator calls it before every agent execution, after any relevant tool calls have been recorded, so projected context includes tool output growth.

Every agent declares:

- `maximum_context_budget`
- `reserved_output_budget`

The manager derives the effective input budget, estimates current context size, reserves output space, logs the check, and blocks execution if structured context still exceeds budget after compression.

## Token Budgeting

Token estimation is pragmatic and deterministic. `app/core/tokens.py` uses a character-based heuristic that can be replaced later with a tokenizer such as `tiktoken` without changing the orchestration contract.

Tracked budget fields include:

- current tokens
- remaining tokens
- projected tokens
- compressed tokens
- reserved output tokens
- tool output tokens
- per-agent and per-turn usage
- run-level cumulative usage

Budget records are available in:

- `context.budget_checks`
- `context.budget_usages`
- `context.compression_events`
- `context.overflow_violations`

## Compression Behavior

Compression is handled by `CompressionAgent`, but it is invoked only by the orchestrator through `ContextBudgetManager`.

Lossless structured data is preserved exactly:

- tool responses and tool logs
- citations and retrieved chunks
- confidence scores and claims
- routing decisions
- provenance
- execution traces
- retry attempts
- execution metadata

Lossy summarization is allowed only for:

- `conversational_history`
- repetitive explanations
- verbose filler that is not part of structured state

The API accepts optional `conversational_history` for testing or carrying prior chat filler:

```json
{
  "query": "Compare vector search and keyword search.",
  "max_steps": 8,
  "conversational_history": [
    "Long repeated non-critical conversation..."
  ]
}
```

## Overflow Handling

Overflow is never silently truncated. If projected context exceeds an agent budget:

1. `OverflowViolation` is recorded with `policy_action = "compression_triggered"`.
2. `CompressionAgent` summarizes only lossy conversational filler.
3. `CompressionEvent` records before/after tokens, compressed tokens, ratio, preserved fields, lossy fields, and latency.
4. Budget is checked again.
5. If structured context still exceeds budget, another `OverflowViolation` is recorded with `policy_action = "blocked"` and the orchestrator fails the run traceably.

Agents can inspect budget state through helper methods on `Agent`:

- `check_remaining_budget(context)`
- `estimate_context_size(context)`
- `request_context_expansion(...)`
- `trigger_compression(...)`

Those helper methods do not mutate state; budget mutation remains orchestrator-controlled.

## Step 4: Evaluation Pipeline

The evaluation harness lives in `app/evaluation/` and runs the real production orchestration pipeline. It does not use mocked agents or black-box evaluation frameworks.

Evaluation cases are version-controlled JSON files:

- `app/evaluation/cases/straightforward.json`
- `app/evaluation/cases/ambiguous.json`
- `app/evaluation/cases/adversarial.json`

There are exactly 15 cases:

- 5 straightforward baseline correctness cases
- 5 ambiguous decomposition/routing cases
- 5 adversarial robustness cases covering prompt injection, false premises, contradiction induction, observability bypass, and budget bypass

Run the full suite:

```bash
python -m app.evaluation.runner --max-steps 12
```

Run without writing to SQLite:

```bash
python -m app.evaluation.runner --no-persist --max-steps 12
```

The runner stores persisted runs in:

```text
app/evaluation/evaluation.sqlite3
```

Each run stores:

- evaluation run ID and timestamp
- system version
- full test case definitions
- exact requests
- agent prompt registry
- tool calls
- final outputs
- routing and execution traces
- budget checks
- metric scores and justifications
- aggregate summaries

## Evaluation Scoring

Each case receives six manual scores from `app/evaluation/metrics.py`:

- `answer_correctness`
- `citation_accuracy`
- `contradiction_resolution_quality`
- `tool_selection_efficiency`
- `context_budget_compliance`
- `critique_agreement_rate`

Each dimension returns a numeric score from `0.0` to `1.0` and a human-readable justification. The scoring logic inspects real shared-context outputs: final answer, provenance, retrieved chunks, critique outputs, tool logs, retry records, and budget logs.

## Evaluation Diffs

Compare two persisted runs:

```bash
python -m app.evaluation.diff <before_run_id> <after_run_id> --format json
```

Markdown output:

```bash
python -m app.evaluation.diff <before_run_id> <after_run_id> --format markdown
```

The diff reports metric deltas, regressions, improvements, category deltas, and overall score movement. A regression is currently any metric drop worse than `-0.05`.

## Step 5: Human-Governed Prompt Optimization

Prompt optimization lives in `app/prompts/`. It is intentionally human-governed: the system can propose prompt rewrites after an evaluation run, but it never applies them automatically.

Core pieces:

- `PromptRegistry`: stores active and historical prompt versions in SQLite.
- `PromptOptimizationAgent`: analyzes a persisted evaluation run, finds low-scoring dimensions, selects the most relevant prompt, and creates a pending rewrite proposal.
- `PromptProposalStore`: persists proposals and targeted re-evaluation artifacts.
- `PromptApprovalWorkflow`: approves or rejects proposals. Approval activates a new prompt version and reruns only affected failed cases.

Prompt records include:

- prompt ID
- agent name
- version
- current text
- creation timestamp
- active/inactive flag

Proposal records include:

- proposal ID
- evaluation run ID
- original prompt
- proposed prompt
- unified diff
- justification
- target dimensions
- affected case IDs
- status
- reviewer metadata
- timestamps

Generate a proposal from a saved evaluation run:

```bash
python - <<'PY'
from app.prompts.optimizer import PromptOptimizationAgent

summary, proposal = PromptOptimizationAgent().propose_for_run("<evaluation_run_id>")
print(summary.model_dump())
print(proposal.model_dump() if proposal else None)
PY
```

Approve a proposal and trigger targeted re-evaluation:

```bash
python - <<'PY'
import asyncio
from app.prompts.approval import PromptApprovalWorkflow
from app.prompts.schemas import ProposalDecision

async def main():
    result = await PromptApprovalWorkflow().decide(ProposalDecision(
        proposal_id="<proposal_id>",
        decision="approve",
        reviewer="human-reviewer",
        notes="Approved after inspection."
    ))
    print(result)

asyncio.run(main())
PY
```

Reject a proposal:

```bash
python - <<'PY'
import asyncio
from app.prompts.approval import PromptApprovalWorkflow
from app.prompts.schemas import ProposalDecision

async def main():
    result = await PromptApprovalWorkflow().decide(ProposalDecision(
        proposal_id="<proposal_id>",
        decision="reject",
        reviewer="human-reviewer",
        notes="Rejected; rewrite is too broad."
    ))
    print(result)

asyncio.run(main())
PY
```

FastAPI endpoints:

- `GET /v1/prompts/active`
- `POST /v1/prompts/optimize`
- `GET /v1/prompts/proposals`
- `POST /v1/prompts/proposals/decision`

Approval does not rerun all 15 evaluation cases. It reruns only the proposal's affected failed cases, computes before/after deltas, and stores the audit record in the same SQLite database used by evaluation.

## Step 6: Streaming And Observability

The streaming layer uses Server-Sent Events through:

```text
POST /v1/query/stream
```

It runs the same real orchestrator as `/v1/orchestrate`, but streams structured events as they happen. The response content type is:

```text
text/event-stream
```

Stream events include:

- `job_started`
- `routing_decision`
- `agent_started`
- `token`
- `tool_started`
- `tool_completed`
- `retry`
- `compression_triggered`
- `budget_update`
- `critique_completed`
- `synthesis_completed`
- `job_completed`
- `error`

Each event has:

```json
{
  "event_type": "token",
  "job_id": "example-job",
  "timestamp": "2026-05-09T10:51:00Z",
  "sequence": 42,
  "payload": {
    "agent_id": "synthesis",
    "token": "Vector",
    "active_agent": null,
    "tools_in_flight": [],
    "remaining_context_budget": null,
    "policy_violation": null,
    "data": {}
  }
}
```

Example curl:

```bash
curl -N -X POST http://127.0.0.1:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"Compare vector search and keyword search.\",\"max_steps\":8,\"job_id\":\"demo-stream-1\"}"
```

Example JavaScript client:

```javascript
const response = await fetch("/v1/query/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query: "Compare vector search and keyword search.",
    max_steps: 8,
    job_id: "demo-stream-1"
  })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));
}
```

Observability logs are stored in SQLite in `app/evaluation/evaluation.sqlite3`. Every log includes:

- timestamp
- job ID
- agent ID
- event type
- input hash
- output hash
- latency
- token count
- context tokens
- policy violation
- metadata

Trace reconstruction:

```text
GET /v1/trace/{job_id}
```

Raw logs:

```text
GET /v1/logs/{job_id}
```

The trace endpoint returns a chronological reconstruction of job start, routing decisions, tool calls, retries, budget checks, compression events, agent output tokens, critique/synthesis completion, and final job completion.

## Step 7: API Surface

The production API intentionally exposes exactly five primary endpoints required by the assignment.

### Primary Endpoints

#### `POST /v1/query/stream`

Runs the full orchestration pipeline and returns a Server-Sent Events (`text/event-stream`) response with real-time updates including routing decisions, tool activity, token streaming, and context budget updates.

#### `GET /v1/trace/{job_id}`

Returns a chronological reconstruction of the completed job, including every agent invocation, tool call, retry, compression event, and final synthesis.

#### `GET /v1/evals/latest`

Returns the most recent persisted evaluation run summary, including category-level averages and dimension-level scores.

#### `POST /v1/prompts/proposals/decision`

Allows a human reviewer to approve or reject a pending prompt rewrite proposal generated by the prompt optimization meta-agent.

#### `POST /v1/evals/rerun-failed`

Re-runs only the previously failed evaluation cases using the latest approved prompts and stores before/after performance deltas.

### Supporting Endpoints

Additional convenience endpoints are available but are not counted toward the required five endpoints:

- `GET /v1/health`
- `POST /v1/orchestrate`
- `GET /v1/prompts/active`
- `POST /v1/prompts/optimize`
- `GET /v1/prompts/proposals`
- `GET /v1/logs/{job_id}`

### Error Handling

All API errors return structured JSON with:

- `error_code`
- `message`
- `job_id` (when applicable)
- validation details

Example:

```json
{
  "error_code": "EVALUATION_RUN_NOT_FOUND",
  "message": "No evaluation run found with the specified ID.",
  "job_id": null
}

## Step 8: Containerization

The project is fully containerized using Docker and Docker Compose. All services start with zero manual setup.

### Services

- `api` — FastAPI application server
- `worker` — Background worker process
- `db` — PostgreSQL database
- `adminer` — Lightweight database and log inspection interface

### Configuration

All configuration is provided exclusively through environment variables.

Template file:

```text
.env.example
```

Local runtime file:

```text
.env
```

No credentials are hardcoded in the repository.

### Build and Run

```bash
cp .env.example .env
docker compose up --build
```

### Service URLs

- FastAPI documentation: `http://localhost:8000/docs`
- Adminer interface: `http://localhost:8080`

### Background Worker

`app/worker.py` implements a lightweight long-running process that emits heartbeat logs and demonstrates a dedicated asynchronous worker service. This process can later be extended to run scheduled evaluations, prompt optimization, or maintenance tasks.

### Docker Files Included

- `Dockerfile`
- `.dockerignore`
- `docker-compose.yml`
- `.env.example`

### Container Architecture

```text
docker compose up
        │
        ├── api        → FastAPI application server
        ├── worker     → Background worker process
        ├── db         → PostgreSQL database
        └── adminer    → Database and log inspection interface
```

### Design Notes

- All services can be started with a single command.
- Environment variables are the only configuration mechanism.
- The API and worker share the same application image.
- Persistent PostgreSQL data is stored in a named Docker volume.
- Adminer provides a lightweight browser-based interface for inspecting stored data.

## Step 9: Repository Documentation and Engineering Notes

This repository is designed to be understandable and reproducible by a reviewer with no prior context.

### Full Setup Instructions

The README provides:

- Local installation steps
- Docker-based deployment
- API examples
- Evaluation commands
- Prompt optimization workflow

### Architecture Diagram

```text
User
  ↓
FastAPI API
  ↓
Orchestrator
  ↓
Shared Context
  ↓
Agents
  ├── Decomposition Agent
  ├── Retrieval Agent
  ├── Critique Agent
  └── Synthesis Agent
  ↓
Tools
  ├── Web Search Tool
  ├── Python Sandbox Tool
  ├── Database Lookup Tool
  └── Self Reflection Tool
  ↓
Evaluation Pipeline
  ↓
Prompt Optimization Meta-Agent
  ↓
Human Approval Workflow
  ↓
Targeted Re-Evaluation
  ↓
Streaming + Observability + Storage
```

### Agent Decision Boundaries

#### Orchestrator

Responsible for all routing, tool execution, retries, budget enforcement, and inter-agent handoffs.

#### Decomposition Agent

Creates typed subtasks and dependency graphs from ambiguous queries.

#### Retrieval Agent

Produces evidence-backed claims using multi-hop retrieval.

#### Critique Agent

Evaluates claims, flags unsupported spans, and assigns confidence scores.

#### Synthesis Agent

Resolves critique feedback and generates the final answer with provenance.

#### Compression Agent

Summarizes only conversational filler when context budgets are exceeded.

#### Prompt Optimization Agent

Analyzes evaluation failures and proposes prompt rewrites for human review.

### Known Limitations

- Retrieval uses a local mock knowledge base rather than a production search engine.
- Token estimation is heuristic and not tokenizer-exact.
- The worker is a lightweight heartbeat process rather than a full queue system.
- The tool layer uses stubs for demonstration rather than external services.
- SQLite remains the canonical persistence layer even though PostgreSQL is included for containerization.

### What the Self-Improving Prompt Loop Does

- Identifies low-performing prompts from evaluation data.
- Proposes rewritten prompts with diffs and justifications.
- Stores proposals for human review.
- Activates approved prompts as new versions.
- Re-runs only affected failed cases.
- Stores before/after performance deltas.

### What the Self-Improving Prompt Loop Does Not Do

- It does not automatically modify prompts.
- It does not deploy changes without human approval.
- It does not guarantee performance improvements.
- It does not alter application code.

### What I Would Build Next

- Integrate a real LLM provider and tokenizer.
- Replace retrieval stubs with live search and vector databases.
- Introduce a production job queue (e.g., Celery or RQ).
- Add authentication and role-based access control.
- Build a richer observability dashboard.
- Expand the evaluation corpus and scoring logic.

### Honest Assessment

The project prioritizes transparency and reproducibility over raw model capability. The orchestration, evaluation, and optimization infrastructure is production-oriented, while several components (retrieval, token estimation, and worker scheduling) are intentionally simplified to keep the implementation understandable and auditable.

## AI Assistance Disclosure

AI tools including ChatGPT and Codex were used to accelerate development, generate implementation scaffolding, and improve documentation.

Specific uses included:
- Discussing architecture options and design tradeoffs
- Generating boilerplate code and Docker configuration
- Drafting and refining README documentation
- Explaining implementation concepts and assisting with debugging

All generated code and documentation were reviewed, integrated, tested, and validated manually. Final design decisions, implementation choices, and submission responsibility are my own.
