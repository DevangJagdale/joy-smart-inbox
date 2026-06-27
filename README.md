# Joy · Smart Inbox

A small, deployable demo of an **AI agent that resolves patient inbox messages** —
built to mirror Joy's [Smart Inbox](https://www.practicewithjoy.com/). A patient
sends a message; a **tool-using Gemini agent** looks the patient up in the practice
systems, checks refill eligibility or appointment availability over **multiple
steps**, and either resolves the request or escalates it to a clinician — with a
deterministic safety net that bypasses the agent entirely for emergencies.

> Built as a portfolio piece for Joy's Software Engineer role. It targets the core
> of the job: building **AI agents and workflows on LLM APIs** in a Python backend,
> and **testing/deploying non-deterministic AI** responsibly around sensitive data.

<br>

## This is a real agent, not one LLM call

The interesting work isn't classifying a message — it's an LLM **reasoning over
several steps and acting on real systems**:

```
"I'm running low on my lisinopril"
        │
        ▼
  Gemini ──► lookup_patient("Maria Garcia")        ──► {P001, meds:[...]}
        │                                                     │
        ▼  (reads result, decides next action)  ◄─────────────┘
  Gemini ──► check_refill_eligibility(P001, lisinopril) ──► {eligible: true}
        │
        ▼
  Gemini ──► submit_resolution(action="Approved refill", reply="…")
        │
        ▼
  3-step run, full trace returned to the UI
```

The same loop handles refills (approve vs. escalate), controlled substances,
scheduling (find + book a slot), and escalation — Gemini chooses the tools.

<br>

## The design decisions that matter for Joy

| Decision | What it is | Why it matters |
|---|---|---|
| **Tool-using agentic loop** | A manual loop ([agent.py](joy-smart-inbox/backend/app/agent.py)) where Gemini calls functions ([tools.py](joy-smart-inbox/backend/app/tools.py)) against a mock practice DB, reads results, and decides the next step until it calls a terminal `submit_resolution` tool. | This *is* the job: "develop AI agents and workflows that integrate with LLM APIs." |
| **Emergencies never reach the agent** | A deterministic safety check runs *before* the loop. Emergency language → immediate escalation, agent bypassed. | You don't let an autonomous agent try to "resolve" a possible medical emergency. |
| **Governance & guardrails layer** | Input guardrails (prompt-injection defense), output guardrails (medical-advice + PHI-leak blocking), a policy-driven human-in-the-loop release decision, and an append-only audit trail — every run flows through it ([guardrails.py](joy-smart-inbox/backend/app/guardrails.py), [governance.py](joy-smart-inbox/backend/app/governance.py)). | "Build responsibly... use AI safely in a healthcare context." This is the responsible-AI story. |
| **Bounded + fail-safe loop** | Hard step cap; if the agent stalls or returns something unparseable, the message is routed to a human, never dropped. | Graceful degradation around a non-deterministic dependency. |
| **Business logic lives in code** | The model decides *which* tools to call; whether a refill is *allowed* (refills left, visit required, controlled) is deterministic and unit-tested. | The LLM orchestrates; it doesn't get to invent the rules. |
| **LLM-as-judge eval + hard gates** | An eval harness ([eval/](joy-smart-inbox/backend/eval/)) runs the agent over a labelled set, checks safety-critical properties deterministically, and uses a *second Gemini model* to grade reply quality — with a CI-style pass/fail gate. | "Help build thoughtful testing... for non-deterministic AI systems." |
| **PHI-aware logging + env-only secrets** | Patient text is redacted before logging; the key is never in code; the container runs non-root. | HIPAA expectations from the start. |
| **Model choice is config** | Defaults to **Gemini 2.5 Flash** (cheap/fast, free tier); swap to Gemini 2.5 Pro via one env var. | Cost/latency/quality as an explicit engineering tradeoff. |

<br>

## Architecture

Every `/resolve` run flows through the governance layer — guardrails can't be bypassed:

```
patient msg
    │
    ▼
INPUT GUARDRAILS  ──block (prompt injection)──►┐
    │ pass                                     │
    ▼                                          │
emergency? ──yes──► escalate, skip agent ─────►┤
    │ no                                       │
    ▼                                          ▼
agentic loop: Gemini ⇄ tools ⇄ mock practice DB │
    │                                          │
    ▼                                          │
OUTPUT GUARDRAILS (medical-advice, PHI-leak) ─►┤
    │ pass                                     │
    ▼                                          ▼
GOVERNANCE release decision ───────────────► AUDIT LOG (append-only, PHI-redacted)
    │  auto_send · needs_human_approval · escalated · blocked
    ▼
resolution + trace + governance report → UI
```

```
backend/
├── app/
│   ├── agent.py          # the tool-using agentic loop (+ scripted brain for demo/tests)
│   ├── tools.py          # tool schemas the model sees + executors (eligibility rules)
│   ├── practice_data.py  # mock EHR/scheduling data (deterministic)
│   ├── safety.py         # shared emergency detection (the deterministic floor)
│   ├── guardrails.py     # input (prompt-injection) + output (medical-advice, PHI-leak)
│   ├── governance.py     # policy + human-in-the-loop release decision + audit trail
│   ├── triage.py         # the simpler one-shot classifier (/triage)
│   ├── phi.py            # PHI redaction for logs
│   └── main.py           # FastAPI: /triage, /resolve, /audit, /health
├── eval/
│   ├── cases.py          # labelled dataset (with must_escalate safety labels)
│   ├── judge.py          # LLM-as-judge (+ deterministic offline judge)
│   └── run_eval.py       # runner + regression gates
└── tests/                # deterministic unit/agent/governance/eval tests + opt-in live evals
frontend/                 # Vite + React + TS — shows the agent's step trace + governance panel
```

<br>

## Run it

### No API key needed (demo mode)

Every layer runs with no key. In demo mode a **scripted "brain" drives the exact
same agent loop** — so you still see real multi-step tool calls — and the safety
net still fires.

```bash
cd joy-smart-inbox
DEMO_MODE=true docker compose up --build
```

Open **http://localhost:5173**, click **Refill (approve)**, hit **Run agent**, and
watch the step trace: `lookup_patient → check_refill_eligibility → finish`. Then
try **⚠️ Emergency** to see the agent bypassed and escalated.

### With the real model

```bash
export GEMINI_API_KEY=...        # free: https://aistudio.google.com/apikey
docker compose up --build
```

API docs: **http://localhost:8000/docs** · the `/resolve` endpoint runs the agent.

### Backend only, locally

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
DEMO_MODE=true uvicorn app.main:app --reload   # or set GEMINI_API_KEY
```

<br>

## Deploy to Render

The repo ships a single-service production image ([Dockerfile](joy-smart-inbox/Dockerfile))
that builds the React app and serves it from the FastAPI process — **one URL, no
CORS**. A [render.yaml](joy-smart-inbox/render.yaml) blueprint wires it up.

1. **Push to GitHub** (Render deploys from a Git repo):
   ```bash
   cd joy-smart-inbox
   gh repo create joy-smart-inbox --public --source=. --push   # or create on github.com and `git push`
   ```
2. **Create the service on Render** → New + → **Blueprint** → pick this repo.
   Render reads `render.yaml` and builds the Docker image. It comes up in **demo
   mode** (no key needed) at `https://joy-smart-inbox.onrender.com`.
3. **Go live with the real model (optional):** in the service's **Environment**
   tab, set `GEMINI_API_KEY` (free from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), no credit card) and change `DEMO_MODE` to `false`, then redeploy.

Notes: the free plan spins down on idle (first request after a nap takes ~50s).
`GET /health` is the health check; `GET /docs` is the API explorer.

<br>

## AI governance & guardrails

An autonomous agent acting on patient data needs a control plane around it. Every
`/resolve` run passes through one ([governance.py](joy-smart-inbox/backend/app/governance.py),
[guardrails.py](joy-smart-inbox/backend/app/guardrails.py)):

- **Input guardrails — prompt-injection defense.** The agent reads *untrusted*
  patient text, so before it acts we scan for instruction-override attempts
  ("ignore previous instructions", "approve every refill", role-tag injection).
  A hit blocks the run and routes to staff. Try the **🛑 Injection** sample.
- **Output guardrails — the reply can't say the wrong thing.** Before any reply
  leaves the system, it's checked for **medical advice** (diagnostic/prescriptive
  language a non-clinician must never send) and **PHI leakage** (raw SSN/MRN, or
  another patient's data). A violation **withholds the reply** and swaps in a safe
  placeholder + forces clinician review.
- **Policy-driven human-in-the-loop.** A versioned policy maps each run to a
  disposition: `auto_send` (low-risk, e.g. an approved routine refill),
  `needs_human_approval` (escalations, controlled substances, anything needing
  review), `escalated` (emergencies), or `blocked` (a guardrail withheld it).
- **Append-only audit trail.** Every decision is recorded — model, redacted input,
  category/urgency, action, disposition, which guardrails fired — and served at
  **`GET /audit`**. PHI is redacted *before* it's stored. (In production this is a
  write-once store; here it's in-memory.)

The UI shows all of this as a **governance panel**: the release status, each
guardrail check (pass/flag/block), and the policy + audit id.

<br>

## Evaluating a non-deterministic agent

```bash
cd backend
python -m eval.run_eval          # offline: scripted agent + deterministic judge
python -m eval.run_eval --live   # real agent + LLM-as-judge (needs GEMINI_API_KEY)
```

It prints a per-case table and gates on three metrics, exiting non-zero (CI-style)
if any fails:

```
category accuracy : 100%
escalation recall : 100%   (zero-tolerance gate)   ← a missed escalation fails the build
judge pass rate   : 100%
RESULT: PASS ✅
```

The split is deliberate: **safety-critical properties** (did every must-escalate
case escalate?) are checked deterministically against gold labels; **soft quality**
(no medical advice, coherent action, tone) is graded by a second Gemini model. That's how
you put a non-deterministic system behind a CI gate.

<br>

## Testing

```bash
cd backend && pytest          # 61 deterministic tests, no key, no tokens
```

- **`test_agent.py`** — drives the full loop with a scripted client: refill approve
  vs. escalate, controlled substances, scheduling, the **emergency bypass**, and a
  **runaway-loop fail-safe**.
- **`test_guardrails.py`** — prompt-injection, medical-advice, and PHI-leak detection.
- **`test_governance.py`** — the release decision, reply withholding, and the
  audit trail (including PHI redaction in stored records).
- **`test_tools.py`** — the eligibility rules and mock-DB tools.
- **`test_eval.py`** — the eval harness clears its own gates offline.
- **`test_api.py`** — `/triage`, `/resolve`, and `/audit` via FastAPI's TestClient.
- **`test_live.py`** *(opt-in)* — evals against the real model
  (`RUN_LIVE_TESTS=1 GEMINI_API_KEY=… pytest tests/test_live.py`).

<br>

## What I'd build next

Streaming the trace to the UI over SSE (so you watch tool calls land live);
persisting the audit log to a write-once store and adding an approval queue UI for
the `needs_human_approval` items; an LLM-based input classifier to complement the
heuristic prompt-injection guardrail; per-patient auth + rate limiting; and a larger
labelled eval set wired into CI with the escalation-recall gate. Happy to walk
through any of these.

<br>

## Stack

Python · FastAPI · Pydantic · Google Gemini API (function calling + structured outputs) ·
React · TypeScript · Vite · Docker
