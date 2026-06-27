"""FastAPI app: the classifier (/triage) and the tool-using agent (/resolve)."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .agent import AgentRunner
from .config import get_settings
from .governance import AUDIT_LOG
from .models import AgentRunResponse, AuditRecord, TriageRequest, TriageResponse
from .triage import TriageAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

settings = get_settings()
classifier = TriageAgent(settings)
agent = AgentRunner(settings)

app = FastAPI(
    title="Joy Smart Inbox",
    version="0.2.0",
    description="AI triage + a tool-using resolution agent for an independent practice.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "demo_mode": agent.is_demo, "model": settings.triage_model}


@app.post("/triage", response_model=TriageResponse)
def triage(req: TriageRequest) -> TriageResponse:
    """One-shot classification (the simple path)."""
    result, guardrail_triggered = classifier.triage(req.message, req.patient_name)
    return TriageResponse(
        result=result,
        model="demo-stub" if classifier.is_demo else settings.triage_model,
        guardrail_triggered=guardrail_triggered,
        demo_mode=classifier.is_demo,
    )


@app.post("/resolve", response_model=AgentRunResponse)
def resolve(req: TriageRequest) -> AgentRunResponse:
    """Run the multi-step tool-using agent behind the governance layer: input
    guardrails, the tool loop, output guardrails, and the human-in-the-loop
    release decision — returning the full step trace and a governance report."""
    return agent.run(req.message)


@app.get("/audit", response_model=list[AuditRecord])
def audit(limit: int = 20) -> list[AuditRecord]:
    """The append-only governance audit trail (PHI redacted). Newest first."""
    return AUDIT_LOG.recent(limit=limit)


# In the production image the built React bundle is copied to ../static and
# served by this same app (single-service deploy). Mounted last so the API routes
# above take precedence. Absent in local/dev, so the guard skips it there.
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
