"""HTTP interface of the CIRS Assistant: JSON API under /api and the chat page at /.

Start:  uvicorn cirs_assistant.api:app --port 8600     then open http://localhost:8600

    POST   /api/chat          ask a question (multi-turn via conversation_id)
    POST   /api/reports       submit a new incident report (like the CIRS free-text form)
    DELETE /api/reports/{id}  retract a submitted report (original reports are read-only)
    GET    /api/info          model, version, report counts
Interactive API docs: http://localhost:8600/docs
"""
import json
import threading
import uuid
from collections import OrderedDict
import datetime as dt
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .retrieval import Index
from .tools import Toolbox

WEB_DIR = Path(__file__).parent / "web"
MAX_CONVERSATIONS = 500

app = FastAPI(title="CIRS Assistant API", version=config.APP_VERSION)

_index: Index | None = None
_agent = None
_lock = threading.Lock()
_conversations: OrderedDict[str, list[dict]] = OrderedDict()


def index() -> Index:
    global _index
    with _lock:
        if _index is None:
            _index = Index()
        return _index


def agent():
    """Created on first chat request, so report endpoints work without an LLM key."""
    global _agent
    with _lock:
        if _agent is None:
            from .agent import CIRSAgent
            _agent = CIRSAgent(toolbox=Toolbox(_index or Index()))
        return _agent


# --- schemas --------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    citations: list[dict]
    sources: list[dict]


class ReportIn(BaseModel):
    event: str = Field(min_length=1, max_length=20000)
    measures_taken: str = ""
    measures_planned: str = ""
    severity: Literal["I", "II", "III"] | None = None
    date: dt.date | None = None


# --- endpoints ------------------------------------------------------------
@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    ag = agent()
    with _lock:
        history = _conversations.get(req.conversation_id) if req.conversation_id else None
    conv_id = req.conversation_id if history is not None else uuid.uuid4().hex
    try:
        result = ag.ask(req.message, history)
    except Exception as exc:  # e.g. provider errors after retries
        raise HTTPException(status_code=502, detail=f"LLM error: {type(exc).__name__}: {exc}")
    with _lock:
        _conversations[conv_id] = result.messages
        _conversations.move_to_end(conv_id)
        while len(_conversations) > MAX_CONVERSATIONS:
            _conversations.popitem(last=False)
    sources = []
    for step in result.trace:
        try:
            output = json.loads(step["output"])
        except json.JSONDecodeError:
            output = step["output"]
        sources.append({"tool": step["tool"], "arguments": step["arguments"], "output": output})
    return ChatResponse(answer=result.answer, conversation_id=conv_id,
                        citations=result.citations, sources=sources)


@app.post("/api/reports", status_code=201)
def submit_report(report: ReportIn):
    new_id = index().add_report(event=report.event, measures_taken=report.measures_taken,
                                measures_planned=report.measures_planned,
                                severity=report.severity, reported=report.date)
    return {"id": new_id, "citation": f"CIRS-{new_id}"}


@app.delete("/api/reports/{report_id}")
def delete_report(report_id: int, authorization: str | None = Header(default=None)):
    if config.API_TOKEN and authorization != f"Bearer {config.API_TOKEN}":
        raise HTTPException(status_code=401, detail="missing or wrong API token")
    try:
        deleted = index().delete_report(report_id)
    except PermissionError:
        raise HTTPException(status_code=403, detail="original reports are read-only")
    if not deleted:
        raise HTTPException(status_code=404, detail="no submitted report with this ID")
    return {"deleted": report_id}


@app.get("/api/info")
def info():
    ix = index()
    return {
        "app_version": config.APP_VERSION,
        "model": config.ASSISTANT_MODEL,
        "fallback_models": config.FALLBACK_MODELS,
        "temperature": config.TEMPERATURE,
        "embedding_model": config.EMBED_MODEL,
        "reports_original": len(ix.original_ids),
        "reports_submitted": len(ix.submissions.df),
    }


# --- chat page --------------------------------------------------------------
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
