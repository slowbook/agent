"""FastAPI backend for the Deep Agent orchestrator.

Endpoints
  GET  /health              liveness check (used by Render)
  POST /chat                run the agent; streams Server-Sent Events
  POST /upload              index a document into Pinecone
  GET  /figures/{image_id}  serve a cropped PDF figure
"""

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Hosting dashboards keep quotes pasted around values (dotenv strips them).
for _key in (
    "POSTGRES_DB_URI", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
    "MISTRAL_API_KEY", "PINECONE_API_KEY", "VITE_API_URL", "FRONTEND_ORIGIN",
):
    if _key in os.environ:
        os.environ[_key] = os.environ[_key].strip().strip("'\"").strip()

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from core.answer import build_answer, latest_turn
from core.orchestrator import build_deep_agent
from rag.service import get_rag_service, resolve_image

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_SUFFIXES = {".pdf", ".md", ".txt", ".csv"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_MESSAGES_PER_DAY = int(os.getenv("MAX_MESSAGES_PER_DAY", "40"))
MAX_UPLOADS_PER_DAY = int(os.getenv("MAX_UPLOADS_PER_DAY", "5"))
THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
USER_ID = THREAD_ID  # same format: random ID generated per browser

STEP_LABELS = {
    "query_rag_pipeline": "Searching documents",
    "index_document_tool": "Indexing document",
    "get_weather": "Checking weather",
    "convert_currency": "Converting currency",
    "get_public_holidays": "Looking up holidays",
    "write_todos": "Planning tasks",
    "task": "Delegating to specialist",
}

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["agent"] = await build_deep_agent()
    yield


app = FastAPI(title="Deep Agent API", lifespan=lifespan)


def _origins() -> list[str]:
    raw = os.getenv("FRONTEND_ORIGIN", "*")
    origins = []
    for origin in (o.strip() for o in raw.split(",") if o.strip()):
        if origin != "*" and not origin.startswith("http"):
            origin = f"https://{origin}"
        origins.append(origin)
    return origins or ["*"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# --- Simple per-IP daily quotas (protects free-tier API keys) --------------
_usage: dict[tuple[str, str, int], int] = defaultdict(int)
_usage_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else request.client.host


def _check_quota(request: Request, kind: str, limit: int):
    key = (_client_ip(request), kind, int(time.time() // 86400))
    with _usage_lock:
        if _usage[key] >= limit:
            raise HTTPException(429, f"Daily demo limit reached ({limit} {kind}). Try again tomorrow.")
        _usage[key] += 1


# --- Routes ----------------------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str
    user_id: str


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _run_agent(message: str, thread_id: str, user_id: str):
    """Sync generator: stream agent steps, then the final answer, as SSE."""
    agent = state["agent"]
    # user_id scopes document search to shared demo docs + this user's uploads.
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    try:
        for update in agent.stream(
            {"messages": [{"role": "user", "content": message}]},
            config=config,
            stream_mode="updates",
        ):
            for node_update in update.values():
                if not isinstance(node_update, dict):
                    continue
                if todos := node_update.get("todos"):
                    yield _sse({"type": "todos", "todos": todos})
                for msg in node_update.get("messages", []) or []:
                    if isinstance(msg, AIMessage):
                        for call in msg.tool_calls or []:
                            name = call.get("name", "")
                            detail = call.get("args", {}).get("subagent_type") or call.get("args", {}).get("query")
                            yield _sse({
                                "type": "step",
                                "tool": name,
                                "label": STEP_LABELS.get(name, name),
                                "detail": detail,
                            })

        messages = agent.get_state(config).values.get("messages", [])
        yield _sse({"type": "answer", **build_answer(latest_turn(messages))})
    except Exception as exc:
        logger.exception("Agent run failed")
        yield _sse({"type": "error", "message": f"Agent error: {exc}"})


@app.post("/chat")
def chat(body: ChatRequest, request: Request):
    if not THREAD_ID.match(body.thread_id) or not USER_ID.match(body.user_id):
        raise HTTPException(400, "Invalid thread_id or user_id.")
    # Namespace threads by user so one visitor can't resume another's thread.
    thread_id = f"{body.user_id}:{body.thread_id}"
    _check_quota(request, "messages", MAX_MESSAGES_PER_DAY)
    return StreamingResponse(
        _run_agent(body.message.strip(), thread_id, body.user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_index_lock = threading.Lock()


@app.post("/upload")
def upload(request: Request, file: UploadFile = File(...), user_id: str = Form(...)):
    if not USER_ID.match(user_id):
        raise HTTPException(400, "Invalid user_id.")
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}")

    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")

    _check_quota(request, "uploads", MAX_UPLOADS_PER_DAY)

    # One indexing job at a time keeps memory and Gemini usage bounded.
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(429, "Another document is being indexed. Try again in a minute.")
    try:
        user_dir = UPLOAD_DIR / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        path = user_dir / safe_name
        path.write_bytes(data)
        result = get_rag_service().index_file(str(path), owner=user_id)
    finally:
        _index_lock.release()

    if result.startswith("Indexing failed"):
        raise HTTPException(500, result)
    return {"message": result, "file": safe_name}


@app.get("/figures/{image_id}")
def figure(image_id: str):
    record = resolve_image(image_id)
    if not record:
        raise HTTPException(404, "Figure not available (it may have been cleared on restart).")
    return FileResponse(record["path"], headers={"Cache-Control": "public, max-age=86400"})
