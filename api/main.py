"""FastAPI backend for the Deep Agent orchestrator.

Public
  GET    /health                          liveness check (used by Render)
  POST   /auth/signup, /auth/login        email + password, returns a JWT
  POST   /auth/guest                      one-click private guest account (7 days)
  GET    /figures/{image_id}              cropped PDF figure (IDs are unguessable hashes)

Signed in (Authorization: Bearer <token>)
  GET    /auth/me
  POST   /auth/upgrade                    turn a guest into a regular account
  POST   /chat                            run the agent; streams Server-Sent Events
  GET    /conversations                   list the user's chats
  GET    /conversations/{id}/messages     messages of one chat
  DELETE /conversations/{id}
  POST   /upload                          index a private document
  GET    /documents                       the user's uploaded documents
"""

import json
import logging
import os
import re
import shutil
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
    "MISTRAL_API_KEY", "PINECONE_API_KEY", "FRONTEND_ORIGIN", "JWT_SECRET",
    "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY",
):
    if _key in os.environ:
        os.environ[_key] = os.environ[_key].strip().strip("'\"").strip()

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from api import auth, db
from core.answer import build_answer, latest_turn
from core.orchestrator import build_deep_agent, get_checkpointer
from rag.service import NAMESPACE, get_rag_service, resolve_image

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_SUFFIXES = {".pdf", ".md", ".txt", ".csv"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_MESSAGES_PER_DAY = int(os.getenv("MAX_MESSAGES_PER_DAY", "40"))
MAX_UPLOADS_PER_DAY = int(os.getenv("MAX_UPLOADS_PER_DAY", "5"))
CONVERSATION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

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


_last_cleanup = 0.0


def cleanup_guests() -> None:
    """Delete expired guest accounts with their chats, memory and documents."""
    global _last_cleanup
    if time.time() - _last_cleanup < 3600:
        return
    _last_cleanup = time.time()
    try:
        expired = db.expired_guests(auth.GUEST_DAYS)
        if not expired:
            return
        rag = get_rag_service()
        checkpointer = get_checkpointer()
        for guest in expired:
            uid = guest["id"]
            for index in filter(None, (rag.dense, rag.sparse)):
                try:
                    index.delete(filter={"owner": uid}, namespace=NAMESPACE)
                except Exception:
                    logger.warning("Could not delete Pinecone records for %s", uid)
            for conversation_id in guest["conversations"]:
                try:
                    checkpointer.delete_thread(f"{uid}:{conversation_id}")
                except Exception:
                    logger.warning("Could not delete agent memory for %s", conversation_id)
            shutil.rmtree(UPLOAD_DIR / uid, ignore_errors=True)
            db.delete_user(uid)
        logger.info("Removed %d expired guest accounts", len(expired))
    except Exception:
        logger.exception("Guest cleanup failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    state["agent"] = await build_deep_agent()
    threading.Thread(target=cleanup_guests, daemon=True).start()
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


@app.middleware("http")
async def catch_unhandled_errors(request: Request, call_next):
    """Return unexpected errors as JSON *inside* the CORS middleware.

    Starlette's default 500 response is produced outside CORSMiddleware, so it
    has no CORS headers and browsers only report "Failed to fetch". Registered
    before CORSMiddleware so CORS wraps it. The traceback goes to the logs.
    """
    try:
        return await call_next(request)
    except Exception as exc:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Server error ({type(exc).__name__}): {exc}"},
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# --- Rate limits (protect free-tier keys and slow down password guessing) ---
_usage: dict[tuple, int] = defaultdict(int)
_usage_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else request.client.host


def _limit(key: str, kind: str, limit: int, window_seconds: int, message: str):
    bucket = (key, kind, int(time.time() // window_seconds))
    with _usage_lock:
        if _usage[bucket] >= limit:
            raise HTTPException(429, message)
        _usage[bucket] += 1


# --- Public routes ---------------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True}


class Credentials(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=200)


@app.post("/auth/signup")
def signup(body: Credentials, request: Request):
    _limit(_client_ip(request), "signup", 5, 86400, "Too many sign-ups from this network today.")
    return auth.signup(body.email, body.password)


@app.post("/auth/login")
def login(body: Credentials, request: Request):
    _limit(_client_ip(request), "login", 20, 3600, "Too many sign-in attempts. Try again in an hour.")
    return auth.login(body.email, body.password)


@app.post("/auth/guest")
def guest(request: Request):
    _limit(_client_ip(request), "guest", 10, 86400, "Too many demo sessions from this network today.")
    threading.Thread(target=cleanup_guests, daemon=True).start()
    return auth.create_guest()


@app.get("/figures/{image_id}")
def figure(image_id: str):
    record = resolve_image(image_id)
    if not record:
        raise HTTPException(404, "Figure not available.")
    return FileResponse(record["path"], headers={"Cache-Control": "private, max-age=86400"})


# --- Signed-in routes ------------------------------------------------------
@app.get("/auth/me")
def me(user: dict = Depends(auth.current_user)):
    return user


@app.post("/auth/upgrade")
def upgrade(body: Credentials, user: dict = Depends(auth.current_user)):
    return auth.upgrade_guest(user, body.email, body.password)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _run_agent(message: str, conversation_id: str, user_id: str):
    """Sync generator: stream agent steps, then the final answer, as SSE."""
    agent = state["agent"]
    # thread_id keys agent memory; user_id scopes document search.
    config = {"configurable": {"thread_id": f"{user_id}:{conversation_id}", "user_id": user_id}}
    steps, todos = [], []

    try:
        for update in agent.stream(
            {"messages": [{"role": "user", "content": message}]},
            config=config,
            stream_mode="updates",
        ):
            for node_update in update.values():
                if not isinstance(node_update, dict):
                    continue
                if node_update.get("todos"):
                    todos = node_update["todos"]
                    yield _sse({"type": "todos", "todos": todos})
                for msg in node_update.get("messages", []) or []:
                    if isinstance(msg, AIMessage):
                        for call in msg.tool_calls or []:
                            name = call.get("name", "")
                            args = call.get("args", {})
                            step = {
                                "tool": name,
                                "label": STEP_LABELS.get(name, name),
                                "detail": args.get("subagent_type") or args.get("query"),
                            }
                            steps.append(step)
                            yield _sse({"type": "step", **step})

        messages = agent.get_state(config).values.get("messages", [])
        answer = build_answer(latest_turn(messages))
        db.add_message(conversation_id, "assistant", {**answer, "steps": steps, "todos": todos})
        yield _sse({"type": "answer", **answer})
    except Exception as exc:
        logger.exception("Agent run failed")
        error = f"Agent error: {exc}"
        db.add_message(conversation_id, "assistant", {"text": error, "error": True, "steps": steps})
        yield _sse({"type": "error", "message": error})


@app.post("/chat")
def chat(body: ChatRequest, user: dict = Depends(auth.current_user)):
    if not CONVERSATION_ID.match(body.conversation_id):
        raise HTTPException(400, "Invalid conversation_id.")
    _limit(user["id"], "messages", MAX_MESSAGES_PER_DAY, 86400,
           f"Daily limit reached ({MAX_MESSAGES_PER_DAY} messages). Try again tomorrow.")

    question = body.message.strip()
    title = question if len(question) <= 60 else question[:60] + "…"
    if not db.ensure_conversation(body.conversation_id, user["id"], title):
        raise HTTPException(404, "Conversation not found.")
    db.add_message(body.conversation_id, "user", {"text": question})

    return StreamingResponse(
        _run_agent(question, body.conversation_id, user["id"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/conversations")
def conversations(user: dict = Depends(auth.current_user)):
    return db.list_conversations(user["id"])


@app.get("/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: str, user: dict = Depends(auth.current_user)):
    messages = db.get_messages(conversation_id, user["id"])
    if messages is None:
        raise HTTPException(404, "Conversation not found.")
    return messages


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str, user: dict = Depends(auth.current_user)):
    db.delete_conversation(conversation_id, user["id"])
    return {"ok": True}


_index_lock = threading.Lock()


@app.post("/upload")
def upload(file: UploadFile = File(...), user: dict = Depends(auth.current_user)):
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}")

    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")

    _limit(user["id"], "uploads", MAX_UPLOADS_PER_DAY, 86400,
           f"Daily limit reached ({MAX_UPLOADS_PER_DAY} uploads). Try again tomorrow.")

    # One indexing job at a time keeps memory and Gemini usage bounded.
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(429, "Another document is being indexed. Try again in a minute.")
    try:
        user_dir = UPLOAD_DIR / user["id"]
        user_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        path = user_dir / safe_name
        path.write_bytes(data)
        result = get_rag_service().index_file(str(path), owner=user["id"])
    finally:
        _index_lock.release()

    failed = result.startswith("Indexing failed")
    db.add_document(user["id"], safe_name, "error" if failed else "done")
    if failed:
        raise HTTPException(500, result)
    return {"message": result, "file": safe_name}


@app.get("/documents")
def documents(user: dict = Depends(auth.current_user)):
    return db.list_documents(user["id"])
