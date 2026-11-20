"""Postgres access for users, conversations, chat messages and documents.

Uses the same Neon database as the LangGraph checkpointer. Agent memory lives
in the checkpointer tables; these tables hold what the UI needs to list and
redraw conversations on any device.
"""

import os

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_user_idx ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    payload         JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_messages_conv_idx ON chat_messages (conversation_id, id);

CREATE TABLE IF NOT EXISTS user_documents (
    id         BIGSERIAL PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    file_name  TEXT NOT NULL,
    status     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS user_documents_user_idx ON user_documents (user_id, created_at DESC);

ALTER TABLE users ADD COLUMN IF NOT EXISTS is_guest BOOLEAN NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS users_guest_idx ON users (created_at) WHERE is_guest
"""

_pool: ConnectionPool | None = None


def init() -> None:
    global _pool
    uri = (os.getenv("POSTGRES_DB_URI") or "").strip().strip("'\"").strip()
    if not uri:
        raise RuntimeError("POSTGRES_DB_URI is required for user accounts.")
    _pool = ConnectionPool(
        uri,
        min_size=1,
        max_size=4,
        max_idle=60,
        check=ConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    _pool.wait(timeout=20)
    # One statement per execute: prepared statements can't hold several.
    with _pool.connection() as conn:
        for statement in filter(str.strip, SCHEMA.split(";")):
            conn.execute(statement)


def _query(sql: str, params: tuple = (), *, one: bool = False):
    assert _pool is not None, "db.init() not called"
    with _pool.connection() as conn:
        cur = conn.execute(sql, params)
        if cur.description is None:
            return None
        return cur.fetchone() if one else cur.fetchall()


# --- Users -----------------------------------------------------------------
def create_user(user_id: str, email: str, password_hash: str, is_guest: bool = False) -> bool:
    row = _query(
        "INSERT INTO users (id, email, password_hash, is_guest) VALUES (%s, %s, %s, %s) "
        "ON CONFLICT (email) DO NOTHING RETURNING id",
        (user_id, email, password_hash, is_guest),
        one=True,
    )
    return row is not None


def upgrade_guest(user_id: str, email: str, password_hash: str) -> bool:
    """Turn a guest into a regular account. False if the email is taken."""
    if get_user_by_email(email):
        return False
    row = _query(
        "UPDATE users SET email = %s, password_hash = %s, is_guest = false "
        "WHERE id = %s AND is_guest RETURNING id",
        (email, password_hash, user_id),
        one=True,
    )
    return row is not None


def expired_guests(days: int) -> list[dict]:
    """Guest accounts older than `days`, with their conversation IDs."""
    return _query(
        "SELECT u.id, COALESCE(array_agg(c.id) FILTER (WHERE c.id IS NOT NULL), '{}') AS conversations "
        "FROM users u LEFT JOIN conversations c ON c.user_id = u.id "
        "WHERE u.is_guest AND u.created_at < now() - make_interval(days => %s) "
        "GROUP BY u.id LIMIT 200",
        (days,),
    )


def delete_user(user_id: str) -> None:
    _query("DELETE FROM users WHERE id = %s", (user_id,))  # cascades to chats and documents


def get_user_by_email(email: str) -> dict | None:
    return _query("SELECT id, email, password_hash FROM users WHERE email = %s", (email,), one=True)


def get_user(user_id: str) -> dict | None:
    return _query("SELECT id, email, is_guest FROM users WHERE id = %s", (user_id,), one=True)


# --- Conversations ---------------------------------------------------------
def ensure_conversation(conversation_id: str, user_id: str, title: str) -> bool:
    """Create the conversation if new. Returns False if it belongs to someone else."""
    _query(
        "INSERT INTO conversations (id, user_id, title) VALUES (%s, %s, %s) ON CONFLICT (id) DO NOTHING",
        (conversation_id, user_id, title),
    )
    row = _query("SELECT user_id FROM conversations WHERE id = %s", (conversation_id,), one=True)
    return bool(row) and row["user_id"] == user_id


def list_conversations(user_id: str) -> list[dict]:
    return _query(
        "SELECT id, title, updated_at FROM conversations WHERE user_id = %s ORDER BY updated_at DESC LIMIT 100",
        (user_id,),
    )


def delete_conversation(conversation_id: str, user_id: str) -> None:
    _query("DELETE FROM conversations WHERE id = %s AND user_id = %s", (conversation_id, user_id))


def add_message(conversation_id: str, role: str, payload: dict) -> None:
    _query(
        "INSERT INTO chat_messages (conversation_id, role, payload) VALUES (%s, %s, %s)",
        (conversation_id, role, Jsonb(payload)),
    )
    _query("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))


def get_messages(conversation_id: str, user_id: str) -> list[dict] | None:
    owner = _query("SELECT user_id FROM conversations WHERE id = %s", (conversation_id,), one=True)
    if not owner or owner["user_id"] != user_id:
        return None
    rows = _query(
        "SELECT id, role, payload FROM chat_messages WHERE conversation_id = %s ORDER BY id",
        (conversation_id,),
    )
    return [{"id": str(r["id"]), "role": r["role"], **r["payload"]} for r in rows]


# --- Documents -------------------------------------------------------------
def add_document(user_id: str, file_name: str, status: str) -> None:
    _query(
        "INSERT INTO user_documents (user_id, file_name, status) VALUES (%s, %s, %s)",
        (user_id, file_name, status),
    )


def list_documents(user_id: str) -> list[dict]:
    return _query(
        "SELECT file_name, status, created_at FROM user_documents WHERE user_id = %s "
        "ORDER BY created_at DESC LIMIT 50",
        (user_id,),
    )
