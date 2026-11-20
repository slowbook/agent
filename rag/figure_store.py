"""Persist cropped PDF figures in Postgres so they survive server restarts.

Free hosts (e.g. Render) wipe the local disk on every sleep/redeploy, so
figures are saved to the same Neon database used for chat memory. The local
`extracted_images/` folder is only a cache. Without POSTGRES_DB_URI this
module is a no-op and figures live on disk only.
"""

import logging
import os

import psycopg

logger = logging.getLogger(__name__)
_table_ready = False

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS rag_figures (
    image_id   TEXT PRIMARY KEY,
    source     TEXT NOT NULL,
    page       INTEGER,
    kind       TEXT,
    summary    TEXT,
    ocr_text   TEXT,
    png        BYTEA NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
)
"""


def _uri() -> str:
    return (os.getenv("POSTGRES_DB_URI") or "").strip().strip("'\"").strip()


def enabled() -> bool:
    return bool(_uri())


def _connect():
    global _table_ready
    conn = psycopg.connect(_uri(), autocommit=True, prepare_threshold=0, connect_timeout=15)
    if not _table_ready:
        conn.execute(CREATE_TABLE)
        _table_ready = True
    return conn


def save(figures: list[dict]) -> int:
    """Upsert figure records; each needs image_id, source, page, kind, summary, ocr_text, png."""
    if not enabled() or not figures:
        return 0
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO rag_figures (image_id, source, page, kind, summary, ocr_text, png)
                VALUES (%(image_id)s, %(source)s, %(page)s, %(kind)s, %(summary)s, %(ocr_text)s, %(png)s)
                ON CONFLICT (image_id) DO UPDATE SET
                    source = EXCLUDED.source, page = EXCLUDED.page, kind = EXCLUDED.kind,
                    summary = EXCLUDED.summary, ocr_text = EXCLUDED.ocr_text, png = EXCLUDED.png
                """,
                figures,
            )
        return len(figures)
    except Exception:
        logger.exception("Saving figures to Postgres failed; they stay on local disk only")
        return 0


def load(image_id: str) -> dict | None:
    if not enabled():
        return None
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT image_id, source, page, kind, summary, ocr_text, png "
                "FROM rag_figures WHERE image_id = %s",
                (image_id,),
            ).fetchone()
    except Exception:
        logger.exception("Loading figure %s from Postgres failed", image_id)
        return None
    if not row:
        return None
    keys = ("image_id", "source", "page", "kind", "summary", "ocr_text", "png")
    return dict(zip(keys, row))
