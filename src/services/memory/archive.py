"""Stable references to the user-visible parts of a chat turn."""

from src.db.connection import conn_ctx
from src.services.memory.file_memory import mark_memory_dirty


def archive_message(
    message_id: str,
    thread_id: str,
    role: str,
    content: str,
    *,
    reply_to: str | None = None,
) -> None:
    with conn_ctx(register_pgvector=False) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chat_messages (id, thread_id, role, content, reply_to)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (message_id, thread_id, role, content, reply_to),
        )
    if role == "user":
        mark_memory_dirty()
