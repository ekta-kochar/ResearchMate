"""Persistent SQLite storage for ResearchMate agent conversations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

DEFAULT_CHAT_DB_PATH = Path(__file__).resolve().parent.parent / "chat_history.db"

_METADATA_KEYS = (
    "local_search_called",
    "api_search_called",
    "top_local_similarity",
    "similarity_threshold",
    "local_chunks",
    "api_papers",
    "db_update",
    "sources",
    "tool_trace",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _auto_title(text: str, max_len: int = 60) -> str:
    collapsed = " ".join((text or "").split())
    if not collapsed:
        return "New research chat"
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1].rstrip() + "…"


class ChatStore:
    """SQLite-backed store for multi-turn ResearchMate conversations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        base_path = DEFAULT_CHAT_DB_PATH if db_path is None else db_path
        self.db_path = Path(base_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    primary_domain TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    domain TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages (conversation_id, id)
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ChatStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def create_conversation(
        self,
        title: str = "New research chat",
        primary_domain: str | None = None,
    ) -> str:
        """Create a new empty conversation and return its ID."""
        conv_id = uuid.uuid4().hex
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO conversations (id, title, primary_domain, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, title.strip() or "New research chat", primary_domain, now, now),
            )
        return conv_id

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Return metadata for a single conversation, or None if missing."""
        row = self._conn.execute(
            """
            SELECT c.id, c.title, c.primary_domain, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            WHERE c.id = ?
            GROUP BY c.id
            """,
            (conversation_id,),
        ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        """List saved conversations ordered most-recently-updated first."""
        rows = self._conn.execute(
            """
            SELECT c.id, c.title, c.primary_domain, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.rowid DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        return [dict(row) for row in rows]

    def append_message(self, conversation_id: str, message: dict[str, Any]) -> int:
        """Persist one user or assistant message and its structured metadata."""
        role = message.get("role")
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported message role: {role!r}")

        content = str(message.get("content") or "")
        domain = message.get("domain")
        metadata = {
            key: message[key]
            for key in _METADATA_KEYS
            if key in message and message[key] is not None
        }
        metadata_json = json.dumps(metadata, ensure_ascii=False)
        now = _utc_now()

        with self._conn:
            conv = self._conn.execute(
                "SELECT id, title, primary_domain FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                initial_title = _auto_title(content) if role == "user" else "New research chat"
                self._conn.execute(
                    """
                    INSERT INTO conversations (id, title, primary_domain, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (conversation_id, initial_title, domain, now, now),
                )
            else:
                new_title = conv["title"]
                if role == "user" and conv["title"] == "New research chat":
                    new_title = _auto_title(content)
                new_domain = conv["primary_domain"] or domain
                self._conn.execute(
                    """
                    UPDATE conversations
                    SET title = ?, primary_domain = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_title, new_domain, now, conversation_id),
                )

            cursor = self._conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, domain, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, domain, metadata_json, now),
            )
            return int(cursor.lastrowid)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Load all messages for a conversation in chronological order."""
        rows = self._conn.execute(
            """
            SELECT role, content, domain, metadata_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            msg: dict[str, Any] = {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            if row["domain"]:
                msg["domain"] = row["domain"]
            extra = json.loads(row["metadata_json"] or "{}")
            if isinstance(extra, dict):
                msg.update(extra)
            messages.append(msg)
        return messages

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        cleaned = " ".join((title or "").split())
        if not cleaned:
            raise ValueError("Conversation title must not be empty.")
        with self._conn:
            self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (cleaned, _utc_now(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and all of its messages."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )

    def export_markdown(self, conversation_id: str) -> str:
        """Render a conversation and its cited sources as a Markdown transcript."""
        conv = self.get_conversation(conversation_id)
        if conv is None:
            raise KeyError(f"Conversation '{conversation_id}' does not exist.")
        messages = self.get_messages(conversation_id)

        lines = [
            f"# {conv['title']}",
            "",
            f"- **Conversation ID:** `{conv['id']}`",
            f"- **Primary domain:** {conv['primary_domain'] or 'Mixed / Unspecified'}",
            f"- **Created:** {conv['created_at']}",
            f"- **Updated:** {conv['updated_at']}",
            "",
            "---",
            "",
        ]
        for msg in messages:
            heading = "User" if msg["role"] == "user" else "ResearchMate"
            meta_parts = []
            if msg.get("domain"):
                meta_parts.append(f"Domain: {msg['domain']}")
            if msg.get("top_local_similarity") is not None:
                meta_parts.append(f"Top local similarity: {float(msg['top_local_similarity']):.3f}")
            if msg.get("api_search_called") is not None:
                meta_parts.append(f"API called: {'Yes' if msg['api_search_called'] else 'No'}")

            lines.append(f"## {heading}")
            if meta_parts:
                lines.append(f"*{' | '.join(meta_parts)}*")
            lines.append("")
            lines.append(msg.get("content") or "")
            lines.append("")

            sources = msg.get("sources") or []
            if sources:
                lines.append("**Sources:**")
                for idx, src in enumerate(sources, start=1):
                    title = src.get("title") or "(untitled)"
                    url = src.get("url") or ""
                    if url:
                        lines.append(f"{idx}. [{title}]({url})")
                    else:
                        lines.append(f"{idx}. {title}")
                lines.append("")

        return "\n".join(lines).rstrip() + "\n"
