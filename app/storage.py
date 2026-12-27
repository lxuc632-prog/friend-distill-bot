from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.models import ChatTurn, PersonaConfig, RawMessage, SessionStatus


class StorageManager:
    """Per-user, per-friend isolated storage backed by SQLite + local directories."""

    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "friend_distill.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    friend_name TEXT,
                    input_mode TEXT,
                    status TEXT NOT NULL,
                    right_side_is TEXT,
                    consent_personal_only INTEGER DEFAULT 0,
                    progress_step INTEGER DEFAULT 0,
                    progress_label TEXT,
                    guardrail_issues_json TEXT DEFAULT '[]',
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS raw_messages (
                    session_id TEXT NOT NULL,
                    msg_id TEXT NOT NULL,
                    order_index INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, msg_id)
                );

                CREATE TABLE IF NOT EXISTS personas (
                    session_id TEXT PRIMARY KEY,
                    persona_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def session_upload_dir(self, user_id: str, session_id: str) -> Path:
        path = self.base_dir / "uploads" / user_id / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create_session(
        self,
        session_id: str,
        user_id: str,
        input_mode: str,
        friend_name: Optional[str] = None,
        status: SessionStatus = SessionStatus.UPLOADED,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, friend_name, input_mode, status,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_id,
                    friend_name,
                    input_mode,
                    status.value,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["guardrail_issues"] = json.loads(d.pop("guardrail_issues_json") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        d["consent_personal_only"] = bool(d["consent_personal_only"])
        return d

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {
            "friend_name",
            "status",
            "right_side_is",
            "consent_personal_only",
            "progress_step",
            "progress_label",
            "guardrail_issues",
            "metadata",
        }
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "status" and isinstance(v, SessionStatus):
                v = v.value
            if k == "guardrail_issues":
                updates.append("guardrail_issues_json = ?")
                values.append(json.dumps(v, ensure_ascii=False))
            elif k == "metadata":
                updates.append("metadata_json = ?")
                values.append(json.dumps(v, ensure_ascii=False))
            elif k == "consent_personal_only":
                updates.append("consent_personal_only = ?")
                values.append(1 if v else 0)
            else:
                updates.append(f"{k} = ?")
                values.append(v)
        if not updates:
            return
        updates.append("updated_at = ?")
        values.append(datetime.utcnow().isoformat())
        values.append(session_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?",
                values,
            )

    def save_messages(self, session_id: str, messages: list[RawMessage]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM raw_messages WHERE session_id = ?", (session_id,))
            conn.executemany(
                """
                INSERT INTO raw_messages (session_id, msg_id, order_index, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        m.id,
                        m.order_index,
                        m.model_dump_json(),
                    )
                    for m in messages
                ],
            )

    def get_messages(self, session_id: str) -> list[RawMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM raw_messages WHERE session_id = ? ORDER BY order_index ASC",
                (session_id,),
            ).fetchall()
        return [RawMessage.model_validate_json(r["payload_json"]) for r in rows]

    def update_message(self, session_id: str, message: RawMessage) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE raw_messages SET payload_json = ?
                WHERE session_id = ? AND msg_id = ?
                """,
                (message.model_dump_json(), session_id, message.id),
            )

    def save_persona(self, session_id: str, persona: PersonaConfig) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO personas (session_id, persona_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    persona_json = excluded.persona_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, persona.model_dump_json(), now),
            )

    def get_persona(self, session_id: str) -> Optional[PersonaConfig]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT persona_json FROM personas WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        return PersonaConfig.model_validate_json(row["persona_json"])

    def save_chat_turn(self, session_id: str, turn: ChatTurn) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chat_turns (turn_id, session_id, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (turn.turn_id, session_id, turn.model_dump_json(), turn.created_at),
            )

    def get_chat_turns(self, session_id: str) -> list[ChatTurn]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM chat_turns WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        return [ChatTurn.model_validate_json(r["payload_json"]) for r in rows]

    def get_chat_turn(self, session_id: str, turn_id: str) -> Optional[ChatTurn]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM chat_turns WHERE session_id = ? AND turn_id = ?",
                (session_id, turn_id),
            ).fetchone()
        if not row:
            return None
        return ChatTurn.model_validate_json(row["payload_json"])

    def save_feedback(self, session_id: str, turn_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_logs (session_id, turn_id, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    turn_id,
                    json.dumps(payload, ensure_ascii=False),
                    datetime.utcnow().isoformat(),
                ),
            )

    def delete_session(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False
        user_id = session["user_id"]
        upload_dir = self.base_dir / "uploads" / user_id / session_id
        if upload_dir.exists():
            shutil.rmtree(upload_dir, ignore_errors=True)
        with self._connect() as conn:
            conn.execute("DELETE FROM feedback_logs WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_turns WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM personas WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM raw_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return True
