import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "curaai.db"


def get_db_path() -> Path:
    env_path = os.getenv("CURAAI_DB_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parent / p
        return p
    return DEFAULT_DB_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection(db_path: Optional[Path] = None):
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                ON messages(conversation_id, created_at);

            CREATE TABLE IF NOT EXISTS symptom_assessments (
                id TEXT PRIMARY KEY,
                age_group TEXT NOT NULL,
                symptoms TEXT NOT NULL,
                duration TEXT NOT NULL,
                severity TEXT NOT NULL,
                additional_info TEXT,
                summary_text TEXT NOT NULL,
                educational_guidance TEXT NOT NULL,
                warning_signs_json TEXT NOT NULL,
                recommended_care TEXT NOT NULL,
                reasoning_explanation TEXT NOT NULL,
                follow_up_questions_json TEXT NOT NULL,
                provider_used TEXT,
                model_used TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS wellness_records (
                id TEXT PRIMARY KEY,
                record_date TEXT NOT NULL,
                sleep_hours REAL NOT NULL,
                hydration_liters REAL NOT NULL,
                activity_minutes INTEGER NOT NULL,
                mood TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                rating TEXT NOT NULL CHECK(rating IN ('helpful', 'not_helpful')),
                comment TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


# ---------------------------------------------------------------------------
# Settings persistence (sensitive API keys remain backend-only)
# ---------------------------------------------------------------------------

def set_setting(key: str, value: str, db_path: Optional[Path] = None) -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )


def delete_setting(key: str, db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM app_settings WHERE key = ?", (key,))


def get_all_settings(db_path: Optional[Path] = None) -> Dict[str, str]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        return {row["key"]: row["value"] for row in rows}


# ---------------------------------------------------------------------------
# Conversations & Messages
# ---------------------------------------------------------------------------

def create_conversation(
    title: str = "New Healthcare Consultation",
    conv_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cid = conv_id or str(uuid.uuid4())
    now = utc_now_iso()
    clean_title = (title or "New Healthcare Consultation").strip()[:120]
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, clean_title, now, now),
        )
    return {
        "id": cid,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
        "last_message_preview": "",
    }


def list_conversations(search: str = "", db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    query = """
        SELECT
            c.id,
            c.title,
            c.created_at,
            c.updated_at,
            COUNT(m.id) AS message_count,
            COALESCE(
                (SELECT content FROM messages m2 WHERE m2.conversation_id = c.id ORDER BY m2.created_at DESC LIMIT 1),
                ''
            ) AS last_message_preview
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.id
    """
    params: List[Any] = []
    if search.strip():
        like = f"%{search.strip()}%"
        query += """
            WHERE c.title LIKE ?
               OR EXISTS (
                   SELECT 1 FROM messages m3
                   WHERE m3.conversation_id = c.id AND m3.content LIKE ?
               )
        """
        params.extend([like, like])

    query += " GROUP BY c.id ORDER BY c.updated_at DESC"
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        result = []
        for r in rows:
            preview = (r["last_message_preview"] or "").replace("\n", " ").strip()
            if len(preview) > 140:
                preview = preview[:137] + "..."
            result.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "message_count": r["message_count"],
                    "last_message_preview": preview,
                }
            )
        return result


def get_conversation(conv_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conv_id,),
        ).fetchone()
        if not row:
            return None
        msgs = conn.execute(
            """
            SELECT id, conversation_id, role, content, metadata_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC
            """,
            (conv_id,),
        ).fetchall()
        parsed_msgs = []
        for m in msgs:
            meta = None
            if m["metadata_json"]:
                try:
                    meta = json.loads(m["metadata_json"])
                except json.JSONDecodeError:
                    meta = None
            parsed_msgs.append(
                {
                    "id": m["id"],
                    "conversation_id": m["conversation_id"],
                    "role": m["role"],
                    "content": m["content"],
                    "metadata": meta,
                    "created_at": m["created_at"],
                }
            )
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": parsed_msgs,
        }


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    metadata: Optional[Dict[str, Any]] = None,
    msg_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    mid = msg_id or str(uuid.uuid4())
    now = utc_now_iso()
    meta_str = json.dumps(metadata) if metadata is not None else None
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (mid, conversation_id, role, content, meta_str, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
    return {
        "id": mid,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "metadata": metadata,
        "created_at": now,
    }


def update_conversation_title(conv_id: str, title: str, db_path: Optional[Path] = None) -> None:
    clean = title.strip()[:120] or "Healthcare Consultation"
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (clean, utc_now_iso(), conv_id),
        )


def delete_last_assistant_message(conversation_id: str, db_path: Optional[Path] = None) -> Optional[str]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id FROM messages
            WHERE conversation_id = ? AND role = 'assistant'
            ORDER BY created_at DESC LIMIT 1
            """,
            (conversation_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
        return row["id"]


def delete_conversation(conv_id: str, db_path: Optional[Path] = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        return cur.rowcount > 0


def clear_all_conversations(db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM conversations")
        return cur.rowcount


# ---------------------------------------------------------------------------
# Symptom Assessments
# ---------------------------------------------------------------------------

def save_symptom_assessment(record: Dict[str, Any], db_path: Optional[Path] = None) -> Dict[str, Any]:
    aid = record.get("id") or str(uuid.uuid4())
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO symptom_assessments (
                id, age_group, symptoms, duration, severity, additional_info,
                summary_text, educational_guidance, warning_signs_json,
                recommended_care, reasoning_explanation, follow_up_questions_json,
                provider_used, model_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid,
                record["age_group"],
                record["symptoms"],
                record["duration"],
                record["severity"],
                record.get("additional_info", ""),
                record["summary_text"],
                record["educational_guidance"],
                json.dumps(record.get("warning_signs", [])),
                record["recommended_care"],
                record["reasoning_explanation"],
                json.dumps(record.get("follow_up_questions", [])),
                record.get("provider_used", ""),
                record.get("model_used", ""),
                now,
            ),
        )
    return {**record, "id": aid, "created_at": now}


def list_symptom_assessments(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM symptom_assessments ORDER BY created_at DESC"
        ).fetchall()
        results = []
        for r in rows:
            results.append(
                {
                    "id": r["id"],
                    "age_group": r["age_group"],
                    "symptoms": r["symptoms"],
                    "duration": r["duration"],
                    "severity": r["severity"],
                    "additional_info": r["additional_info"] or "",
                    "summary_text": r["summary_text"],
                    "educational_guidance": r["educational_guidance"],
                    "warning_signs": json.loads(r["warning_signs_json"] or "[]"),
                    "recommended_care": r["recommended_care"],
                    "reasoning_explanation": r["reasoning_explanation"],
                    "follow_up_questions": json.loads(r["follow_up_questions_json"] or "[]"),
                    "provider_used": r["provider_used"] or "",
                    "model_used": r["model_used"] or "",
                    "created_at": r["created_at"],
                }
            )
        return results


# ---------------------------------------------------------------------------
# Wellness Records
# ---------------------------------------------------------------------------

def create_wellness_record(data: Dict[str, Any], db_path: Optional[Path] = None) -> Dict[str, Any]:
    wid = str(uuid.uuid4())
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO wellness_records (
                id, record_date, sleep_hours, hydration_liters,
                activity_minutes, mood, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                wid,
                data["record_date"],
                float(data["sleep_hours"]),
                float(data["hydration_liters"]),
                int(data["activity_minutes"]),
                data["mood"],
                data.get("notes", ""),
                now,
                now,
            ),
        )
    return {**data, "id": wid, "created_at": now, "updated_at": now}


def list_wellness_records(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM wellness_records ORDER BY record_date DESC, created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def update_wellness_record(wid: str, data: Dict[str, Any], db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM wellness_records WHERE id = ?", (wid,)).fetchone()
        if not existing:
            return None
        conn.execute(
            """
            UPDATE wellness_records
            SET record_date = ?, sleep_hours = ?, hydration_liters = ?,
                activity_minutes = ?, mood = ?, notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                data["record_date"],
                float(data["sleep_hours"]),
                float(data["hydration_liters"]),
                int(data["activity_minutes"]),
                data["mood"],
                data.get("notes", ""),
                now,
                wid,
            ),
        )
        updated = conn.execute("SELECT * FROM wellness_records WHERE id = ?", (wid,)).fetchone()
        return dict(updated)


def delete_wellness_record(wid: str, db_path: Optional[Path] = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM wellness_records WHERE id = ?", (wid,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Feedback & Full Local Data Deletion
# ---------------------------------------------------------------------------

def save_feedback(
    message_id: str,
    conversation_id: str,
    rating: str,
    comment: str = "",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    fid = str(uuid.uuid4())
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO feedback (id, message_id, conversation_id, rating, comment, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (fid, message_id, conversation_id, rating, comment, now),
        )
    return {
        "id": fid,
        "message_id": message_id,
        "conversation_id": conversation_id,
        "rating": rating,
        "comment": comment,
        "created_at": now,
    }


def delete_all_personal_data(db_path: Optional[Path] = None) -> Dict[str, int]:
    with get_connection(db_path) as conn:
        conv_count = conn.execute("DELETE FROM conversations").rowcount
        assess_count = conn.execute("DELETE FROM symptom_assessments").rowcount
        wellness_count = conn.execute("DELETE FROM wellness_records").rowcount
        feedback_count = conn.execute("DELETE FROM feedback").rowcount
        return {
            "conversations_deleted": conv_count,
            "assessments_deleted": assess_count,
            "wellness_records_deleted": wellness_count,
            "feedback_deleted": feedback_count,
        }
