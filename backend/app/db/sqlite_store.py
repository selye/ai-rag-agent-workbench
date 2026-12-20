from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/workbench.db")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """
    事务作用域上下文管理器：
    - 进入 with 时打开连接
    - 正常退出自动 commit
    - 发生任何异常自动 rollback，防止脏事务残留
    - 无论成功失败，finally 里一定关闭连接，防止连接泄漏
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # 让查询结果可以像 dict 一样按列名取值
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """初始化会话表、消息表，并在 (session_id, created_at) 上建立联合索引。"""
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # 联合索引：按 session_id 查消息并按 created_at 排序时，直接走索引避免全表扫描
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_session_time
            ON chat_messages (session_id, created_at)
            """
        )


def ensure_session(session_id: str, title: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_sessions (id, title) VALUES (?, ?)",
            (session_id, title[:40]),
        )


def save_message(session_id: str, role: str, content: str) -> None:
    with get_conn() as conn:
        conn.execute(
             "INSERT INTO chat_messages (session_id, role, content) VALUES (?, ?, ?)",
             (session_id, role, content),
        )


def get_recent_messages(session_id: str, limit: int = 10) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return list(reversed([{"role":row["role"], "content": row["content"]} for row in rows]))     

