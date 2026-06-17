"""PostgreSQL 连接辅助。

读取 .env 中的 POSTGRES_* 变量，返回 psycopg2 连接。
注册 pgvector 类型适配器，让 VECTOR 列可以直接读写 numpy 数组。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from psycopg2.extensions import connection as PgConnection

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

# 「用户曲库」判定（2026-06-06）：用 in_liked_songs=TRUE（当前 Liked Songs 成员），
# 不再用 source。原因：source 只记进库来源，会把"推荐引入但用户后来收藏了"的歌误排除
# （曾有 217 首 shown 中 3 首实为收藏被漏掉）。search_by_vibe / 感知轴归一化 /
# 未来 Phase 3 聚类统一用 `tracks.in_liked_songs = TRUE`。旧常量 LIBRARY_SOURCES 已退役。


def _dsn() -> dict:
    return {
        "host": os.environ.get("POSTGRES_HOST", "localhost"),
        "port": int(os.environ.get("POSTGRES_PORT", "5432")),
        "dbname": os.environ.get("POSTGRES_DB", "mooddj"),
        "user": os.environ.get("POSTGRES_USER", "mooddj"),
        "password": os.environ.get("POSTGRES_PASSWORD", ""),
    }


def get_dsn_url() -> str:
    """返回 psycopg3 / langgraph-checkpoint-postgres 用的 URL 形式 DSN。

    格式：postgresql://user:pass@host:port/dbname
    """
    d = _dsn()
    return (
        f"postgresql://{d['user']}:{d['password']}"
        f"@{d['host']}:{d['port']}/{d['dbname']}"
    )


def get_conn(register_pgvector: bool = True) -> PgConnection:
    """返回新连接。

    register_pgvector=False 用于首次建库（vector 扩展还没装时，
    register_vector 会因 type 不存在而失败）。
    """
    conn = psycopg2.connect(**_dsn())
    if register_pgvector:
        register_vector(conn)
    return conn


@contextmanager
def conn_ctx(register_pgvector: bool = True) -> Iterator[PgConnection]:
    """with conn_ctx() as conn: ... 退出时自动 commit/rollback + close。"""
    conn = get_conn(register_pgvector=register_pgvector)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
