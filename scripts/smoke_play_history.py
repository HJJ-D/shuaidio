"""Phase 4.2c Step 4a 端到端烟雾测试。

验证：
    1. POST /api/events/play 写一行到 play_history
    2. completion_ratio 是 generated column，自动算
    3. FK 违反时返回 404
    4. 同一首歌循环播放 → 多条记录（这是预期的偏好信号）

不需要起 uvicorn —— 用 FastAPI TestClient 直接打。

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_play_history.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Win UTF-8 兜底
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 避免触发 main.py 完整 lifespan（CLAP 加载 / Postgres saver）— 直接挂路由
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.events import router as events_router
from src.db.connection import conn_ctx


def _pick_existing_track_id() -> str:
    """随便取一个已存在的 track_id 做测试。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT track_id FROM tracks WHERE excluded = FALSE LIMIT 1;")
        row = cur.fetchone()
    if not row:
        raise RuntimeError("tracks 表为空")
    return row[0]


def _count_play_history(track_id: str) -> int:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM play_history WHERE track_id = %s;", (track_id,))
        return cur.fetchone()[0]


def _cleanup(track_id: str) -> None:
    """删本次测试 insert 的行（用 vibe_query=__smoke_test__ 标识）。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM play_history WHERE vibe_query = '__smoke_test__';"
        )


def main() -> int:
    app = FastAPI()
    app.include_router(events_router, prefix="/api")
    client = TestClient(app)

    tid = _pick_existing_track_id()
    print(f"用 track_id={tid} 做测试\n")

    before = _count_play_history(tid)
    print(f"--- 用例 1: 正常播放（听完）---")
    now = datetime.now(timezone.utc)
    payload = {
        "track_id": tid,
        "started_at": now.isoformat(),
        "played_ms": 200_000,
        "duration_ms": 240_000,
        "source": "liked_songs",
        "vibe_query": "__smoke_test__",
    }
    resp = client.post("/api/events/play", json=payload)
    print(f"  status={resp.status_code} body={resp.json()}")
    assert resp.status_code == 201
    body = resp.json()
    assert body["id"] > 0
    expected_ratio = 200_000 / 240_000
    assert abs(body["completion_ratio"] - expected_ratio) < 1e-4, (
        f"completion_ratio 不对: {body['completion_ratio']} vs {expected_ratio}"
    )
    print(f"  ✓ completion_ratio={body['completion_ratio']:.4f} 符合预期 {expected_ratio:.4f}\n")

    print(f"--- 用例 2: 跳过（played < 20%）---")
    payload2 = {
        "track_id": tid,
        "started_at": (now + timedelta(seconds=10)).isoformat(),
        "played_ms": 15_000,
        "duration_ms": 240_000,
        "source": "recommendation",
        "vibe_query": "__smoke_test__",
    }
    resp = client.post("/api/events/play", json=payload2)
    print(f"  status={resp.status_code} body={resp.json()}")
    assert resp.status_code == 201
    assert resp.json()["completion_ratio"] < 0.1
    print(f"  ✓ 跳过事件已记录\n")

    print(f"--- 用例 3: 循环播放（同一 track_id 多次）---")
    for i in range(3):
        payload_i = {
            **payload,
            "started_at": (now + timedelta(seconds=30 + 60 * i)).isoformat(),
        }
        resp = client.post("/api/events/play", json=payload_i)
        assert resp.status_code == 201
    after = _count_play_history(tid)
    print(f"  before={before}, after={after}, 新增 {after - before} 条")
    assert after - before == 5, f"预期新增 5 条，实际 {after - before}"
    print(f"  ✓ 循环播放产生多条记录（偏好信号）\n")

    print(f"--- 用例 4: duration_ms=None（流派电台等场景）---")
    payload4 = {
        "track_id": tid,
        "started_at": (now + timedelta(seconds=300)).isoformat(),
        "played_ms": 45_000,
        "source": "queue",
        "vibe_query": "__smoke_test__",
    }
    resp = client.post("/api/events/play", json=payload4)
    print(f"  status={resp.status_code} body={resp.json()}")
    assert resp.status_code == 201
    assert resp.json()["completion_ratio"] is None
    print(f"  ✓ duration 未知时 completion_ratio=None\n")

    print(f"--- 用例 5: FK 违反（不存在的 track_id）→ 期待 404 ---")
    payload5 = {
        "track_id": "fakefakefakefakefakefake",
        "started_at": now.isoformat(),
        "played_ms": 1000,
    }
    resp = client.post("/api/events/play", json=payload5)
    print(f"  status={resp.status_code} body={resp.json()}")
    assert resp.status_code == 404
    print(f"  ✓ FK 违反正确返回 404\n")

    print(f"--- 用例 6: 字段校验（played_ms 超过 8h）→ 期待 422 ---")
    payload6 = {
        "track_id": tid,
        "started_at": now.isoformat(),
        "played_ms": 9 * 3600 * 1000,
    }
    resp = client.post("/api/events/play", json=payload6)
    print(f"  status={resp.status_code}")
    assert resp.status_code == 422
    print(f"  ✓ Pydantic 校验拦截了异常大的 played_ms\n")

    print(f"--- 用例 7: 聚合查询验证（近 1 分钟 GROUP BY track_id）---")
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT track_id, COUNT(*) AS play_count,
                   AVG(completion_ratio) AS avg_completion
            FROM play_history
            WHERE vibe_query = '__smoke_test__'
            GROUP BY track_id;
            """
        )
        for tid_r, count, avg_cr in cur.fetchall():
            avg_str = f"{avg_cr:.3f}" if avg_cr is not None else "None"
            print(f"  {tid_r[:12]}...: {count} 次播放，平均完成率 {avg_str}")

    print(f"\n清理测试数据...")
    _cleanup(tid)
    print(f"全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
