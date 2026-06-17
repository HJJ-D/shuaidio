"""Phase 4.2c Step 5 端到端烟雾测试。

验证：
    1. 显式 track_id 调用 → user_events 写入 + tracks.excluded=TRUE
    2. 空 track_id + 上下文有候选 → 自动推断 top-1 candidate
    3. 空 track_id + 无上下文 → 返回错误说明
    4. 不存在的 track_id → 返回错误说明
    5. search_by_vibe 之后再 dislike → 被标 excluded 的歌不再出现在新检索结果里

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_dislike.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage, ToolMessage

from src.agent.state_context import (
    reset_current_state,
    set_current_state,
)
from src.agent.tools import dislike_recommendation, search_by_vibe
from src.db.connection import conn_ctx


def _get_track_info(track_id: str) -> tuple[bool, bool]:
    """返回 (exists_in_tracks, is_excluded)"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT excluded FROM tracks WHERE track_id = %s;", (track_id,))
        row = cur.fetchone()
    if row is None:
        return False, False
    return True, bool(row[0])


def _count_dislike_events(track_id: str) -> int:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM user_events WHERE track_id = %s AND action = 'dislike';",
            (track_id,),
        )
        return cur.fetchone()[0]


def _pick_two_existing_track_ids() -> tuple[str, str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id FROM tracks WHERE excluded = FALSE LIMIT 2;"
        )
        rows = cur.fetchall()
    return rows[0][0], rows[1][0]


def _undo_dislike(track_id: str) -> None:
    """清理：恢复 excluded=FALSE + 删 dislike 事件，方便重复跑测试。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE tracks SET excluded = FALSE, excluded_at = NULL WHERE track_id = %s;",
            (track_id,),
        )
        cur.execute(
            "DELETE FROM user_events WHERE track_id = %s AND action = 'dislike';",
            (track_id,),
        )


async def main() -> int:
    tid_a, tid_b = _pick_two_existing_track_ids()
    print(f"用 track_a={tid_a}, track_b={tid_b} 测试\n")

    # 清理上次残留
    _undo_dislike(tid_a)
    _undo_dislike(tid_b)

    # ----- 用例 1: 显式 track_id -----
    print("--- 用例 1: 显式 track_id ---")
    result = await dislike_recommendation.ainvoke(
        {"track_id": tid_a, "reason": "测试理由"}
    )
    print(f"  返回: {result}")
    exists, excluded = _get_track_info(tid_a)
    n = _count_dislike_events(tid_a)
    assert exists and excluded, f"tid_a 应该 excluded=TRUE, 但 {exists}/{excluded}"
    assert n == 1, f"应该有 1 条 dislike 事件，实际 {n}"
    print(f"  ✓ excluded=TRUE，user_events 1 条\n")

    # ----- 用例 2: 空 track_id + 上下文有候选（推断 top-1）-----
    print("--- 用例 2: 空 track_id + 上下文有 recommend_like 输出 → 自动推断 top-1 ---")
    # 模拟 graph 设置 state 的过程：构造一条假 ToolMessage 含候选
    fake_tool_output = (
        f"[0.823] FakeArtist — FakeTitle  (id={tid_b}, new=true)\n"
        f"[0.700] OtherArtist — Other  (id=fakeskip, new=true)"
    )
    state = {
        "messages": [
            HumanMessage(content="给我推荐"),
            ToolMessage(
                name="recommend_like",
                tool_call_id="fake_call_1",
                content=fake_tool_output,
            ),
        ],
    }
    token = set_current_state(state)
    try:
        result = await dislike_recommendation.ainvoke({"reason": "不太合"})
        print(f"  返回: {result}")
        exists, excluded = _get_track_info(tid_b)
        n = _count_dislike_events(tid_b)
        assert exists and excluded, f"tid_b 应该 excluded=TRUE"
        assert n == 1, f"应该有 1 条 dislike 事件"
        print(f"  ✓ 推断 top-1={tid_b}，正确标记\n")
    finally:
        reset_current_state(token)

    # ----- 用例 3: 空 track_id + 无 state → 报错 -----
    print("--- 用例 3: 空 track_id + 无 state 上下文 → 返回错误 ---")
    result = await dislike_recommendation.ainvoke({})
    print(f"  返回: {result}")
    assert "无法确定" in result or "无法" in result
    print(f"  ✓ 正确返回错误说明\n")

    # ----- 用例 4: 显式但不存在的 track_id → 报错 -----
    print("--- 用例 4: 不存在的 track_id → 返回错误 ---")
    fake_id = "thisisafaketrackid000000"
    result = await dislike_recommendation.ainvoke({"track_id": fake_id})
    print(f"  返回: {result}")
    assert "不在本地" in result or "无法标记" in result
    print(f"  ✓ 正确拒绝\n")

    # ----- 用例 5: dislike 后 search_by_vibe 不再返回 -----
    print("--- 用例 5: dislike 后 search_by_vibe 不再返回（excluded 过滤生效）---")
    print(f"  对 tid_a={tid_a} 做 dislike（用例 1 已做），现在搜索一个常见 vibe...")
    raw = search_by_vibe.invoke({"query": "warm acoustic folk", "top_k": 30})
    returned_ids = []
    for line in str(raw).splitlines():
        if "id=" in line:
            tid = line.split("id=", 1)[1].split(",", 1)[0].rstrip(")").strip()
            returned_ids.append(tid)
    print(f"  搜出 {len(returned_ids)} 首")
    assert tid_a not in returned_ids, (
        f"tid_a={tid_a} 不应该出现在 search_by_vibe 结果里（已 excluded），"
        f"但返回了 {returned_ids[:5]}..."
    )
    assert tid_b not in returned_ids, (
        f"tid_b={tid_b} 不应该出现在 search_by_vibe 结果里（已 excluded）"
    )
    print(f"  ✓ excluded 的两首歌都没出现\n")

    # ----- 清理 -----
    print("清理测试数据...")
    _undo_dislike(tid_a)
    _undo_dislike(tid_b)
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
