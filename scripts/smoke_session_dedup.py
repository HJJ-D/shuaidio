"""Phase 4.3 Step 1 烟雾测试 — 中期-A session 去重 + 24h 冷却。

验证：
    1. session_recommended_ids：search_by_vibe 同 query 两次，第二次结果不含第一次 top-K
    2. session_played_ids：模拟 play_song 后再 search_by_vibe，结果不含已播 track
    3. 跨 state（模拟跨 thread）：清空 state，旧的 session_*_ids 不再生效
    4. cooldown：往 play_history 写一条 24h 内 early-skip，search_by_vibe 不再返回它
    5. exclusion set 空时 SQL 仍能正常工作（不会因 != ALL(ARRAY[]::text[]) 报错）

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_session_dedup.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent.state_context import reset_current_state, set_current_state
from src.agent.tools import search_by_vibe
from src.db.connection import conn_ctx
from src.services.memory.cooldown import get_recent_skipped_ids, invalidate_cache


def _parse_ids_from_result(text: str) -> list[str]:
    """从 search_by_vibe 输出抽 track_id（避免 import candidates 形成循环依赖测试）。"""
    from src.agent.candidates import parse_candidates

    return [c["track_id"] for c in parse_candidates(text)]


def case_1_session_recommended_filter():
    """同一 state 内连续两次 search_by_vibe，第二次结果不含第一次返回的 ID。"""
    print("\n[1] session_recommended_ids 去重")
    query = "warm acoustic guitar rainy afternoon"
    state = {"session_played_ids": [], "session_recommended_ids": []}
    token = set_current_state(state)
    try:
        r1 = search_by_vibe.invoke({"query": query, "top_k": 5})
        ids1 = _parse_ids_from_result(r1)
        assert ids1, f"第一次检索应有结果：{r1!r}"
        print(f"  第一次 top-5: {ids1}")

        # 模拟 executor 把候选追加到 state
        state["session_recommended_ids"] = list(ids1)

        r2 = search_by_vibe.invoke({"query": query, "top_k": 5})
        ids2 = _parse_ids_from_result(r2)
        print(f"  第二次 top-5: {ids2}")

        overlap = set(ids1) & set(ids2)
        assert not overlap, f"第二次应不含第一次任何 ID，重合：{overlap}"
        print(f"  ✓ 重合为空 ({len(ids1)} vs {len(ids2)})")
    finally:
        reset_current_state(token)


def case_2_session_played_filter():
    """state 里 session_played_ids 有值时，search_by_vibe 也排除它们。"""
    print("\n[2] session_played_ids 同样被过滤")
    query = "warm acoustic guitar rainy afternoon"

    # 先在空 state 下取第一次 top-3，模拟其中第一首被播
    empty_state = {"session_played_ids": [], "session_recommended_ids": []}
    token = set_current_state(empty_state)
    try:
        r0 = search_by_vibe.invoke({"query": query, "top_k": 3})
        ids0 = _parse_ids_from_result(r0)
        assert ids0, f"基线检索应有结果：{r0!r}"
        played = ids0[0]
    finally:
        reset_current_state(token)

    state = {"session_played_ids": [played], "session_recommended_ids": []}
    token = set_current_state(state)
    try:
        r1 = search_by_vibe.invoke({"query": query, "top_k": 3})
        ids1 = _parse_ids_from_result(r1)
        assert played not in ids1, f"已播 {played} 仍出现在结果：{ids1}"
        print(f"  ✓ 已播 {played} 已剔除")
    finally:
        reset_current_state(token)


def case_3_cross_state_isolation():
    """换一个 state，旧的 session_*_ids 不再生效（模拟跨 thread 重新干净）。"""
    print("\n[3] 不同 state 之间互不影响")
    query = "warm acoustic guitar rainy afternoon"
    # 第一个 state 跑一次拿基线
    s1 = {"session_played_ids": [], "session_recommended_ids": []}
    token = set_current_state(s1)
    try:
        r1 = search_by_vibe.invoke({"query": query, "top_k": 5})
        ids1 = _parse_ids_from_result(r1)
    finally:
        reset_current_state(token)

    # 第二个 state 干净（模拟新 thread）— 应该看到同样 top-5
    s2 = {"session_played_ids": [], "session_recommended_ids": []}
    token = set_current_state(s2)
    try:
        r2 = search_by_vibe.invoke({"query": query, "top_k": 5})
        ids2 = _parse_ids_from_result(r2)
    finally:
        reset_current_state(token)

    assert ids1 == ids2, f"干净 state 应返回相同结果\n  s1={ids1}\n  s2={ids2}"
    print(f"  ✓ 两次干净 state 结果一致 ({len(ids1)} 首)")


def case_4_cooldown_24h():
    """往 play_history 写一条早跳记录，cooldown 应让 search_by_vibe 排除它。"""
    print("\n[4] 24h 内 early-skip 进入 cooldown")
    query = "warm acoustic guitar rainy afternoon"

    state = {"session_played_ids": [], "session_recommended_ids": []}
    token = set_current_state(state)
    try:
        r0 = search_by_vibe.invoke({"query": query, "top_k": 3})
        ids0 = _parse_ids_from_result(r0)
        assert ids0, "基线应有结果"
        target = ids0[0]
    finally:
        reset_current_state(token)

    # 插一条 1 小时前的早跳记录（completion_ratio = 30/240 = 0.125 < 0.25）
    started = datetime.now(timezone.utc) - timedelta(hours=1)
    inserted_id = None
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO play_history (track_id, started_at, played_ms, duration_ms, source)
            VALUES (%s, %s, %s, %s, 'liked_songs')
            RETURNING id;
            """,
            (target, started, 30_000, 240_000),
        )
        inserted_id = cur.fetchone()[0]

    try:
        invalidate_cache()
        skipped = get_recent_skipped_ids()
        assert target in skipped, f"cooldown 应包含 {target}：{list(skipped)[:5]}"
        print(f"  cooldown ids 含 {target}：✓")

        token = set_current_state(state)
        try:
            r1 = search_by_vibe.invoke({"query": query, "top_k": 3})
            ids1 = _parse_ids_from_result(r1)
        finally:
            reset_current_state(token)

        assert target not in ids1, f"cooldown 应剔除 {target}，实际结果：{ids1}"
        print(f"  ✓ search_by_vibe 已剔除 cooldown 中的 {target}")
    finally:
        # 清理：删除注入的 play_history 行
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM play_history WHERE id = %s;", (inserted_id,))
        invalidate_cache()


def case_5_empty_exclusion():
    """exclusion 全空时 SQL 仍正常（防御 != ALL(ARRAY[]::text[]) 边界）。"""
    print("\n[5] exclusion 集合为空时也能正常检索")
    invalidate_cache()
    # 不 set_current_state（contextvar 默认 None）— build_exclusion_set 应返回 cooldown 集合
    r = search_by_vibe.invoke({"query": "soft piano lullaby", "top_k": 3})
    ids = _parse_ids_from_result(r)
    assert ids, f"基础检索应有结果：{r!r}"
    print(f"  ✓ 空 exclusion + 无 state 时仍返回 {len(ids)} 首")


def main():
    print("=" * 60)
    print("Phase 4.3 Step 1 smoke — 中期-A session 去重 + cooldown")
    print("=" * 60)

    case_1_session_recommended_filter()
    case_2_session_played_filter()
    case_3_cross_state_isolation()
    case_4_cooldown_24h()
    case_5_empty_exclusion()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过")


if __name__ == "__main__":
    main()
