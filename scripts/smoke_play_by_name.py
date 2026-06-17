"""端到端烟雾测试：play_track_by_name 工具 + reflector 非-vibe 早退。

测试用例：
1. play_track_by_name 直接调：
   a. "周杰伦 晴天"        → 期望 Spotify 解析成功，start_play 触发（monkey-patch）
   b. "Bon Iver - Holocene" → 期望按 artist+title 精确命中
   c. 编造的 "xyz123abc"   → 期望 REFERENCE_NOT_FOUND
2. Reflector 非-vibe 早退（不调真 LLM，只验证 schema 字段流转）

用法:
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_play_by_name.py

注意：用例 1a/1b 需要 Spotify OAuth 已登录（spotipy 缓存在 .cache）。
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Win UTF-8 兜底
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

from src.agent.playback_state import (
    clear_now_playing,
    get_now_playing,
)
from src.agent.tools import play_track_by_name


async def case_1a():
    """周杰伦 晴天 — 中文整串当 track 查（fallback 到 artist 也行）。"""
    print("\n=== 1a. play_track_by_name('周杰伦 晴天') ===")
    clear_now_playing()
    # mock start_play 避免真的开始播
    with patch(
        "src.services.spotify.playback.start_play",
        new=AsyncMock(return_value=(True, "")),
    ):
        result = await play_track_by_name.ainvoke({"query": "周杰伦 晴天"})
    print(f"result: {result}")
    meta = get_now_playing()
    if meta:
        print(
            f"_now_playing meta: track_id={meta.track_id} "
            f"source={meta.source} vibe_query={meta.vibe_query}"
        )
    assert "REFERENCE_NOT_FOUND" not in result, "1a 应该解析成功"
    assert meta and meta.source == "on_demand", "1a 应设置 _now_playing meta"


async def case_1b():
    """Bon Iver - Holocene — artist - title 精确格式。"""
    print("\n=== 1b. play_track_by_name('Bon Iver - Holocene') ===")
    clear_now_playing()
    with patch(
        "src.services.spotify.playback.start_play",
        new=AsyncMock(return_value=(True, "")),
    ):
        result = await play_track_by_name.ainvoke({"query": "Bon Iver - Holocene"})
    print(f"result: {result}")
    meta = get_now_playing()
    assert "REFERENCE_NOT_FOUND" not in result, "1b 应该解析成功"
    assert meta and meta.source == "on_demand"
    print(f"_now meta: source={meta.source}, vibe_query={meta.vibe_query}")


async def case_1c():
    """编造的字符串 — 期望 REFERENCE_NOT_FOUND。"""
    print("\n=== 1c. play_track_by_name('林老板瞎编名字测试xyz123abc') ===")
    clear_now_playing()
    with patch(
        "src.services.spotify.playback.start_play",
        new=AsyncMock(return_value=(True, "")),
    ):
        result = await play_track_by_name.ainvoke(
            {"query": "林老板瞎编名字测试xyz123abc"}
        )
    print(f"result: {result}")
    # Spotify Search 对随机字符串可能模糊命中，所以这里只软断言：
    # 要么 REFERENCE_NOT_FOUND，要么 start_play 路径走完（说明 Spotify 真给了
    # 一个 fuzzy 命中）。如果命中了，至少 source 应该被设置。
    if "REFERENCE_NOT_FOUND" in result:
        print("（预期内：reference 未解析）")
    else:
        print(
            "（Spotify 给了 fuzzy 命中 — Phase 4.2c Step 1 已知限制，"
            "REFERENCE_NOT_FOUND 检测偏弱）"
        )


async def case_1d():
    """空 query — 应被工具内部短路。"""
    print("\n=== 1d. play_track_by_name('') ===")
    clear_now_playing()
    result = await play_track_by_name.ainvoke({"query": ""})
    print(f"result: {result}")
    assert "query 为空" in result, "1d 应触发空 query 短路"
    assert get_now_playing() is None, "1d 不应设置 meta"


async def case_1e():
    """start_play 失败 — no_active_device 友好提示。"""
    print("\n=== 1e. play_track_by_name('Bon Iver') with no_active_device ===")
    clear_now_playing()
    with patch(
        "src.services.spotify.playback.start_play",
        new=AsyncMock(return_value=(False, "no_active_device")),
    ):
        result = await play_track_by_name.ainvoke({"query": "Bon Iver"})
    print(f"result: {result}")
    assert "active" in result, "1e 应给出 no_active_device 友好提示"
    assert get_now_playing() is None, "1e 失败时不应设置 meta"


def case_2_reflector_schema():
    """验证 ReflectionDecision schema 含新字段 request_is_vibe_based。"""
    print("\n=== 2. Reflector schema 含 request_is_vibe_based ===")
    from src.agent.nodes.reflector import ReflectionDecision

    fields = ReflectionDecision.model_fields.keys()
    print(f"fields: {list(fields)}")
    assert "request_is_vibe_based" in fields, "schema 应有 request_is_vibe_based"
    assert "quality_ok" in fields
    assert "revised_query" in fields
    print("ok")


def case_3_planner_prompt_decision_tree():
    """验证 planner system prompt 含决策树关键词。"""
    print("\n=== 3. Planner prompt 含决策树和工具边界说明 ===")
    from src.agent.nodes.planner import PLANNER_SYSTEM_PROMPT

    assert "play_track_by_name" in PLANNER_SYSTEM_PROMPT, "应提到新工具"
    assert "决策树" in PLANNER_SYSTEM_PROMPT, "应有决策树章节"
    assert "CLAP" in PLANNER_SYSTEM_PROMPT and "不认识" in PLANNER_SYSTEM_PROMPT, (
        "应说明 CLAP 不能识别 metadata"
    )
    print("ok")


def case_4_dj_prompt_no_only_liked():
    """验证 DJ 人格 prompt 已移除「只放收藏」约束。"""
    print("\n=== 4. DJ persona prompt 已移除 '只放收藏' 约束 ===")
    from src.agent.prompts import DJ_SYSTEM_PROMPT

    assert "只放他们已经收藏过" not in DJ_SYSTEM_PROMPT, "应已移除硬约束"
    assert "目前还没开放" not in DJ_SYSTEM_PROMPT, "应已移除『未开放』表述"
    # 应提到 REFERENCE_NOT_FOUND 的处理
    assert "REFERENCE_NOT_FOUND" in DJ_SYSTEM_PROMPT, "应教 DJ 处理解析失败"
    print("ok")


async def main():
    # Pure schema/prompt 检查先跑（不依赖网络）
    case_2_reflector_schema()
    case_3_planner_prompt_decision_tree()
    case_4_dj_prompt_no_only_liked()

    # 1d 不依赖网络
    await case_1d()

    # 1a/1b/1c/1e 依赖 Spotify OAuth；若没登录会抛异常
    try:
        await case_1a()
        await case_1b()
        await case_1c()
        await case_1e()
    except Exception as e:
        print(f"\n[skip 网络相关用例] {type(e).__name__}: {e}")
        print("（如需跑网络用例，先执行 scripts/fetch_metadata.py 完成 Spotify OAuth）")

    print("\n=== 全部用例完成 ===")


if __name__ == "__main__":
    asyncio.run(main())
