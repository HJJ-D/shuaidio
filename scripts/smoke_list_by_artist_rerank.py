"""Phase 5 烟雾测试 — list_by_artist 的 LLM 召回 + Spotify 验证。

新流程（2026-06-07 重做）：LLM 按画像召回某艺人本人的歌 → Spotify 验证存在性
→ 剔黑名单 → 取 top_k → 不足用热门榜补齐。本脚本验证：

    1. generate_artist_candidates：返回该艺人歌名（artist 字段填规范名、去重、≤n）
    2. generate_artist_candidates(profile=None)：无画像降级，仍能产出
    3.（可选，--live）真实跑 list_by_artist，看 LLM 召回 + 验证后的最终队列

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_list_by_artist_rerank.py
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_list_by_artist_rerank.py --live 陈奕迅
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from src.services.recommendation.artist_candidates import generate_artist_candidates
from src.services.recommendation.user_profile import UserProfile


# ---------------------------------------------------------------------------
# fake profile
# ---------------------------------------------------------------------------
def _fake_profile() -> UserProfile:
    """偏温暖放松口味的画像（不走 DB，纯字段）。"""
    return UserProfile(
        top_artists=[("Eason Chan", 12), ("Faye Wong", 8)],
        top_genres=[("cantopop", 20), ("mandopop", 14)],
        top_completed_tracks=["富士山下", "红玫瑰", "好久不见"],
        derived_vibe_label="WARM · MELLOW · CALM",
        avg_warmth=0.74,
        avg_density=0.40,
        avg_tension=0.25,
        avg_brightness=0.42,
        active_hours=[22, 23, 0],
        recent_disliked_tracks=[],
        centroid_embedding=np.zeros(512, dtype=np.float32),
        disliked_track_ids=set(),
        sample_count=44,
        window_days=7,
    )


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def case_1_generate_with_profile():
    print("\n[1] generate_artist_candidates('陈奕迅', profile, n=12)")
    cands = generate_artist_candidates("陈奕迅", _fake_profile(), n=12)
    print(f"  返回 {len(cands)} 首:")
    for c in cands[:12]:
        print(f"    {c.artist} — {c.title}")
    assert cands, "应至少召回几首"
    assert len(cands) <= 12, "不应超过 n"
    assert all(c.artist == "陈奕迅" for c in cands), "artist 字段应统一填规范名"
    titles = [c.title.lower() for c in cands]
    assert len(titles) == len(set(titles)), "歌名应去重"
    print("  ✓")


def case_2_generate_no_profile():
    print("\n[2] generate_artist_candidates('林俊杰', profile=None, n=8) 无画像降级")
    cands = generate_artist_candidates("林俊杰", None, n=8)
    print(f"  返回 {len(cands)} 首:")
    for c in cands[:8]:
        print(f"    {c.artist} — {c.title}")
    assert cands, "无画像也应能按代表性产出"
    assert all(c.artist == "林俊杰" for c in cands)
    print("  ✓")


def case_3_empty_artist():
    print("\n[3] 空艺人名 → 返回 []（不调 LLM）")
    assert generate_artist_candidates("", _fake_profile(), n=8) == []
    print("  ✓")


def case_live(artist: str):
    print(f"\n[live] 真实 list_by_artist('{artist}')：LLM 召回 + Spotify 验证 + 兜底")
    import asyncio

    from src.agent.tools import list_by_artist

    out = asyncio.run(list_by_artist.ainvoke({"artist": artist, "top_k": 8}))
    print("  ----- 最终队列 -----")
    print(out)
    print("  --------------------")
    assert "REFERENCE_NOT_FOUND" not in out, "知名艺人不应判定为未找到"
    assert out.count("(id=") >= 1, "应至少返回 1 首带 id 的候选"


def main():
    args = sys.argv[1:]
    print("=" * 60)
    print("Phase 5 smoke — list_by_artist LLM 召回 + 验证")
    print("=" * 60)

    if args and args[0] == "--live":
        artist = args[1] if len(args) > 1 else "陈奕迅"
        case_live(artist)
        return

    case_1_generate_with_profile()
    case_2_generate_no_profile()
    case_3_empty_artist()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过（加 --live <艺人> 跑真实端到端）")


if __name__ == "__main__":
    main()
