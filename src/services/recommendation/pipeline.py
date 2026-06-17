"""共享底层：_recommend_pipeline()

被 recommend_like / recommend_for_me 共用。
差异在调用方准备的 seed 和 vibe，pipeline 内部统一。

参见 docs/recommend_workflow.md §6。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from src.services.recommendation.itunes_enrich import ensure_embeddings
from src.services.recommendation.library_anchor import find_library_anchors
from src.services.recommendation.llm_candidates import generate_candidates
from src.services.recommendation.rerank import rerank_by_seed
from src.services.recommendation.spotify_search import resolve_to_track_ids
from src.services.recommendation.types import (
    ResolvedCandidate,
    ResolvedSeed,
    ScoredCandidate,
)
from src.db.connection import conn_ctx

log = logging.getLogger(__name__)


def _filter_excluded(candidates: list[ResolvedCandidate]) -> list[ResolvedCandidate]:
    """剔除已在本地标记为 excluded（黑名单）的候选。

    注意：不剔除"已经在 tracks 表里"的歌（Step 1 决策：可以重复推荐用户老歌）。
    """
    if not candidates:
        return []
    ids = [c.track_id for c in candidates]
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id FROM tracks WHERE excluded = TRUE AND track_id = ANY(%s);",
            (ids,),
        )
        excluded = {row[0] for row in cur.fetchall()}
    if not excluded:
        return candidates
    log.info("过滤掉 %d 个 excluded 候选", len(excluded))
    return [c for c in candidates if c.track_id not in excluded]


async def _recommend_pipeline(
    seed: ResolvedSeed,
    vibe: Optional[str],
    top_k: int,
    user_profile=None,  # noqa: ANN001 — Step 8 升级时启用
    n_llm_candidates: int = 20,
    rerank: bool = True,
) -> list[ScoredCandidate]:
    """完整推荐流水线。

    Args:
        rerank: True 时用 seed embedding 做 CLAP 余弦重排（recommend_like）。
            False 时跳过重排、按 LLM 候选顺序直出（recommend_for_me）—— 因为
            画像 centroid 平均了差异很大的歌，实测重排分数全挤 0 附近无区分度，
            而 LLM prompt 已注入画像、其输出顺序本身就是口味判断。

    Returns:
        list[ScoredCandidate]：rerank=True 时按相似度降序，否则按 LLM 顺序
        （similarity=NaN）。可能少于 top_k（决策 1：直接返回，由上层附说明文字）。
    """
    if seed.kind == "not_found":
        # reference 解析失败 — 调用方应在 pipeline 之外处理（决策 5）
        log.warning("pipeline 收到 not_found seed，直接返回空")
        return []

    # ---- 0. 曲库锚定上下文 ----
    # 从用户 Liked Songs 中找与本次请求方向最接近的歌，连同标签注入 LLM prompt，
    # 让 LLM 理解"这个方向对这个用户意味着什么"。
    # 详见 docs/recommendation_improvement.md §P0。
    anchors = await asyncio.to_thread(
        find_library_anchors,
        seed_embedding=seed.embedding,
        seed_kind=seed.kind,
        vibe=vibe,
        raw_reference=seed.raw_reference or None,
        top_k=8,
    )
    if anchors:
        log.info("曲库锚定: 找到 %d 首参考歌", len(anchors))

    # ---- 1. LLM 生成候选 ----
    # generate_candidates 是同步阻塞 LLM 调用 —— 丢线程池别冻结 event loop（F3）
    llm_cands = await asyncio.to_thread(
        generate_candidates,
        seed=seed,
        vibe=vibe,
        n=n_llm_candidates,
        user_profile=user_profile,
        library_anchors=anchors,
    )
    if not llm_cands:
        log.warning("LLM 候选为空")
        return []
    log.info("LLM 候选: %d 首", len(llm_cands))

    # ---- 2. Spotify Search 并发解析 ----
    resolved = await resolve_to_track_ids(llm_cands)
    if not resolved:
        log.warning("Spotify Search 全部未命中")
        return []

    # ---- 3. 过滤黑名单（同步 DB 丢线程池，F3）----
    resolved = await asyncio.to_thread(_filter_excluded, resolved)
    if not resolved:
        log.warning("过滤黑名单后无候选")
        return []

    # ---- 3.5 中期-A 去重：session_*_ids + 近 24h cooldown ----
    # 放在 iTunes/CLAP 之前，避免给本轮不会用的歌做下载和 encoding 的浪费工作。
    from src.services.memory import build_exclusion_set

    exclusion = build_exclusion_set()
    if exclusion:
        before = len(resolved)
        resolved = [c for c in resolved if c.track_id not in exclusion]
        dropped = before - len(resolved)
        if dropped:
            log.info("session/cooldown 过滤掉 %d 个候选", dropped)
    if not resolved:
        log.warning("session/cooldown 过滤后无候选")
        return []

    # ---- 4. iTunes + CLAP encode（入 tracks + track_embeddings 表） ----
    # 即便不重排也要跑：候选得进 tracks 表（Queue 点播的 FK），且前端 Queue/Gauges
    # 的 perception 4 轴是从 embedding 派生的。
    embeddings = await ensure_embeddings(resolved)

    # ---- 5. 重排（或按 LLM 顺序直出）----
    if not rerank:
        # recommend_for_me：不做 CLAP 重排，按 LLM 候选顺序返回。
        # similarity=NaN → 上层显示 "n/a"，与 list_by_artist 的非重排候选一致。
        top = [
            ScoredCandidate(
                track_id=c.track_id,
                artist=c.artist,
                title=c.title,
                similarity=float("nan"),
                is_new=True,
            )
            for c in resolved[:top_k]
        ]
        log.info("不重排，按 LLM 顺序返回 %d 首", len(top))
        return top

    top = rerank_by_seed(
        candidates=resolved,
        embeddings=embeddings,
        seed_embedding=seed.embedding,
        top_k=top_k,
    )
    log.info("重排后返回 top_k=%d，实际 %d 首", top_k, len(top))
    return top
