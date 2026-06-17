"""按 seed 与每个候选的 CLAP 余弦相似度重排。

输入：
    candidates: list[ResolvedCandidate]
    embeddings: dict[track_id, np.ndarray | None]  来自 itunes_enrich.ensure_embeddings
    seed_embedding: np.ndarray | None  来自 reference_resolver

逻辑：
    - 有 seed_embedding + 候选有 embedding → 算余弦相似度
    - 无 seed_embedding（reference 是 artist 但本地没该 artist 的 embedding）→
      所有候选 similarity=0，按 LLM 原顺序返回
    - 候选 embedding 缺失 → similarity 设为 NaN（与合法负余弦区分），排到末尾
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.services.recommendation.types import ResolvedCandidate, ScoredCandidate


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def rerank_by_seed(
    candidates: list[ResolvedCandidate],
    embeddings: dict[str, Optional[np.ndarray]],
    seed_embedding: Optional[np.ndarray],
    top_k: int,
) -> list[ScoredCandidate]:
    """返回按相似度降序排列的 top_k 个。"""
    if not candidates:
        return []

    seed_norm = _l2_normalize(seed_embedding) if seed_embedding is not None else None

    scored: list[ScoredCandidate] = []
    for c in candidates:
        emb = embeddings.get(c.track_id)
        if emb is None:
            # 真·缺向量的哨兵 —— 用 NaN，与"合法的负余弦"区分开（负相似度
            # 表示与 seed 反相关，是有意义的，不能当成缺失）。NaN 排序时沉底。
            sim = float("nan")
        elif seed_norm is None:
            sim = 0.0
        else:
            sim = float(np.dot(_l2_normalize(emb), seed_norm))
        scored.append(
            ScoredCandidate(
                track_id=c.track_id,
                artist=c.artist,
                title=c.title,
                similarity=sim,
                is_new=True,
            )
        )

    # NaN（缺向量）比较恒 False，排序不可靠 —— 显式当 -inf 沉底
    scored.sort(
        key=lambda x: (-math.inf if math.isnan(x.similarity) else x.similarity),
        reverse=True,
    )
    return scored[:top_k]
