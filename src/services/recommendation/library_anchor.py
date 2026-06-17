"""曲库锚定上下文 — 从用户 Liked Songs 中找与当前推荐方向最接近的歌。

给 LLM 候选生成器提供"用户在这个方向已有的口味样本"，让 LLM 理解
"像 Bon Iver"对这个用户意味着什么。

两种检索策略：
1. Embedding 向量检索（pgvector 余弦）— 有 seed embedding 时使用
2. 标签关键词匹配（track_tags ILIKE）— 有 vibe/reference 文本时补充

详见 docs/recommendation_improvement.md §P0。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.db.connection import conn_ctx

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class LibraryAnchor:
    """曲库中一首锚定歌 — 附带相似度和标签。"""

    track_id: str
    artist: str
    title: str
    similarity: float  # 余弦相似度；标签匹配来源的设为 NaN
    tags: dict[str, list[str]] = field(default_factory=dict)
    # e.g. {"mood": ["忧郁", "怀旧"], "style": ["独立民谣"], "scene": ["深夜"]}


# ---------------------------------------------------------------------------
# 策略 1: pgvector 余弦检索
# ---------------------------------------------------------------------------
def _search_by_embedding(
    embedding: np.ndarray,
    top_k: int = 8,
) -> list[LibraryAnchor]:
    """pgvector 余弦搜索用户 Liked Songs 曲库。"""
    emb = np.asarray(embedding, dtype=np.float32)
    sql = """
        SELECT
            t.track_id,
            COALESCE(t.artists[1], '?') AS artist,
            t.name,
            1.0 - (e.embedding <=> %(emb)s::vector) AS similarity
        FROM track_embeddings e
        JOIN tracks t USING (track_id)
        WHERE t.excluded = FALSE
          AND t.in_liked_songs = TRUE
        ORDER BY e.embedding <=> %(emb)s::vector
        LIMIT %(k)s;
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, {"emb": emb, "k": top_k})
        rows = cur.fetchall()
    return [
        LibraryAnchor(
            track_id=tid, artist=artist, title=name, similarity=float(sim)
        )
        for tid, artist, name, sim in rows
    ]


# ---------------------------------------------------------------------------
# 策略 2: 标签关键词匹配
# ---------------------------------------------------------------------------
def _search_by_tags(
    keywords: list[str],
    top_k: int = 8,
) -> list[LibraryAnchor]:
    """标签关键词模糊匹配（track_tags.tag_value ILIKE '%keyword%'）。

    多个关键词取 OR，按匹配数降序排列。
    """
    if not keywords:
        return []

    conditions = []
    params: list = []
    for kw in keywords:
        conditions.append("tt.tag_value ILIKE %s")
        params.append(f"%{kw}%")

    where_clause = " OR ".join(conditions)
    sql = f"""
        SELECT
            t.track_id,
            COALESCE(t.artists[1], '?') AS artist,
            t.name,
            COUNT(DISTINCT tt.tag_value) AS match_count
        FROM track_tags tt
        JOIN tracks t USING (track_id)
        WHERE t.excluded = FALSE
          AND t.in_liked_songs = TRUE
          AND ({where_clause})
        GROUP BY t.track_id, t.artists, t.name
        ORDER BY match_count DESC, t.track_id
        LIMIT %s;
    """  # noqa: S608
    params.append(top_k)

    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        LibraryAnchor(
            track_id=tid,
            artist=artist,
            title=name,
            similarity=float("nan"),  # 标签匹配无向量相似度
        )
        for tid, artist, name, _count in rows
    ]


# ---------------------------------------------------------------------------
# 标签填充（批量）
# ---------------------------------------------------------------------------
def _enrich_with_tags(anchors: list[LibraryAnchor]) -> None:
    """批量查 track_tags 表，给 anchors 填充 tags 字段。"""
    if not anchors:
        return

    ids = [a.track_id for a in anchors]
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT track_id, tag_type, tag_value
            FROM track_tags
            WHERE track_id = ANY(%s)
            ORDER BY track_id, tag_type, confidence DESC
            """,
            (ids,),
        )
        rows = cur.fetchall()

    tag_map: dict[str, dict[str, list[str]]] = {}
    for tid, tag_type, tag_value in rows:
        tag_map.setdefault(tid, {}).setdefault(tag_type, []).append(tag_value)

    for anchor in anchors:
        anchor.tags = tag_map.get(anchor.track_id, {})


# ---------------------------------------------------------------------------
# 关键词提取
# ---------------------------------------------------------------------------
def _extract_keywords(text: str) -> list[str]:
    """从自由文本中提取可用于标签匹配的关键词。

    简单拆分：按空格/逗号/顿号等分隔，过滤太短的 token。
    """
    tokens = re.split(r"[\s,，、/·]+", text.strip())
    return [t for t in tokens if len(t) >= 2]


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def find_library_anchors(
    seed_embedding: Optional[np.ndarray] = None,
    seed_kind: str = "track",
    vibe: Optional[str] = None,
    raw_reference: Optional[str] = None,
    top_k: int = 8,
) -> list[LibraryAnchor]:
    """从用户曲库中找与本次推荐方向最接近的歌。

    Args:
        seed_embedding: 来自 ResolvedSeed.embedding（audio/text CLAP 向量）。
        seed_kind: ResolvedSeed.kind。centroid 时跳过向量检索（均值无区分度）。
        vibe: 用户的 vibe/风格修饰文本（可含中文标签关键词）。
        raw_reference: seed.raw_reference（discover_by_vibe 的原始描述文本）。
        top_k: 最终返回数量。

    Returns:
        按相关度排序的 LibraryAnchor 列表（附带标签），最多 top_k 个。
    """
    results: list[LibraryAnchor] = []
    seen_ids: set[str] = set()

    # ---- 策略 1: embedding 向量检索 ----
    # centroid seed 是均值向量，检索出的是"最平均"的歌，无意义，跳过。
    if seed_embedding is not None and seed_kind != "centroid":
        emb_results = _search_by_embedding(seed_embedding, top_k=top_k)
        for r in emb_results:
            if r.track_id not in seen_ids:
                seen_ids.add(r.track_id)
                results.append(r)

    # ---- 策略 2: 标签关键词匹配 ----
    # 合并 vibe + raw_reference 提取关键词
    tag_text = " ".join(filter(None, [raw_reference, vibe]))
    if tag_text:
        keywords = _extract_keywords(tag_text)
        if keywords:
            tag_results = _search_by_tags(keywords, top_k=top_k)
            for r in tag_results:
                if r.track_id not in seen_ids:
                    seen_ids.add(r.track_id)
                    results.append(r)

    # ---- 填充标签 ----
    _enrich_with_tags(results)

    # ---- 排序：向量匹配 > 标签匹配，向量内按相似度降序 ----
    import math

    def _sort_key(a: LibraryAnchor) -> tuple[int, float]:
        if math.isnan(a.similarity):
            return (1, 0.0)  # 标签匹配排后面
        return (0, -a.similarity)  # 向量匹配按相似度降序

    results.sort(key=_sort_key)

    return results[:top_k]


# ---------------------------------------------------------------------------
# Prompt 渲染
# ---------------------------------------------------------------------------
def format_anchors_for_prompt(anchors: list[LibraryAnchor]) -> str:
    """渲染成 LLM prompt 用的曲库锚定段落。空列表返回空串。"""
    if not anchors:
        return ""

    import math

    lines = [
        "# 用户曲库中与本次请求方向最接近的歌（参考这些理解用户在此方向的口味偏好）"
    ]
    for a in anchors:
        parts = [f"  - {a.artist} — {a.title}"]
        if not math.isnan(a.similarity):
            parts.append(f" [sim={a.similarity:.2f}]")

        # 格式化标签
        tag_parts = []
        for tag_type in ("mood", "style", "scene"):
            vals = a.tags.get(tag_type, [])
            if vals:
                tag_parts.append(f"{tag_type}: {'/'.join(vals)}")
        if tag_parts:
            parts.append(f" ({', '.join(tag_parts)})")

        lines.append("".join(parts))

    return "\n".join(lines)
