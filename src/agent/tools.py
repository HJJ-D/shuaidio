"""Agent function calling 工具集。

- search_by_vibe (Phase 4.1)：CLAP 语义检索 — **仅用于情绪/场景/曲风类需求**
- play_track_by_name (Phase 4.2c+)：用户报具体一首歌/艺人 → Spotify Search → 立即播放
- list_by_artist (Phase 4.2c+)：用户想听某艺人的歌（泛指）→ Spotify top tracks → Queue
- remove_from_library (Phase 4.2b)：destructive，executor 会先 interrupt 等用户 confirm
- recommend_like (Phase 4.2c Step 1)：曲库外推荐"像 XXX 那样的歌"
- recommend_for_me (Phase 5 Step 7)：基于近期画像的个性化推荐（用户没给参考时用）
- dislike_recommendation (Phase 4.2c Step 5)：用户口头负反馈 → 标 excluded
- play_song / pause / skip (Phase 4.2c Step 3)：Spotify Playback API 控制

# 工具能力边界（重要）
CLAP 模型只擅长 vibe（情绪/场景/曲风）的跨模态语义匹配，**不认识**艺人名、
歌名、歌词。所有 metadata 相关需求（点名播放某首/某艺人）必须走 Spotify
Web API（play_track_by_name / recommend_like），不要硬塞给 search_by_vibe。

新增 destructive tool 时记得加到 DESTRUCTIVE_TOOLS 集合。
新增 async tool 时无需额外操作（executor 通过 ainvoke 兼容 sync / async）。
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from langchain_core.tools import tool

from src.db.connection import conn_ctx
from src.services.clap.encoder import CLAPEncoder

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT_DIR / "clap_ckpt" / "music_audioset_epoch_15_esc_90.14.pt"

_encoder: Optional[CLAPEncoder] = None


def get_encoder() -> CLAPEncoder:
    """返回全局 CLAPEncoder 单例（lazy 构造，但未加载权重）。"""
    global _encoder
    if _encoder is None:
        ckpt = os.environ.get("CLAP_CKPT_PATH")
        if not ckpt and DEFAULT_CKPT.exists():
            ckpt = str(DEFAULT_CKPT)
        _encoder = CLAPEncoder(checkpoint_path=ckpt)
    return _encoder


def warmup_encoder() -> None:
    """启动时预加载 CLAP 权重，避免首次请求时用户等 5 秒。"""
    get_encoder()._ensure_loaded()


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x))
    return x / max(n, 1e-8)


@tool
def search_by_vibe(query: str, top_k: int = 10) -> str:
    """从用户的 Liked Songs 中检索与文字描述最匹配的歌曲。

    使用 CLAP 跨模态模型把文字描述映射到与歌曲同一个 512 维语义空间，
    然后在 pgvector 中做余弦相似度检索。已被屏蔽（excluded=TRUE）的歌曲
    会被过滤掉。

    Args:
        query: **英文**音乐描述。CLAP 训练以英文为主，中文效果会差很多。
            示例:
                "rainy day melancholy indie with quiet guitar"
                "uplifting electronic music for running"
                "anxious restless emotional rock"
        top_k: 返回候选数量，默认 10，最大 30。

    Returns:
        多行文本，每行格式为 "[similarity] artist — title  (id=spotify_track_id)"，
        按相似度降序排列。
    """
    top_k = max(1, min(int(top_k), 30))

    encoder = get_encoder()
    text_emb = encoder.encode_text([query])[0]
    text_emb = _l2_normalize(text_emb).astype(np.float32)

    # 中期-A 去重：合并 session_played / session_recommended / 近 24h 早跳 cooldown
    # 详见 docs/memory_system.md §3。空集合时 `!= ALL(ARRAY[]::text[])` 也是 true。
    from src.services.memory import build_exclusion_set

    exclusion = list(build_exclusion_set())

    # 只在用户曲库内检索 —— 曲库 = 当前 Liked Songs 成员（in_liked_songs=TRUE）。
    # 用 membership 而非 source：source 只是进库来源，会把"推荐引入但后来被收藏"的歌
    # 误排除（见 docs/CODE_REVIEW.md F1，2026-06-06 由 source 过滤改为 in_liked_songs）。
    sql = """
        SELECT
            t.track_id,
            t.name,
            t.artists,
            1.0 - (e.embedding <=> %s::vector) AS similarity
        FROM track_embeddings e
        JOIN tracks t USING (track_id)
        WHERE t.excluded = FALSE
          AND t.in_liked_songs = TRUE
          AND t.track_id != ALL(%s::text[])
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s;
    """

    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (text_emb, exclusion, text_emb, top_k))
        rows = cur.fetchall()

    if not rows:
        return "（没有命中任何歌曲）"

    lines = []
    for tid, name, artists, sim in rows:
        artist = artists[0] if artists else "?"
        lines.append(f"[{sim:.3f}] {artist} — {name}  (id={tid})")
    return "\n".join(lines)


@tool
def remove_from_library(track_id: str) -> str:
    """从用户的 Spotify Liked Songs 永久删除一首歌，并在本地标记屏蔽。

    **destructive 操作** — executor 会在执行前向用户弹确认对话框（HITL），
    不需要在工具内再做确认。track_id 必须是 Spotify 标准 22 位 ID，
    通常来自之前 search_by_vibe 返回里的 `id=...` 字段。

    动作：
    1. 调 Spotify Web API `DELETE /me/library?uris=<uri>` 从 Liked Songs 移除
    2. 在本地 tracks 表把 excluded 置为 TRUE（即便 Spotify 调用失败也照做，
       这样后续 search_by_vibe 不会再返回它）

    Args:
        track_id: Spotify 22 位 base62 ID，例如 "4iV5W9uYEdYUVa79Axb7Rh"

    Returns:
        一句中文确认 / 报错（给 responder 用）。
    """
    track_id = (track_id or "").strip()
    if not track_id:
        return "（remove_from_library 调用失败：track_id 为空）"

    # 先取歌曲信息用于响应文案
    name, artist = _lookup_track(track_id)
    label = f"{artist} — {name}" if name else f"track {track_id}"

    spotify_err: Optional[str] = None
    try:
        from src.services.spotify.auth import get_spotify_client
        from src.services.spotify.library import saved_tracks_remove

        sp = get_spotify_client()
        saved_tracks_remove(sp, [track_id])
    except Exception as e:  # noqa: BLE001
        spotify_err = f"{type(e).__name__}: {e}"

    # 不管 Spotify 成功与否，都本地屏蔽（避免后续 search 再推这首）
    local_err: Optional[str] = None
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE tracks SET excluded = TRUE WHERE track_id = %s;",
                (track_id,),
            )
    except Exception as e:  # noqa: BLE001
        local_err = f"{type(e).__name__}: {e}"

    if spotify_err and local_err:
        return f"删除失败：Spotify [{spotify_err}] / 本地 [{local_err}]"
    if spotify_err:
        return f"已在本地屏蔽 {label}，但 Spotify 删除失败: {spotify_err}"
    if local_err:
        return f"已从 Spotify 删除 {label}，但本地屏蔽更新失败: {local_err}"
    return f"已从 Liked Songs 删除 {label}，并加入本地屏蔽列表。"


def _lookup_track(track_id: str) -> tuple[Optional[str], Optional[str]]:
    """从本地 tracks 表取 (name, artist)，找不到返回 (None, None)。"""
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT name, artists FROM tracks WHERE track_id = %s;",
                (track_id,),
            )
            row = cur.fetchone()
        if not row:
            return None, None
        name, artists = row
        artist = artists[0] if artists else None
        return name, artist
    except Exception:
        return None, None


@tool
async def recommend_like(
    reference: str,
    vibe: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """根据用户给的参考（艺术家 / 具体歌曲 / 风格描述），推荐**用户曲库外的新歌**。

    适用场景：用户消息含明确参照点（"像 Bon Iver 那种"、"周杰伦类型的"、
    "类似《晴天》但不是周杰伦"）。如果用户没给具体参考（"随便推点"），
    应该用 recommend_for_me 而不是这个（Phase 5 上线）。

    内部流水（详见 docs/recommend_workflow.md §1）：
    1. 解析 reference → Spotify Search 找 track/artist 当 seed
    2. LLM 生成 20 个候选 (artist, title)
    3. 并发 Spotify Search 把候选解析为 track_id（丢掉编造的）
    4. iTunes 反查 30s 预览 → CLAP encode → 入 track_embeddings
    5. 按 seed 与候选的 CLAP 相似度重排
    6. 返回 top_k 文本（同 search_by_vibe 格式 + new=true 标记）

    Args:
        reference: 用户的参考，自由文本。例:
            "Bon Iver" / "Bon Iver - Holocene" / "周杰伦那种"
        vibe: 可选的风格修饰。例: "warmer" / "but more upbeat"
        top_k: 返回候选数量，默认 5，最大 10。

    Returns:
        多行文本，格式同 search_by_vibe 但每行附 ", new=true"。
        reference 解析不出来时返回 "REFERENCE_NOT_FOUND: <raw>"，
        由 responder 用 DJ 口吻反问用户（Phase 4.2c Step 1 决策 5）。
    """
    from src.services.recommendation.pipeline import _recommend_pipeline
    from src.services.recommendation.reference_resolver import resolve_reference
    from src.services.recommendation.user_profile import get_user_profile

    top_k = max(1, min(int(top_k), 10))
    # resolve_reference 内部是同步 Spotify Search + DB —— 丢线程池别阻塞 loop（F3）
    seed = await asyncio.to_thread(resolve_reference, reference)

    if seed.kind == "not_found":
        return f"REFERENCE_NOT_FOUND: {seed.raw_reference or reference}"

    # Step 8 (2026-06-04)：注入用户画像让 LLM 候选更贴近口味。数据不足时
    # profile=None，pipeline 优雅降级（recommend_like 的参考仍然主导）。
    profile = await asyncio.to_thread(get_user_profile, 7)

    scored = await _recommend_pipeline(
        seed=seed,
        vibe=vibe,
        top_k=top_k,
        user_profile=profile,
    )

    if not scored:
        return "（没有解析出可用候选；建议换一个参考或风格描述）"

    lines = []
    for s in scored:
        # 负余弦是合法的（与口味反相关），照常显示；仅真·缺向量（NaN）才标 n/a
        sim_str = "n/a" if math.isnan(s.similarity) else f"{s.similarity:.3f}"
        lines.append(
            f"[{sim_str}] {s.artist} — {s.title}  (id={s.track_id}, new=true)"
        )

    # 候选不足 top_k 时附加说明（Step 1 决策 1: 直接返回 + 说明）
    if len(scored) < top_k:
        lines.append(f"（候选解析率偏低，仅返回 {len(scored)} 首）")

    return "\n".join(lines)


@tool
async def recommend_for_me(
    vibe: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """基于用户**近期画像**的个性化推荐（用户没给具体参考时用）。

    适用场景：用户消息**没有任何具体参考**（没艺人名/没歌名/没风格类型词），
    只是想要"推荐"。典型原话：
        - "给我推荐点歌"
        - "无聊，放点什么"
        - "今晚来点适合的"
        - "有啥新歌推荐"

    与 recommend_like 的区别（很重要）：
        - recommend_like 需要用户给出 reference（"像 Bon Iver 那种"）
        - 本工具完全基于用户**自己**最近 7 天的播放画像 + 长期口味中心向量

    内部流水：
        1. get_user_profile(window_days=7) 拿用户画像
        2. 用 centroid_embedding 当 seed
        3. LLM 生成候选（prompt 注入画像 → 候选自然贴近口味）
        4. _recommend_pipeline 重排 + 返回 top_k

    数据不足兜底：用户播放数据 < 阈值 → 返回 "INSUFFICIENT_DATA: ..."。
    DJ 应据此反问用户当下状态，或建议给个具体参考改走 recommend_like。

    Args:
        vibe: 用户当下情绪/状态的描述（可空，可中文："有点累" / "想兴奋一点"）
        top_k: 返回候选数量，默认 5，最大 10

    Returns:
        多行文本，格式同 recommend_like / search_by_vibe (带 new=true)。
        数据不足时返回 "INSUFFICIENT_DATA: <说明>"。
    """
    from src.services.recommendation.pipeline import _recommend_pipeline
    from src.services.recommendation.types import ResolvedSeed
    from src.services.recommendation.user_profile import get_user_profile

    top_k = max(1, min(int(top_k), 10))

    # 同步 DB + Memory views —— 丢线程池别阻塞 event loop（F3）
    profile = await asyncio.to_thread(get_user_profile, 7)
    if profile is None:
        return "INSUFFICIENT_DATA: 还没足够的播放数据做个性化推荐"

    # 构造 centroid seed
    hint_parts: list[str] = []
    if profile.top_artists:
        names = ", ".join(n for n, _ in profile.top_artists[:3])
        hint_parts.append(f"用户常听 {names}")
    if profile.derived_vibe_label:
        hint_parts.append(f"质感偏好 {profile.derived_vibe_label}")
    text_hint = "；".join(hint_parts) if hint_parts else "基于近期播放画像"

    seed = ResolvedSeed(
        kind="centroid",
        text_hint=text_hint,
        embedding=profile.centroid_embedding.astype(np.float32),
        representative_tracks=[],   # 暂时空（画像本身已经够 LLM 用，详见讨论）
        raw_reference="",
    )

    # rerank=False：centroid 抹平差异大的口味后无区分度，改用 LLM 候选顺序
    # （LLM prompt 已注入画像）。CLAP 重排留给 search_by_vibe / recommend_like。
    scored = await _recommend_pipeline(
        seed=seed,
        vibe=vibe,
        top_k=top_k,
        user_profile=profile,
        rerank=False,
    )

    if not scored:
        return (
            "（没解析出可用候选；可能 LLM 候选都被画像 dislike 过滤了，"
            "建议给个具体参考改走 recommend_like）"
        )

    lines = []
    for s in scored:
        # 负余弦是合法的（与口味反相关），照常显示；仅真·缺向量（NaN）才标 n/a
        sim_str = "n/a" if math.isnan(s.similarity) else f"{s.similarity:.3f}"
        lines.append(
            f"[{sim_str}] {s.artist} — {s.title}  (id={s.track_id}, new=true)"
        )
    if len(scored) < top_k:
        lines.append(f"（候选解析率偏低，仅返回 {len(scored)} 首）")
    return "\n".join(lines)


@tool
async def discover_by_vibe(vibe: str, top_k: int = 8) -> str:
    """根据情绪/场景/曲风描述，推荐**用户曲库外的新歌**（vibe 主导的发现）。

    与 search_by_vibe 的关键区别（很重要）：
    - search_by_vibe：CLAP 在用户**自己的 Liked Songs 内部**检索老歌（库内）。
    - 本工具：用 LLM 的乐感生成**曲库外**贴合该 vibe 的新歌，再用 Spotify 验证存在性。
      适合"换个路子、想听点新的"——比如反复在自己库里检索都不满意时。

    与 recommend_for_me 的区别：本工具**不锚定用户画像**，纯按 vibe 发现，
    尊重用户"突破日常口味"的意图；recommend_for_me 以用户近期画像为种子。

    内部流水（复用 _recommend_pipeline）：
    1. CLAP text encoder 把 vibe 编码成 512 维向量当重排 seed（text-audio 同空间）
    2. LLM 生成 20 首贴合 vibe 的真实歌 → Spotify Search 验证 → 剔黑名单/去重
    3. iTunes 反查预览 → CLAP encode 入库（让候选可播 + 可重排）
    4. 按候选与 vibe 向量的余弦相似度重排，返回 top_k

    Args:
        vibe: 情绪/场景/曲风描述，自由文本（可中文："想要那种情绪自然宣泄的感觉"）。
        top_k: 返回候选数量，默认 8，最大 10。

    Returns:
        多行文本，格式同 recommend_like（每行附 ", new=true"）。
        没解析出候选时返回说明文字。
    """
    from src.services.recommendation.pipeline import _recommend_pipeline
    from src.services.recommendation.types import ResolvedSeed

    v = (vibe or "").strip()
    if not v:
        return "（discover_by_vibe 调用失败：vibe 为空）"
    top_k = max(1, min(int(top_k), 10))

    # CLAP text-encode vibe 当重排 seed（text 与 audio 在同一 512 维空间，可做余弦）
    encoder = get_encoder()
    seed_emb = _l2_normalize(encoder.encode_text([v])[0]).astype(np.float32)

    seed = ResolvedSeed(
        kind="free_text",
        text_hint=f"想要这种感觉的歌：{v}",
        embedding=seed_emb,
        representative_tracks=[],
        raw_reference=v,
    )

    # user_profile=None：不锚画像（尊重"换个路子"）。负向过滤（dislike/session/cooldown）
    # 由 _recommend_pipeline 内部照常执行，不受影响。
    scored = await _recommend_pipeline(
        seed=seed,
        vibe=None,
        top_k=top_k,
        user_profile=None,
        rerank=True,
    )

    if not scored:
        return "（没解析出可用的新歌候选；换个描述再试试）"

    lines = []
    for s in scored:
        sim_str = "n/a" if math.isnan(s.similarity) else f"{s.similarity:.3f}"
        lines.append(
            f"[{sim_str}] {s.artist} — {s.title}  (id={s.track_id}, new=true)"
        )
    if len(scored) < top_k:
        lines.append(f"（候选解析率偏低，仅返回 {len(scored)} 首）")
    return "\n".join(lines)


@tool
def pick_random_from_library(top_k: int = 8) -> str:
    """从用户的 Liked Songs 里**随机**挑几首（库内"随便推点"场景）。

    用于：用户在「库内收藏」模式下没给任何情绪/场景描述、只是想随便听点自己收藏的歌
    （"随便推点"、"放点什么"）。不走 CLAP、不走 LLM —— 纯随机，简单够用。

    已屏蔽（excluded）/ 非 Liked Songs 成员 / 本会话已推过 / 近 24h 早跳冷却 的歌会被过滤。

    Args:
        top_k: 返回数量，默认 8，最大 15。

    Returns:
        多行文本，格式 "[n/a] artist — title  (id=track_id)"。
    """
    top_k = max(1, min(int(top_k), 15))

    from src.services.memory import build_exclusion_set

    exclusion = list(build_exclusion_set())

    sql = """
        SELECT track_id, name, artists
        FROM tracks
        WHERE excluded = FALSE
          AND in_liked_songs = TRUE
          AND track_id != ALL(%s::text[])
        ORDER BY random()
        LIMIT %s;
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (exclusion, top_k))
        rows = cur.fetchall()

    if not rows:
        return "（曲库里没有可推荐的歌）"

    lines = []
    for tid, name, artists in rows:
        artist = artists[0] if artists else "?"
        lines.append(f"[n/a] {artist} — {name}  (id={tid})")
    return "\n".join(lines)


@tool
async def deep_discover(
    vibe: Optional[str] = None,
    seed_track_ids: Optional[list[str]] = None,
    top_k: int = 8,
) -> str:
    """**深度推荐（杀手锏）**：按键触发的曲库外强力推荐，基于协同过滤(last.fm)。

    与 recommend_like / discover_by_vibe 的区别：那几个靠 LLM 凭乐感生成歌名（易平庸/幻觉）；
    本工具用「真人共听数据」召回——种子(库内歌)→曲库外真人共听相似歌→共召加权排序。
    耗时较长（分钟级），命中率更高。**仅由前端"深度推荐"按钮 / 歌单地图种子篮子强制触发**，
    planner 不主动调它。

    Args:
        vibe: 可选的情绪/场景/语种描述（"忧郁的粤语歌"）。队首 LLM 解析出语种→genres 子集、
            情绪→CLAP 在子集内选种子。
        seed_track_ids: 可选的显式种子（地图选的库内歌）。给了就优先用（单首会自动扩 CLAP 邻域）。
        top_k: 返回数量，默认 8，最大 15。

    Returns:
        多行候选（格式同 recommend_like，带 new=true）+ 一段「召回来源」供 DJ 讲理由。
    """
    from src.services.recommendation.deep_discover import deep_discover as _dd

    # 进度回调：分阶段进度走 LangGraph custom 流推给前端（非图内调用时优雅降级为 noop）
    _writer = None
    try:
        from langgraph.config import get_stream_writer

        _writer = get_stream_writer()
    except Exception:  # noqa: BLE001
        _writer = None

    progress = None
    if _writer is not None:
        def progress(stage: str, detail: str = "") -> None:  # noqa: ANN001
            try:
                _writer({"type": "deep_progress", "stage": stage, "detail": detail})
            except Exception:  # noqa: BLE001
                pass

    results = await _dd(
        vibe=vibe, seed_track_ids=seed_track_ids, top_k=top_k, progress=progress
    )
    if not results:
        return "（深度推荐没找到合适的新歌；换个方向，或在歌单地图上多选几首种子再试）"

    # 候选行保持干净（Queue 解析不变）；来源信息另起一段，仅供 DJ 讲理由
    lines = [
        f"[{r.score:.2f}] {r.artist} — {r.title}  (id={r.track_id}, new=true)"
        for r in results
    ]
    prov = ["", "# 召回来源（DJ 讲理由参考，勿逐字念）"]
    for r in results:
        prov.append(f"- {r.artist} — {r.title} ← 像你的 {' / '.join(r.recalled_by)}")
    return "\n".join(lines + prov)


@tool
async def play_track_by_name(query: str) -> str:
    """用户明确点名要听某首具体歌或某艺人时使用 — 在 Spotify 全曲库找一首立即播。

    与其他工具的边界（很重要）：
    - search_by_vibe：CLAP 语义检索，**只**用于情绪/场景/曲风描述（"雨夜安静的歌"）。
      绝对不要把艺人名/歌名当 query 传给它 — CLAP 不认识名字。
    - recommend_like：要"类似 X 的**新发现**"时用。本工具只播一首具体的，不做发散推荐。
    - play_song：从上文 ToolMessage 已有的候选里点播（用 track_id）。
      本工具是当上文没出现过、用户首次报出歌名/艺人时用。

    内部流水（复用 reference_resolver 的 Spotify Search 三层 fallback）：
    1. "A - B" 形式 → artist:"A" track:"B" 精确查
    2. 否则整串当 track 查
    3. 都不命中 → 当 artist 查，取该艺人 top track 第 1 首

    Args:
        query: 干净的歌名 / 艺人 / "艺人 - 歌名"。**应去掉**"我想听"/"放点"等修饰词。
            示例: "周杰伦 晴天" / "Bon Iver - Holocene" / "陈奕迅"

    Returns:
        成功 → "已开始播放「<artist> — <title>」"
        解析不到匹配 → "REFERENCE_NOT_FOUND: <raw>" 让 responder 反问用户
        播放失败 → 友好提示（无 active device / 非 Premium 等）
    """
    from src.agent.playback_state import NowPlayingMeta, set_now_playing
    from src.services.recommendation.reference_resolver import resolve_reference
    from src.services.spotify.playback import start_play

    q = (query or "").strip()
    if not q:
        return "（play_track_by_name 调用失败：query 为空）"

    # resolve_reference 内部是同步 Spotify Search + DB —— 丢线程池别阻塞 loop（F3）
    seed = await asyncio.to_thread(resolve_reference, q)
    if seed.kind == "not_found" or not seed.representative_tracks:
        return f"REFERENCE_NOT_FOUND: {q}"

    rep = seed.representative_tracks[0]
    track_id = (rep.get("track_id") or "").strip()
    if not track_id:
        return f"REFERENCE_NOT_FOUND: {q}"

    artist_name = rep.get("artist") or "?"
    title = rep.get("title") or "?"
    label = f"{artist_name} — {title}"

    ok, err = await start_play(track_id=track_id)
    if not ok:
        if err == "no_active_device":
            return (
                "没有 active 的 Spotify 设备 — 请先在手机/桌面 Spotify 上随便播一首，"
                "或在 MoodDJ 窗口里启动一次播放。"
            )
        if err == "premium_required_or_restricted":
            return "Spotify 播放控制需要 Premium 账号，或当前设备受限。"
        return f"播放失败：{err}"

    # source='on_demand' 标记"用户点名要听的"，与 recommendation / liked_songs 区分。
    # set_now_playing 会自动把上一首移到 pending，等 SDK push finalize 时取回归因。
    set_now_playing(
        NowPlayingMeta(track_id=track_id, source="on_demand", vibe_query=q)
    )
    return f"已开始播放「{label}」"


@tool
async def list_by_artist(artist: str, top_k: int = 8) -> str:
    """用户想听某个艺人的歌（泛指多首，不是某一首具体的）时使用 — 返回该艺人热门曲到 Queue。

    与其他工具的边界（很重要）：
    - play_track_by_name：用户点**一首具体的**歌（"放周杰伦的晴天"）→ 立即播一首。
    - list_by_artist：用户想听**某艺人的歌（不指定哪首）**（"想听点陈奕迅的歌"、
      "来点林俊杰"）→ 返回一队候选给 Queue，让用户挑着听。
    - search_by_vibe：只描述情绪/场景/曲风（无名字）才用，走 CLAP。**不要**把艺人名传给它。
    - recommend_like：要"类似某艺人的**别的新歌**"（曲库外发现）才用。本工具只返回
      该艺人**本人**的歌。

    内部流水（LLM 召回 + Spotify 验证；不碰 CLAP。Phase 5，2026-06-07 重做）：
    1. Spotify Search artist 命中艺人，拿规范名 + id（顺带做 REFERENCE_NOT_FOUND 判定）
    2. LLM 召回：给规范艺人名 + get_user_profile() 画像，生成 N 首该艺人本人的歌，
       按"最贴合用户当下口味"降序——推荐+重排一步到位。无画像时按代表性排序。
       （为什么不用 Spotify get_artist_tracks 当召回源：该端点被 Spotify 2026.2 砍残，
       大牌也常只召回 5 首，见 reference_resolver。LLM 知道完整曲目、不受 Search limit 限制。）
    3. resolve_to_track_ids 去 Spotify 验证存在性，剔除"查无此歌"的 LLM 幻觉候选
    4. 剔黑名单（tracks.excluded）+ 取前 top_k（保留 LLM 的口味排序）
    5. 不足 top_k → get_artist_tracks 热门榜按序补齐（冷门艺人 / LLM 不熟时的兜底）
    6. upsert 最终 top_k 进本地 tracks 表（让后续点播 / play_history / dislike 的 FK 成立）
    7. 返回候选文本（同 search_by_vibe 格式，similarity 标 n/a）

    Args:
        artist: 干净的艺人名（去掉"我想听"/"来点"/"的歌"等修饰）。例: "陈奕迅" / "林俊杰"
        top_k: 返回候选数量，默认 8，最大 15。

    Returns:
        多行文本，格式 "[n/a] artist — title  (id=track_id)"。
        找不到艺人时返回 "REFERENCE_NOT_FOUND: <artist>" 让 responder 反问。
    """
    import asyncio

    from src.services.recommendation.reference_resolver import clean_music_query

    # 确定性兜底清洗（防 "Green Day的歌曲" 这类残留污染 Spotify Search，见 §2.C）
    a = clean_music_query(artist or "")
    if not a:
        return "（list_by_artist 调用失败：artist 为空）"

    top_k = max(1, min(int(top_k), 15))

    # ---- 1. Spotify artist search：拿规范名 + id（兼做存在性判定） ----
    def _resolve_artist() -> tuple[Optional[str], Optional[str]]:
        from src.services.spotify.auth import get_spotify_client

        sp = get_spotify_client()
        res = sp.search(q=a, type="artist", limit=1, market="from_token")
        items = (res.get("artists") or {}).get("items") or []
        if not items:
            return None, None
        return items[0].get("name") or a, items[0].get("id")

    try:
        canonical, artist_id = await asyncio.to_thread(_resolve_artist)
    except Exception as e:  # noqa: BLE001
        log.warning("list_by_artist artist search 失败 artist=%r err=%s", a, e)
        return f"（查询「{a}」的歌时 Spotify 出错：{type(e).__name__}）"

    if not canonical:
        return f"REFERENCE_NOT_FOUND: {a}"

    from src.services.recommendation.itunes_enrich import _upsert_tracks
    from src.services.recommendation.types import ResolvedCandidate

    # ---- 2. LLM 召回该艺人本人的歌（按画像排序），n 比 top_k 多留验证损耗余量 ----
    n_gen = max(top_k * 2, 16)
    resolved: list[ResolvedCandidate] = []
    try:
        from src.services.recommendation.user_profile import get_user_profile
        from src.services.recommendation.artist_candidates import (
            generate_artist_candidates,
        )

        profile = await asyncio.to_thread(get_user_profile)  # None 也行，生成会降级
        llm_cands = await asyncio.to_thread(
            generate_artist_candidates, canonical, profile, n_gen
        )

        if llm_cands:
            # ---- 3. Spotify 验证存在性（artist:"X" track:"Y"），剔除幻觉候选 ----
            from src.services.recommendation.spotify_search import resolve_to_track_ids

            verified = await resolve_to_track_ids(llm_cands)

            # ---- 4. 剔黑名单（tracks.excluded） ----
            if verified:
                from src.services.recommendation.pipeline import _filter_excluded

                verified = await asyncio.to_thread(_filter_excluded, verified)
            resolved = verified[:top_k]
            log.info(
                "list_by_artist LLM 召回 artist=%r: 生成 %d → 验证 %d → 取 %d",
                canonical, len(llm_cands), len(verified), len(resolved),
            )
    except Exception as e:  # noqa: BLE001
        log.warning("list_by_artist LLM 召回失败，将退回热门榜 artist=%r err=%s", a, e)

    # ---- 5. 不足 top_k → get_artist_tracks 热门榜按序补齐（冷门艺人 / LLM 不熟兜底） ----
    if len(resolved) < top_k:
        seen = {c.track_id for c in resolved}

        def _fetch_popular() -> list[dict]:
            from src.services.spotify.auth import get_spotify_client
            from src.services.recommendation.reference_resolver import get_artist_tracks

            sp = get_spotify_client()
            # artist_top_tracks 已被 Spotify 删除 —— 走 #1 Search + #2 Albums 兜底
            return get_artist_tracks(
                sp, canonical, limit=top_k * 2, artist_id=artist_id
            )

        try:
            popular = await asyncio.to_thread(_fetch_popular)
        except Exception as e:  # noqa: BLE001
            log.warning("list_by_artist 热门榜兜底失败 artist=%r err=%s", a, e)
            popular = []

        for t in popular:
            if len(resolved) >= top_k:
                break
            tid = t.get("id")
            if not tid or tid in seen:
                continue
            seen.add(tid)
            artists = [x.get("name") for x in (t.get("artists") or []) if x.get("name")]
            resolved.append(
                ResolvedCandidate(
                    track_id=tid,
                    artist=artists[0] if artists else canonical,
                    title=t.get("name") or "",
                    spotify_uri=t.get("uri") or "",
                    album=(t.get("album") or {}).get("name"),
                    duration_ms=t.get("duration_ms"),
                )
            )

    if not resolved:
        return f"REFERENCE_NOT_FOUND: {a}"

    # ---- 6. upsert 最终 top_k（让 Queue 点播 / play_history / dislike 的 FK 成立） ----
    try:
        await asyncio.to_thread(_upsert_tracks, resolved)
    except Exception:  # noqa: BLE001
        log.exception("list_by_artist upsert tracks 失败（不阻塞返回）")

    # ---- 7. 输出（格式同 search_by_vibe，similarity 标 n/a） ----
    lines = [
        f"[n/a] {c.artist} — {c.title}  (id={c.track_id})" for c in resolved
    ]
    return "\n".join(lines)


@tool
async def dislike_recommendation(
    track_id: Optional[str] = None,
    reason: str = "",
) -> str:
    """记录用户对某首歌的负反馈，使其不再出现在后续推荐 / 检索结果中。

    适用场景（用户原话示例）：
        "这首太难听了"
        "不喜欢这种风格，别再推了"
        "下次别给我推 XXX"

    动作：
    1. 写一条 `user_events` 流水：`action='dislike', context={"reason": ...}`
    2. 把 `tracks.excluded` 置为 TRUE（让 search_by_vibe 不再返回这首；
       注意：这**不会** 从 Spotify Liked Songs 里删除，那是 remove_from_library 的职责）

    与 `remove_from_library` 的区别：
        - remove_from_library：destructive，删 Spotify 端的 Liked Songs；
          必须歌**在** Liked Songs 里
        - dislike_recommendation：**非 destructive**，仅本地标记；适用于
          LLM 刚推荐的新歌（不在 Liked Songs 里也能标）

    Args:
        track_id: Spotify 22 位 base62 ID。**通常应由 LLM 从最近的 ToolMessage
            上下文里提取**（search_by_vibe / recommend_like 输出每行的 id=xxx）。
            如果用户说"这首"等代指、LLM 又确实拿不准，可以**留空**，工具会
            自动取最近一条工具输出里 top-1 的候选。
        reason: 一句话理由（可空）。例：用户原话片段。

    Returns:
        一句中文执行结果，给 responder 用。
    """
    # ---- 推断 track_id（如果 LLM 没传） ----
    if not track_id:
        track_id = _infer_last_candidate_track_id()
        if not track_id:
            return (
                "无法确定要标记哪首歌（最近没有候选歌列表，"
                "也没收到 track_id）。请让用户明确指定。"
            )

    track_id = track_id.strip()
    if not track_id:
        return "（dislike_recommendation 调用失败：track_id 解析后为空）"

    # ---- 取元数据用于回复文案（同步 DB 读丢线程池，别阻塞 event loop，见 F3）----
    name, artist = await asyncio.to_thread(_lookup_track, track_id)
    label = f"{artist} — {name}" if name else f"track {track_id}"

    # ---- 写库（同步 DB 写丢线程池）----
    try:
        outcome = await asyncio.to_thread(_apply_dislike, track_id, reason)
    except Exception as e:  # noqa: BLE001
        log.exception("dislike_recommendation 失败")
        return f"dislike 标记失败: {type(e).__name__}: {e}"

    if outcome == "not_found":
        return f"track_id {track_id} 不在本地 tracks 表，无法标记。"
    return f"已记录对「{label}」的不喜欢，下次不会再推这首了。"


def _infer_last_candidate_track_id() -> Optional[str]:
    """从 contextvar 里的当前 state 找最近一条候选歌的 top-1 track_id。

    扫描 messages 倒序，遇到第一条 search_by_vibe / recommend_like /
    recommend_for_me / list_by_artist 的 ToolMessage 就解析它的输出，
    取 top-1 候选。找不到返回 None。
    """
    from src.agent.candidates import parse_candidates  # 避免顶部循环 import
    from src.agent.state_context import get_current_state
    from langchain_core.messages import ToolMessage

    state = get_current_state()
    if state is None:
        return None

    _RECOMMEND_TOOLS = {
        "search_by_vibe",
        "discover_by_vibe",
        "deep_discover",
        "pick_random_from_library",
        "recommend_like",
        "recommend_for_me",
        "list_by_artist",
    }
    for msg in reversed(state.get("messages") or []):
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) not in _RECOMMEND_TOOLS:
            continue
        cands = parse_candidates(str(msg.content))
        if cands:
            return cands[0]["track_id"]
    return None


def _json_dumps(obj: dict) -> str:
    """psycopg2 JSONB 参数化辅助 — 显式 dumps 比让 psycopg2 自己处理稳。"""
    import json

    return json.dumps(obj, ensure_ascii=False)


def _apply_dislike(track_id: str, reason: str) -> str:
    """同步执行 dislike 写库（exists 检查 + user_events + excluded）。
    返回 'ok' 或 'not_found'。供 async 工具用 asyncio.to_thread 调用（F3）。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        # 必须确认 track_id 在 tracks 表（否则 user_events FK 也会违反）
        cur.execute("SELECT 1 FROM tracks WHERE track_id = %s;", (track_id,))
        if cur.fetchone() is None:
            return "not_found"
        # 1) 写一条 dislike 事件
        cur.execute(
            "INSERT INTO user_events (track_id, action, context) "
            "VALUES (%s, 'dislike', %s::jsonb);",
            (track_id, _json_dumps({"reason": reason} if reason else {})),
        )
        # 2) 标 excluded
        cur.execute(
            "UPDATE tracks SET excluded = TRUE, excluded_at = NOW() "
            "WHERE track_id = %s;",
            (track_id,),
        )
    return "ok"


# ---------------------------------------------------------------------------
# Playback 控制工具 (Phase 4.2c Step 3 + Phase 6.4 Round 2 调整)
# ---------------------------------------------------------------------------
# 设计要点（参见 docs/recommend_workflow.md §3 + §3.5）：
# - 三个 tool 都不进 DESTRUCTIVE_TOOLS（可逆，频繁使用，加 HITL 会让交互变慢）
# - **Round 2 起不再调 _finalize_current_play** — 前端 SDK 通过 /api/events/play
#   是 play_history 的唯一 writer，避免双写；set_now_playing 自动把旧 meta 移到
#   pending，等 SDK push 来 finalize 时由 events 路由 pop 出来归因 source/vibe_query
# - pause 不动 meta（用户可能 resume）
# - source / vibe_query 从 state_context 倒序最近一条 ToolMessage 推断


_PLAY_HISTORY_INSERT_SQL = """
    INSERT INTO play_history (
        track_id, started_at, played_ms, duration_ms, source, vibe_query
    ) VALUES (%s, %s, %s, %s, %s, %s);
"""


def _insert_play_history(params: tuple) -> None:
    """同步写一行 play_history。供 async 调用方用 asyncio.to_thread 调用（F3）。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(_PLAY_HISTORY_INSERT_SQL, params)


def _derive_source_from_state() -> tuple[str, Optional[str]]:
    """扫 state_context 最近一条 ToolMessage 推断 source / vibe_query。

    返回:
        - search_by_vibe   → ('liked_songs', <query>)
        - recommend_like   → ('recommendation', <reference 与 vibe 的拼接>)
        - 其他 / 无 state   → ('queue', None)
    """
    from langchain_core.messages import AIMessage, ToolMessage
    from src.agent.state_context import get_current_state

    state = get_current_state()
    if state is None:
        return "queue", None

    msgs = state.get("messages") or []
    # 倒着找最近一条产生候选的 ToolMessage
    candidate_tool_names = {
        "search_by_vibe",
        "discover_by_vibe",
        "deep_discover",
        "pick_random_from_library",
        "recommend_like",
        "recommend_for_me",
        "list_by_artist",
    }
    last_tool_msg: Optional[ToolMessage] = None
    for m in reversed(msgs):
        if isinstance(m, ToolMessage) and getattr(m, "name", None) in candidate_tool_names:
            last_tool_msg = m
            break
    if last_tool_msg is None:
        return "queue", None

    name = last_tool_msg.name
    # 找到产生它的 tool_call 取参数
    target_id = getattr(last_tool_msg, "tool_call_id", None)
    args: dict = {}
    for m in reversed(msgs):
        tcs = getattr(m, "tool_calls", None)
        if not tcs:
            continue
        for tc in tcs:
            tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            if target_id and tc_id != target_id:
                continue
            if tc_name != name:
                continue
            args = (tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})) or {}
            break
        if args:
            break

    if name == "search_by_vibe":
        return "liked_songs", args.get("query")
    if name == "pick_random_from_library":
        return "liked_songs", None
    if name == "discover_by_vibe":
        return "recommendation", (args.get("vibe") or "").strip() or None
    if name == "deep_discover":
        vibe = (args.get("vibe") or "").strip()
        seeds = args.get("seed_track_ids") or []
        label = vibe or (f"{len(seeds)} 首种子" if seeds else None)
        return "recommendation", label
    if name == "recommend_like":
        ref = (args.get("reference") or "").strip()
        vibe = (args.get("vibe") or "").strip()
        joined = " | ".join(p for p in (ref, vibe) if p) or None
        return "recommendation", joined
    if name == "recommend_for_me":
        vibe = (args.get("vibe") or "").strip() or None
        return "recommendation", vibe
    if name == "list_by_artist":
        artist = (args.get("artist") or "").strip() or None
        return "on_demand", artist
    return "queue", None


async def _finalize_current_play() -> Optional[dict]:
    """如果 Spotify 上有正在播放的歌，写一行 play_history 并清空 _now_playing_meta。

    用真实的 progress_ms / duration_ms 来源于 Spotify currently-playing，避免
    "用户在手机上偷偷换了首歌" 这类不同步问题。

    返回写入的元数据（debug 用）；没有可写的就返回 None。
    """
    from datetime import timedelta

    from src.agent.playback_state import clear_now_playing, get_now_playing
    from src.services.spotify.playback import get_currently_playing

    current = await get_currently_playing()
    if not current:
        clear_now_playing()
        return None

    item = current.get("item") or {}
    track_id = item.get("id")
    if not track_id:
        clear_now_playing()
        return None

    progress_ms = int(current.get("progress_ms") or 0)
    duration_ms = item.get("duration_ms")

    # 当前 agent 缓存的 meta（如果还匹配的话用它的 source/vibe_query）
    meta = get_now_playing()
    if meta and meta.track_id == track_id:
        source = meta.source
        vibe_query = meta.vibe_query
        started_at = meta.started_at_local
    else:
        source = None  # 用户手机偷换了 / 没经过 agent 触发
        vibe_query = None
        # 用 (now - progress) 倒推开始时间
        started_at = datetime.now(timezone.utc) - timedelta(milliseconds=progress_ms)

    # track_id 必须在 tracks 表（FK）— 用户在手机上随便播一首可能不在
    if not await asyncio.to_thread(_track_id_in_db, track_id):
        log.info(
            "finalize_current_play 跳过 (track %s 不在 tracks 表，源外播放)", track_id
        )
        clear_now_playing()
        return None

    try:
        await asyncio.to_thread(
            _insert_play_history,
            (track_id, started_at, progress_ms, duration_ms, source, vibe_query),
        )
    except Exception as e:  # noqa: BLE001
        log.exception("finalize_current_play 写库失败: %s", e)
    finally:
        clear_now_playing()

    return {
        "track_id": track_id,
        "played_ms": progress_ms,
        "duration_ms": duration_ms,
        "source": source,
        "vibe_query": vibe_query,
    }


def _track_id_in_db(track_id: str) -> bool:
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM tracks WHERE track_id = %s;", (track_id,))
            return cur.fetchone() is not None
    except Exception:  # noqa: BLE001
        return False


@tool
async def play_song(track_id: Optional[str] = None) -> str:
    """在 Spotify 当前 active 设备上播放一首歌（或恢复暂停的播放）。

    使用时机：
    - 用户明确说"放这首"/"听这个"/"播放 XXX" → 传 track_id
    - 用户说"继续放"/"接着听" → **留空 track_id**（resume 当前暂停的曲目）
    - 用户用"刚那首"等代指 → LLM 应从上文 search_by_vibe / recommend_like 输出里
      提取对应的 `id=...` 当 track_id 传入

    动作：
    1. 先把当前正在播的歌（如果有）写一条到 play_history（用 Spotify progress_ms 当 played_ms）
    2. 调 Spotify Web API 启动新的播放
    3. 缓存 source / vibe_query 到 _now_playing_meta（供下次 finalize 用）

    限制：
    - Spotify 端必须有 active device（用户先在手机/桌面/Phase 6.4 SDK 起一个会话）。
      没 active device → 返回提示让 DJ 反馈用户。
    - 需要 Premium。

    Args:
        track_id: Spotify 22 位 base62 ID。留空 = resume。

    Returns:
        一句中文执行结果。
    """
    from src.agent.playback_state import (
        NowPlayingMeta,
        get_now_playing,
        set_now_playing,
    )
    from src.services.spotify.playback import get_currently_playing, start_play

    tid = (track_id or "").strip() or None

    name = artist = None
    if tid:
        name, artist = await asyncio.to_thread(_lookup_track, tid)
    label = (
        f"{artist} — {name}" if name else (f"track {tid}" if tid else "当前曲目")
    )

    ok, err = await start_play(track_id=tid)
    if not ok:
        if err == "no_active_device":
            return (
                "没有 active 的 Spotify 设备 — 请先在手机/桌面 Spotify 上随便播一首，"
                "或等前端 Web Playback SDK 接入后会自动在 MoodDJ 窗口里播。"
            )
        if err == "premium_required_or_restricted":
            return "Spotify 播放控制需要 Premium 账号，或当前设备受限。"
        return f"播放失败：{err}"

    # 播放成功 → 设置新的 _now_playing meta。set_now_playing 内部会把旧 _now
    # 移到 pending，等前端 SDK push /api/events/play 时由 events 路由 pop 出归因。
    # Round 2 起本工具不再 finalize（避免和 SDK 双写）。
    if tid:
        source, vibe_query = _derive_source_from_state()
        set_now_playing(
            NowPlayingMeta(track_id=tid, source=source, vibe_query=vibe_query)
        )
        return (
            f"已开始播放「{label}」"
            if name
            else f"已开始播放 track {tid}"
        )
    return "已恢复播放"


@tool
async def pause() -> str:
    """暂停当前 Spotify 播放。

    使用时机：用户说"暂停" / "停一下" / "先停" 等。
    注意：暂停**不会**写 play_history（用户可能 resume，pause != end-of-play）。
    """
    from src.services.spotify.playback import pause_playback

    ok, err = await pause_playback()
    if not ok:
        if err == "no_active_device":
            return "当前没有正在播放的设备。"
        return f"暂停失败：{err}"
    return "已暂停。"


@tool
async def skip() -> str:
    """跳到下一首（next track）。

    使用时机：用户说"下一首" / "切歌" / "跳过这首" 等。
    被跳过的歌会由前端 SDK 通过 /api/events/play 写入 play_history（Round 2 起）。
    """
    from src.services.spotify.playback import skip_to_next

    ok, err = await skip_to_next()
    if not ok:
        if err == "no_active_device":
            return "当前没有正在播放的设备。"
        return f"切歌失败：{err}"

    return "已切到下一首。"


@tool
async def now_playing() -> str:
    """查询用户**当前正在播放**的歌曲（歌名 / 艺人 / 播放状态 / track_id）。

    使用时机：
    - 用户问"我在听什么 / 这首是谁 / 现在放的是什么歌"
    - 你需要基于"当前在播"做后续动作（如"放点和这首类似的" → 先调它拿到这首是什么，
      再把歌名/艺人传给 recommend_like）

    返回纯文本；没有任何设备在播放时返回提示语。
    """
    from src.agent.now_playing import fetch_now_playing, label

    info = await fetch_now_playing()
    if not info:
        return "当前没有正在播放的歌曲（没有活跃设备或播放已停止）。"
    state = "正在播放" if info.get("is_playing") else "已暂停"
    extra = ""
    if info.get("source"):
        extra += f"，来源：{info['source']}"
    if info.get("vibe_query"):
        extra += f"，按需求「{info['vibe_query']}」挑的"
    return f"{label(info)}（{state}）{extra}，track_id={info.get('track_id')}"


# Destructive 工具白名单 — executor 会对它们触发 HITL interrupt
# dislike_recommendation 不在这里，因为它只动本地 DB，可逆且不动 Spotify
# play_song / pause / skip 也不进，因为可逆 + 高频
DESTRUCTIVE_TOOLS: set[str] = {"remove_from_library"}

ALL_TOOLS = [
    search_by_vibe,
    discover_by_vibe,
    deep_discover,
    pick_random_from_library,
    play_track_by_name,
    list_by_artist,
    remove_from_library,
    recommend_like,
    recommend_for_me,
    dislike_recommendation,
    play_song,
    pause,
    skip,
    now_playing,
]

# ---------------------------------------------------------------------------
# 按"推荐来源"模式划分的工具集（详见 docs/recommend_source_toggle.md §3.2）
# planner 按 DJState.recommend_source 选其一暴露给 LLM —— 物理隔离，杜绝路由漂移。
#
# 设计：推荐类工具按库内/库外分流；点播/控制/负反馈类是"模式无关"的，两边都给。
# ---------------------------------------------------------------------------
_MODE_INDEPENDENT_TOOLS = [
    play_track_by_name,
    list_by_artist,
    remove_from_library,
    dislike_recommendation,
    play_song,
    pause,
    skip,
    now_playing,
]

# 库外发现（默认）：vibe → discover_by_vibe；纯推荐 → recommend_for_me；像X的 → recommend_like
DISCOVER_TOOLS = [
    discover_by_vibe,
    recommend_like,
    recommend_for_me,
    *_MODE_INDEPENDENT_TOOLS,
]

# 库内收藏：vibe → search_by_vibe（CLAP）；纯推荐 → pick_random_from_library
LIBRARY_TOOLS = [
    search_by_vibe,
    pick_random_from_library,
    *_MODE_INDEPENDENT_TOOLS,
]
