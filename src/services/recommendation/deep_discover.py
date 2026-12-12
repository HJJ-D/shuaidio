"""deep_discover：按键触发的"杀手锏"外部推荐编排（详见 docs/external_rec_cf.md §4）。

召回/重排分离，各司其职：
  队首 LLM   解析 vibe → {mood_vibe, 类别约束}（事实翻译，不判品味）
  元数据     artists.genres 圈语种/曲风子集（CLAP 盲区交元数据）
  CLAP       在子集内按 mood rank 选种子（库内检索是它验证过擅长的活）
  last.fm CF 种子 → 曲库外真人共听相似歌（双级：track→artist 兜底）
  聚合       共召加权排序（被多个种子召回 = 强信号）
  —— 无 LLM 品味重排：排序=CF分+确定性多样性规则；理由由现成 DJ responder 讲。

主入口 deep_discover(vibe, seed_track_ids, top_k) → list[DeepResult]。
所有同步 DB / 阻塞调用都丢线程池，不阻塞 event loop（F3）。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import httpx
import numpy as np

from src.db.connection import conn_ctx
from src.services.recommendation import lastfm
from src.services.recommendation.types import LLMCandidate, ResolvedCandidate

log = logging.getLogger(__name__)

# 调参常量
SEED_N = 8                      # 自动选种子数
EXPAND_N = 6                    # 单击地图自动扩邻域到几首
CF_TRACK_LIMIT = 50            # 每个种子取多少相似歌
FALLBACK_ARTISTS = 8          # 冷门种子退艺人级时取几个相似艺人
FALLBACK_TOPTRACKS = 5        # 每个相似艺人取几首热门
FALLBACK_DISCOUNT = 0.6       # 艺人级召回相对单曲级的折扣（match 较粗）
RESOLVE_BUDGET = 30           # 进 Spotify 解析的候选上限（控解析量）
MAX_PER_ARTIST = 2            # 多样性：每艺人最多几首
RECALL_CONCURRENCY = 4        # last.fm 并发（官方 ~5 req/s）


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Seed:
    track_id: str
    artist: str
    title: str
    w_seed: float = 1.0

    @property
    def label(self) -> str:
        return f"{self.artist} — {self.title}"


@dataclass
class CFCand:
    """聚合后的曲库外候选。"""
    artist: str
    title: str
    score: float = 0.0
    recalled_by: list[str] = field(default_factory=list)  # 召回它的种子 label


@dataclass
class DeepResult:
    track_id: str
    artist: str
    title: str
    score: float
    recalled_by: list[str]


# ===========================================================================
# §4.1 选种子
# ===========================================================================
def _tracks_meta(track_ids: list[str]) -> dict[str, tuple[str, str]]:
    """track_id → (artist, title)，从 tracks 表读。"""
    if not track_ids:
        return {}
    out: dict[str, tuple[str, str]] = {}
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id, artists, name FROM tracks WHERE track_id = ANY(%s);",
            (track_ids,),
        )
        for tid, artists, name in cur.fetchall():
            out[tid] = ((artists[0] if artists else "?"), name or "?")
    return out


def _nn_in_library(emb: np.ndarray, exclude_ids: set[str], n: int) -> list[Seed]:
    """用一首歌的 audio embedding 在库内取最近邻当种子（单击扩邻域 / centroid）。"""
    e = np.asarray(emb, dtype=np.float32)
    sql = """
        SELECT t.track_id, t.artists, t.name, 1.0 - (e.embedding <=> %(emb)s::vector) AS sim
        FROM track_embeddings e JOIN tracks t USING (track_id)
        WHERE t.excluded = FALSE AND t.in_liked_songs = TRUE
          AND t.track_id != ALL(%(excl)s)
        ORDER BY e.embedding <=> %(emb)s::vector
        LIMIT %(n)s;
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, {"emb": e, "excl": list(exclude_ids), "n": n})
        rows = cur.fetchall()
    return [
        Seed(track_id=tid, artist=(arts[0] if arts else "?"), title=name, w_seed=float(sim))
        for tid, arts, name, sim in rows
    ]


def _track_embedding(track_id: str) -> Optional[np.ndarray]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT embedding FROM track_embeddings WHERE track_id = %s;", (track_id,))
        row = cur.fetchone()
    return np.asarray(row[0], dtype=np.float32) if row and row[0] is not None else None


def _seeds_from_explicit(seed_track_ids: list[str]) -> list[Seed]:
    """显式种子（地图/在播）。单首 → CLAP 最近邻扩到 EXPAND_N（共召去噪）。"""
    meta = _tracks_meta(seed_track_ids)
    base = [
        Seed(track_id=tid, artist=meta[tid][0], title=meta[tid][1], w_seed=1.0)
        for tid in seed_track_ids if tid in meta
    ]
    if len(base) != 1:
        return base
    # 单首扩邻域
    emb = _track_embedding(base[0].track_id)
    if emb is None:
        return base
    neighbors = _nn_in_library(emb, exclude_ids={base[0].track_id}, n=EXPAND_N - 1)
    return base + neighbors


def _subset_track_ids(genres: list[str], language: Optional[str]) -> Optional[set[str]]:
    """按类别约束圈库内子集 track_id。无约束 → None（全库）。"""
    subsets: list[set[str]] = []

    if genres:
        gl = [g.lower().strip() for g in genres if g.strip()]
        if gl:
            sql = """
                SELECT DISTINCT t.track_id
                FROM tracks t JOIN artists a ON a.name = ANY(t.artists)
                WHERE t.in_liked_songs = TRUE AND t.excluded = FALSE
                  AND a.genres && %s;
            """
            with conn_ctx() as conn, conn.cursor() as cur:
                cur.execute(sql, (gl,))
                subsets.append({r[0] for r in cur.fetchall()})

    if language:
        # genre 覆盖不到的语种（主要是 english/chinese）→ 标题字符集启发式
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT track_id, name FROM tracks "
                "WHERE in_liked_songs = TRUE AND excluded = FALSE;"
            )
            rows = cur.fetchall()
        lang = language.lower()
        if lang == "english":
            subsets.append({tid for tid, name in rows if not lastfm.has_cjk(name)})
        elif lang in ("chinese", "mandarin", "cantonese", "japanese", "korean", "中文"):
            subsets.append({tid for tid, name in rows if lastfm.has_cjk(name)})

    if not subsets:
        return None
    out = subsets[0]
    for s in subsets[1:]:
        out &= s
    return out


def _clap_rank(mood_emb: np.ndarray, subset_ids: Optional[set[str]], n: int) -> list[Seed]:
    """在（子集内）按 mood embedding 取 top-n 当种子。"""
    where = ["t.excluded = FALSE", "t.in_liked_songs = TRUE"]
    params: dict = {"emb": np.asarray(mood_emb, dtype=np.float32), "n": n}
    if subset_ids is not None:
        where.append("t.track_id = ANY(%(subset)s)")
        params["subset"] = list(subset_ids)
    sql = f"""
        SELECT t.track_id, t.artists, t.name, 1.0 - (e.embedding <=> %(emb)s::vector) AS sim
        FROM track_embeddings e JOIN tracks t USING (track_id)
        WHERE {' AND '.join(where)}
        ORDER BY e.embedding <=> %(emb)s::vector
        LIMIT %(n)s;
    """  # noqa: S608 — where 由本文件常量拼接，无外部输入
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        Seed(track_id=tid, artist=(arts[0] if arts else "?"), title=name, w_seed=float(sim))
        for tid, arts, name, sim in rows
    ]


def _seeds_random(subset_ids: Optional[set[str]], n: int) -> list[Seed]:
    """无 mood 时在（子集内）随机取种子。"""
    where = ["excluded = FALSE", "in_liked_songs = TRUE"]
    params: dict = {"n": n}
    if subset_ids is not None:
        where.append("track_id = ANY(%(subset)s)")
        params["subset"] = list(subset_ids)
    sql = f"""
        SELECT track_id, artists, name FROM tracks
        WHERE {' AND '.join(where)} ORDER BY random() LIMIT %(n)s;
    """  # noqa: S608
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        Seed(track_id=tid, artist=(arts[0] if arts else "?"), title=name, w_seed=1.0)
        for tid, arts, name in rows
    ]


async def _parse_vibe(vibe: str):
    """队首 LLM：vibe → {mood_vibe, genres, language}。失败降级为整串当 mood。"""
    from pydantic import BaseModel, Field

    from src.agent.llm import get_llm, get_structured_llm, invoke_llm

    class VibeParse(BaseModel):
        mood_vibe: Optional[str] = Field(
            default=None,
            description="vibe 里描述声音/情绪/场景的部分（用于音频检索）。没有就 null。",
        )
        genres: list[str] = Field(
            default_factory=list,
            description=(
                "Spotify genre 关键词（小写英文），仅当用户提到语种/曲风约束。"
                "例: 粤语→cantopop, 国语/华语→mandopop, 日语→j-pop, 韩语→k-pop, "
                "独立摇滚→indie rock, 民谣→folk。没有就空列表。"
            ),
        )
        language: Optional[str] = Field(
            default=None,
            description="语种约束 english/chinese，仅当无对应 genre 又明确提到语种时。否则 null。",
        )

    def _call() -> VibeParse:
        llm = get_structured_llm(get_llm(temperature=0.1, managed_retries=True), VibeParse)
        return invoke_llm(llm, [
            ("system",
             "你是音乐推荐请求解析器。把用户的一句话拆成结构化字段：mood_vibe（情绪/场景/"
             "声音描述）、genres（语种/曲风→Spotify genre 关键词）、"
             "language（genre 盖不到的语种）。"
             "只做翻译抽取，不要推荐具体歌。"),
            ("human", vibe),
        ], operation="deep_discover_vibe")

    try:
        return await asyncio.to_thread(_call)
    except Exception as e:  # noqa: BLE001
        log.warning("vibe 解析失败，降级为整串当 mood: %s", e)
        return VibeParse(mood_vibe=vibe, genres=[], language=None)


# cantopop / mandopop 是 artist 级 genre，对双语艺人（陈奕迅/王菲…）分不清单曲语种。
# 这是唯一需要 LLM 事实判别的歧义对（日韩有假名/谚文、英中有字符集可分）。
_DIALECT_GENRES = {
    "cantopop": "粤语/广东话 (Cantonese)",
    "mandopop": "国语/普通话 (Mandarin Chinese)",
}


def _dialect_target(genres: Optional[list[str]]) -> Optional[str]:
    """genres 里若含方言级约束，返回给 LLM 判别用的目标语种描述；否则 None。"""
    for g in genres or []:
        t = _DIALECT_GENRES.get((g or "").lower().strip())
        if t:
            return t
    return None


async def _filter_seeds_by_dialect(seeds: list[Seed], target: str) -> list[Seed]:
    """事实分类：只保留确实是 target 语种的种子（修 artist 级 genre 的双语歧义）。

    **只在方言约束时调用**（90% 请求不触发）；LLM 只做二分类、不重排（与"砍掉品味重排"
    一致：用 LLM 的可靠面=事实判断，避开不可靠面=品味）。过滤后 <2 首则不过滤，避免召回过窄。
    """
    if len(seeds) <= 1:
        return seeds
    from pydantic import BaseModel, Field

    from src.agent.llm import get_llm, get_structured_llm, invoke_llm

    class _Keep(BaseModel):
        keep_indices: list[int] = Field(
            description=f"列表里【确实是 {target}】演唱的歌曲序号（从 0 开始）。不确定的别选。"
        )

    listing = "\n".join(f"{i}. {s.artist} — {s.title}" for i, s in enumerate(seeds))

    def _call() -> _Keep:
        llm = get_structured_llm(get_llm(temperature=0.0, managed_retries=True), _Keep)
        return invoke_llm(llm, [
            ("system",
             f"你是音乐语种判别器。根据你对每首歌的事实认知，挑出【{target}】演唱的那些。"
             "依据演唱语言本身，不是艺人国籍；不确定就不选。"),
            ("human", listing),
        ], operation="deep_discover_dialect")

    try:
        res = await asyncio.to_thread(_call)
        kept = [seeds[i] for i in (res.keep_indices or []) if 0 <= i < len(seeds)]
    except Exception as e:  # noqa: BLE001
        log.warning("种子语种过滤失败，跳过: %s", e)
        return seeds

    if len(kept) >= 2:
        log.info("语种过滤(%s): 种子 %d → %d 首", target, len(seeds), len(kept))
        return kept
    log.info("语种过滤后种子太少(%d)，保留原种子不过滤", len(kept))
    return seeds


async def _select_seeds(vibe: Optional[str], seed_track_ids: Optional[list[str]]) -> list[Seed]:
    """§4.1 三来源：显式 > vibe > 画像/随机。"""
    if seed_track_ids:
        seeds = await asyncio.to_thread(_seeds_from_explicit, seed_track_ids)
        if seeds:
            log.info("种子来源=显式：%d 首", len(seeds))
            return seeds

    if vibe and vibe.strip():
        parse = await _parse_vibe(vibe.strip())
        log.info("vibe 解析: mood=%r genres=%s lang=%s",
                 parse.mood_vibe, parse.genres, parse.language)
        subset = await asyncio.to_thread(_subset_track_ids, parse.genres, parse.language)
        if subset is not None:
            log.info("类别约束圈出库内子集 %d 首", len(subset))
            if not subset:  # 约束太严，库里没有 → 放开到全库，只靠 mood
                subset = None
        if parse.mood_vibe:
            from src.agent.tools import _l2_normalize, get_encoder

            emb = await asyncio.to_thread(
                lambda: _l2_normalize(get_encoder().encode_text([parse.mood_vibe])[0]).astype(
                    np.float32
                )
            )
            seeds = await asyncio.to_thread(_clap_rank, emb, subset, SEED_N)
        else:
            seeds = await asyncio.to_thread(_seeds_random, subset, SEED_N)

        # 方言级约束（cantopop/mandopop）：LLM 事实判别，剔掉双语艺人混进来的他语种种子。
        # 修种子=修根：CF 语言连贯，种子对了召回就对。只在此少数情况触发。
        target = _dialect_target(parse.genres)
        if target and seeds:
            seeds = await _filter_seeds_by_dialect(seeds, target)

        if seeds:
            log.info("种子来源=vibe：%d 首", len(seeds))
            return seeds

    # 无 vibe 无显式 → 随机（画像增强留待后续）
    seeds = await asyncio.to_thread(_seeds_random, None, SEED_N)
    log.info("种子来源=随机：%d 首", len(seeds))
    return seeds


# ===========================================================================
# §4.2 CF 召回 + §4.3 聚合
# ===========================================================================
async def _recall_one(client: httpx.AsyncClient, seed: Seed) -> list[lastfm.SimilarTrack]:
    """单个种子：track.getsimilar，空则退 artist.getsimilar→getTopTracks（折扣 match）。"""
    sims = await lastfm.cached_track_similar(client, seed.artist, seed.title, CF_TRACK_LIMIT)
    if sims:
        return sims
    arts = await lastfm.cached_artist_similar(client, seed.artist, limit=FALLBACK_ARTISTS)
    out: list[lastfm.SimilarTrack] = []
    for a in arts[:FALLBACK_ARTISTS]:
        tops = await lastfm.cached_artist_top_tracks(client, a.name, limit=FALLBACK_TOPTRACKS)
        for t in tops:
            out.append(lastfm.SimilarTrack(t.artist, t.title, a.match * FALLBACK_DISCOUNT))
    return out


async def _cf_recall(seeds: list[Seed]) -> list[CFCand]:
    """并发召回 + 共召加权聚合（§4.3）。返回按 score 降序的 CFCand。"""
    sem = asyncio.Semaphore(RECALL_CONCURRENCY)

    async def _job(seed: Seed):
        async with sem:
            return seed, await _recall_one(client, seed)

    async with httpx.AsyncClient() as client:
        pairs = await asyncio.gather(*[_job(s) for s in seeds])

    # 聚合：key=归一化(artist,title)；score=Σ match×w_seed；记录共召种子
    agg: dict[str, CFCand] = {}
    for seed, sims in pairs:
        for t in sims:
            key = f"{lastfm.normalize(t.artist)}\t{lastfm.normalize(t.title)}"
            if not key.strip():
                continue
            c = agg.get(key)
            if c is None:
                c = CFCand(artist=t.artist, title=t.title)
                agg[key] = c
            c.score += t.match * seed.w_seed
            if seed.label not in c.recalled_by:
                c.recalled_by.append(seed.label)
    cands = list(agg.values())
    cands.sort(key=lambda c: c.score, reverse=True)
    return cands


# ===========================================================================
# §4.3 剔库内（名字预过滤）/ §4.4 解析 / 权威过滤 / §4.5 多样性
# ===========================================================================
def _library_index() -> tuple[set[tuple[str, str]], set[str]]:
    """库内匹配索引：strict (norm_artist,norm_title) + cjk 标题集（独特性放宽）。"""
    strict: set[tuple[str, str]] = set()
    cjk_titles: set[str] = set()
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT artists, name FROM tracks WHERE in_liked_songs = TRUE;")
        for arts, name in cur.fetchall():
            a = lastfm.normalize(arts[0] if arts else "")
            t = lastfm.normalize(name or "")
            if a and t:
                strict.add((a, t))
            if t and lastfm.has_cjk(name or ""):
                cjk_titles.add(t)
    return strict, cjk_titles


def _in_library(idx, artist: str, title: str) -> bool:
    strict, cjk_titles = idx
    a, t = lastfm.normalize(artist), lastfm.normalize(title)
    if (a, t) in strict:
        return True
    if t and lastfm.has_cjk(title) and t in cjk_titles:
        return True
    return False


def _drop_track_ids(track_ids: list[str]) -> set[str]:
    """权威过滤：返回要剔除的 track_id（已在库 / 已屏蔽 / session·cooldown）。"""
    drop: set[str] = set()
    if track_ids:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT track_id FROM tracks WHERE track_id = ANY(%s) "
                "AND (in_liked_songs = TRUE OR excluded = TRUE);",
                (track_ids,),
            )
            drop |= {r[0] for r in cur.fetchall()}
    from src.services.memory import build_exclusion_set
    drop |= set(build_exclusion_set())
    return drop


async def _resolve_with_provenance(
    cands: list[CFCand],
) -> list[tuple[CFCand, ResolvedCandidate]]:
    """把 CFCand 解析成 Spotify track，保留 score/provenance 关联（按 score 序）。"""
    from src.services.recommendation.spotify_search import _search_one_sync
    from src.services.spotify.auth import get_spotify_client

    sp = await asyncio.to_thread(get_spotify_client)
    sem = asyncio.Semaphore(8)
    loop = asyncio.get_event_loop()

    async def _one(c: CFCand):
        async with sem:
            rc = await loop.run_in_executor(
                None, _search_one_sync, sp, LLMCandidate(artist=c.artist, title=c.title)
            )
            return c, rc

    results = await asyncio.gather(*[_one(c) for c in cands])
    out: list[tuple[CFCand, ResolvedCandidate]] = []
    seen: set[str] = set()
    for c, rc in results:  # cands 已按 score 降序 → 保序，dedup 保留高分先到的
        if rc is None or not rc.track_id or rc.track_id in seen:
            continue
        seen.add(rc.track_id)
        out.append((c, rc))
    return out


# ===========================================================================
# 主入口
# ===========================================================================
async def deep_discover(
    vibe: Optional[str] = None,
    seed_track_ids: Optional[list[str]] = None,
    top_k: int = 8,
    progress: Optional[Callable[[str, str], None]] = None,
) -> list[DeepResult]:
    """杀手锏外部推荐主编排（详见 docs/external_rec_cf.md §4）。

    progress(stage, detail)：可选回调，分阶段进度推给前端（耗时较长）。
    """
    top_k = max(1, min(int(top_k), 15))

    def _p(stage: str, detail: str = "") -> None:
        if progress:
            try:
                progress(stage, detail)
            except Exception:  # noqa: BLE001
                pass

    # ① 选种子
    _p("seeds", "正在挑选种子…")
    seeds = await _select_seeds(vibe, seed_track_ids)
    if not seeds:
        log.warning("没选出任何种子")
        return []

    # ② CF 召回 + ③ 聚合
    _p("recall", f"基于 {len(seeds)} 首种子召回曲库外相似歌…")
    cands = await _cf_recall(seeds)
    if not cands:
        log.warning("CF 召回为空")
        return []
    log.info("CF 聚合候选 %d 个", len(cands))

    # ③ 名字预过滤剔库内（省解析量）→ 取 top-N 进解析
    idx = await asyncio.to_thread(_library_index)
    seed_ids = {s.track_id for s in seeds}
    fresh = [c for c in cands if not _in_library(idx, c.artist, c.title)]
    fresh = fresh[:RESOLVE_BUDGET]

    # ④ Spotify 解析（保 score/provenance）
    _p("resolve", f"校验 {len(fresh)} 首候选…")
    resolved = await _resolve_with_provenance(fresh)
    if not resolved:
        log.warning("Spotify 解析后无候选")
        return []

    # 权威过滤：剔已在库/屏蔽/cooldown 以及种子本身
    drop = await asyncio.to_thread(_drop_track_ids, [rc.track_id for _, rc in resolved])
    drop |= seed_ids
    resolved = [(c, rc) for c, rc in resolved if rc.track_id not in drop]

    # ⑤ 多样性（每艺人 ≤ MAX_PER_ARTIST）→ top_k
    per_artist: dict[str, int] = {}
    chosen: list[tuple[CFCand, ResolvedCandidate]] = []
    for c, rc in resolved:  # 已按 score 序
        akey = lastfm.normalize(rc.artist)
        if per_artist.get(akey, 0) >= MAX_PER_ARTIST:
            continue
        per_artist[akey] = per_artist.get(akey, 0) + 1
        chosen.append((c, rc))
        if len(chosen) >= top_k:
            break

    if not chosen:
        return []

    # ⑥ ensure_embeddings（下游 Queue/感知轴；CLAP 不参与过滤）
    _p("finalize", f"为 {len(chosen)} 首生成预览/embedding…")
    from src.services.recommendation.itunes_enrich import ensure_embeddings
    try:
        await ensure_embeddings([rc for _, rc in chosen])
    except Exception:  # noqa: BLE001
        log.exception("ensure_embeddings 失败（不阻塞返回）")

    return [
        DeepResult(
            track_id=rc.track_id, artist=rc.artist, title=rc.title,
            score=c.score, recalled_by=c.recalled_by,
        )
        for c, rc in chosen
    ]
