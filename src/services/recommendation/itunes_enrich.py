"""新候选歌的 iTunes 预览 + CLAP encode + 入库。

针对一批 ResolvedCandidate：
1. 入 tracks 表（幂等，source='llm_recommended_shown'）
2. 已有 embedding 的 → 跳过，直接复用
3. 没有 embedding 的 → iTunes Search → 下载 30s → CLAP encode → 入 track_embeddings
4. iTunes 反查失败 → 标 tracks.itunes_no_preview=TRUE（决策 3 失败缓存）

返回：dict[track_id, embedding | None]
    embedding 为 None 表示该歌最终没有可用 embedding（重排时会被排到末尾）。
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import threading
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

from src.db.connection import conn_ctx
from src.services.recommendation.types import ResolvedCandidate

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
PREVIEWS_DIR = ROOT_DIR / "data" / "previews"
ITUNES_ENDPOINT = "https://itunes.apple.com/search"

DEFAULT_CONCURRENCY = 6
DOWNLOAD_TIMEOUT = 20.0
ITUNES_TIMEOUT = 10.0

MODEL_VERSION = "music_audioset_epoch_15"


# ---------------------------------------------------------------------------
# AAC/M4A 解码兜底
# ---------------------------------------------------------------------------
# 本地 conda env 没装 FFmpeg，soundfile 无法直接读 iTunes 的 m4a (AAC)。
# 用 imageio-ffmpeg 提供的 bundled FFmpeg 把 m4a 转成 48k mono wav，CLAP
# 编码器（内部用 librosa→soundfile）就能直接读 wav。
# Phase 1 的 m4a 是在 Berzelius A100 上 encode 的，本地不需要解码。
_FFMPEG_EXE: Optional[str] = None


def _ffmpeg_exe() -> str:
    global _FFMPEG_EXE
    if _FFMPEG_EXE is None:
        import imageio_ffmpeg  # lazy import

        _FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
    return _FFMPEG_EXE


def _m4a_to_wav(m4a_path: Path) -> Optional[Path]:
    """同步执行 ffmpeg，输出和 m4a 同目录同名的 .wav (48kHz mono)。

    返回 wav 路径；失败返回 None。在 thread pool 里跑，不阻塞 event loop。
    """
    wav_path = m4a_path.with_suffix(".wav")
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path
    try:
        result = subprocess.run(
            [
                _ffmpeg_exe(), "-y",
                "-i", str(m4a_path),
                "-ar", "48000", "-ac", "1",
                "-f", "wav",
                str(wav_path),
            ],
            capture_output=True, timeout=30,
        )
        if result.returncode != 0:
            log.warning(
                "ffmpeg m4a→wav 失败 path=%s stderr=%s",
                m4a_path.name, result.stderr[-200:].decode("utf-8", errors="replace"),
            )
            return None
        return wav_path
    except Exception as e:  # noqa: BLE001
        log.warning("ffmpeg 调用异常 path=%s err=%s", m4a_path.name, e)
        return None


# ---------------------------------------------------------------------------
# 入库辅助
# ---------------------------------------------------------------------------
def _upsert_tracks(candidates: list[ResolvedCandidate]) -> None:
    """幂等 insert/update tracks 表（source='llm_recommended_shown'）。

    已存在的歌只更新 uri / album / duration_ms，不动 source / excluded / added_at。
    """
    if not candidates:
        return
    rows = [
        (
            c.track_id,
            c.title,
            [c.artist] if c.artist else [],
            c.album,
            c.duration_ms,
            c.spotify_uri,
        )
        for c in candidates
    ]
    # in_liked_songs=FALSE：推荐歌未进 Liked Songs 前不算曲库成员。若用户后续在
    # Spotify 收藏，下次 import_tracks 的 mark_liked_membership 会按全集权威置 TRUE。
    # ON CONFLICT 故意不碰 in_liked_songs —— 已收藏的歌被重推时不应被重置回 FALSE。
    sql = """
        INSERT INTO tracks (
            track_id, name, artists, album, duration_ms, uri, source, in_liked_songs
        ) VALUES (%s, %s, %s, %s, %s, %s, 'llm_recommended_shown', FALSE)
        ON CONFLICT (track_id) DO UPDATE SET
            uri = COALESCE(EXCLUDED.uri, tracks.uri),
            album = COALESCE(EXCLUDED.album, tracks.album),
            duration_ms = COALESCE(EXCLUDED.duration_ms, tracks.duration_ms);
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        for row in rows:
            cur.execute(sql, row)


def _query_existing_state(track_ids: list[str]) -> dict[str, dict]:
    """批量查每个 track 的:
        - has_embedding: bool
        - itunes_no_preview: bool
        - itunes_preview_url: str | None
        - preview_local_path: str | None
        - artists / name: 用于 iTunes 查询
        - embedding: numpy | None（已有则直接复用）
    """
    if not track_ids:
        return {}
    sql = """
        SELECT t.track_id, t.name, t.artists, t.itunes_no_preview,
               t.itunes_preview_url, t.preview_local_path,
               e.embedding IS NOT NULL AS has_embedding,
               e.embedding
        FROM tracks t
        LEFT JOIN track_embeddings e USING (track_id)
        WHERE t.track_id = ANY(%s);
    """
    out: dict[str, dict] = {}
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (track_ids,))
        for tid, name, artists, no_prev, prev_url, prev_path, has_emb, emb in cur.fetchall():
            out[tid] = {
                "name": name,
                "artists": artists or [],
                "itunes_no_preview": bool(no_prev),
                "itunes_preview_url": prev_url,
                "preview_local_path": prev_path,
                "has_embedding": bool(has_emb),
                "embedding": (
                    np.asarray(emb, dtype=np.float32) if emb is not None else None
                ),
            }
    return out


def _mark_no_preview(track_ids: list[str]) -> None:
    """决策 3 失败缓存。"""
    if not track_ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE tracks SET itunes_no_preview = TRUE WHERE track_id = ANY(%s);",
            (track_ids,),
        )


def _save_preview_url(track_id: str, preview_url: str, local_path: str) -> None:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE tracks
            SET itunes_preview_url = %s, preview_local_path = %s
            WHERE track_id = %s;
            """,
            (preview_url, local_path, track_id),
        )


def _save_embedding(track_id: str, embedding: np.ndarray) -> None:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO track_embeddings (track_id, embedding, model_version)
            VALUES (%s, %s, %s)
            ON CONFLICT (track_id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                model_version = EXCLUDED.model_version;
            """,
            (track_id, embedding.astype(np.float32), MODEL_VERSION),
        )


# ---------------------------------------------------------------------------
# iTunes / 下载
# ---------------------------------------------------------------------------
async def _itunes_lookup(
    client: httpx.AsyncClient, artist: str, title: str
) -> Optional[dict]:
    """异步 iTunes Search。命中返回首条，否则 None。"""
    query = f"{artist} {title}".strip()
    try:
        resp = await client.get(
            ITUNES_ENDPOINT,
            params={"term": query, "entity": "song", "limit": 1},
            timeout=ITUNES_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return results[0] if results else None
    except Exception as e:  # noqa: BLE001
        log.warning("iTunes 查询失败 q=%r err=%s", query, e)
        return None


async def _download_preview(
    client: httpx.AsyncClient, url: str, dest: Path
) -> bool:
    try:
        resp = await client.get(url, timeout=DOWNLOAD_TIMEOUT, follow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("下载预览失败 url=%s err=%s", url, e)
        return False


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
async def ensure_embeddings(
    candidates: list[ResolvedCandidate],
    concurrency: int = DEFAULT_CONCURRENCY,
) -> dict[str, Optional[np.ndarray]]:
    """主入口：保证 candidates 有 embedding（能拿到的尽量拿）。

    流程：
    1. upsert tracks（让 candidates 都存在于 tracks 表）
    2. 查每个 track 现有状态
    3. 没 embedding 且未标 no_preview 的 → 走 iTunes 路径
    4. iTunes 拿到 preview_url → 并发下载 → CLAP batch encode
    5. iTunes 没结果 → 标 itunes_no_preview=TRUE

    返回 {track_id: embedding | None}
    """
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    # 同步 DB 一律丢线程池，别阻塞 event loop（F3）
    await asyncio.to_thread(_upsert_tracks, candidates)

    track_ids = [c.track_id for c in candidates]
    state = await asyncio.to_thread(_query_existing_state, track_ids)

    # 分流：已有 embedding 的直接收集，没有的等会儿处理
    result: dict[str, Optional[np.ndarray]] = {}
    need_itunes: list[ResolvedCandidate] = []

    for c in candidates:
        st = state.get(c.track_id)
        if st is None:
            # upsert 完应该都有，防御性
            result[c.track_id] = None
            continue
        if st["has_embedding"]:
            result[c.track_id] = st["embedding"]
            continue
        if st["itunes_no_preview"]:
            # 之前查过 iTunes 没预览，跳过
            log.info("跳过（itunes_no_preview）: %s", c.track_id)
            result[c.track_id] = None
            continue
        # 如果之前已经下载过预览但没生成 embedding（不太可能但兜底）
        if st["preview_local_path"]:
            need_itunes.append(c)  # 走下游 encode 路径，路径已存在
        else:
            need_itunes.append(c)

    if not need_itunes:
        return result

    # ---- iTunes 查询 + 下载 ----
    sem = asyncio.Semaphore(concurrency)
    downloaded: list[tuple[ResolvedCandidate, Path]] = []
    to_mark_no_preview: list[str] = []

    async with httpx.AsyncClient() as client:
        async def _process(c: ResolvedCandidate) -> None:
            async with sem:
                st = state.get(c.track_id, {})
                preview_local = st.get("preview_local_path")
                preview_url = st.get("itunes_preview_url")
                loop = asyncio.get_event_loop()

                # 已经下载过的直接用（preview_local_path 可能是 m4a 或 wav）
                if preview_local:
                    p = ROOT_DIR / preview_local
                    if p.exists():
                        # 如果存的是 m4a，需要在本地 decode 成 wav 才能 encode
                        if p.suffix.lower() == ".m4a":
                            wav = await loop.run_in_executor(None, _m4a_to_wav, p)
                            if wav is None:
                                to_mark_no_preview.append(c.track_id)
                                return
                            downloaded.append((c, wav))
                        else:
                            downloaded.append((c, p))
                        return

                # 拿 preview_url（已有就用，没有就 iTunes 查）
                if not preview_url:
                    item = await _itunes_lookup(client, c.artist, c.title)
                    if not item or not item.get("previewUrl"):
                        to_mark_no_preview.append(c.track_id)
                        return
                    preview_url = item["previewUrl"]

                m4a_dest = PREVIEWS_DIR / f"{c.track_id}.m4a"
                ok = await _download_preview(client, preview_url, m4a_dest)
                if not ok:
                    to_mark_no_preview.append(c.track_id)
                    return

                # m4a → wav (subprocess ffmpeg)
                wav_dest = await loop.run_in_executor(None, _m4a_to_wav, m4a_dest)
                if wav_dest is None:
                    # 解码失败也标 no_preview，避免下次再试
                    to_mark_no_preview.append(c.track_id)
                    return

                rel_path = str(wav_dest.relative_to(ROOT_DIR))
                await asyncio.to_thread(
                    _save_preview_url, c.track_id, preview_url, rel_path
                )
                downloaded.append((c, wav_dest))

        await asyncio.gather(*[_process(c) for c in need_itunes])

    # 标记失败缓存
    if to_mark_no_preview:
        await asyncio.to_thread(_mark_no_preview, to_mark_no_preview)
        for tid in to_mark_no_preview:
            result[tid] = None

    if not downloaded:
        return result

    # ---- CLAP batch encode ----
    paths = [str(p) for _, p in downloaded]
    try:
        from src.agent.tools import get_encoder  # 复用全局 encoder 单例

        encoder = get_encoder()
        embs = encoder.encode_audio_files(paths, batch_size=16, verbose=False)
        # 入库 + 写 result（_save_embedding 同步 DB 丢线程池，F3）
        for (c, _), emb in zip(downloaded, embs):
            await asyncio.to_thread(_save_embedding, c.track_id, emb)
            result[c.track_id] = emb.astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.exception("CLAP encode 失败: %s", e)
        for c, _ in downloaded:
            result[c.track_id] = None

    return result


# ---------------------------------------------------------------------------
# 在线触发层（新收藏一首歌 → 立即补 embedding）
#
# 用户路径有二，都先把元数据落本地表，再触发这里补 embedding：
#   ① 前端点爱心收藏（api/library/like）
#   ② 外部设备已收藏、播放时 is-liked 回填（api/library/is-liked）
# 另外后端启动时扫一遍补漏（reconcile_missing_embeddings）。
#
# 关键约束：
#   - CLAP encode 是阻塞调用，必须在独立线程的新事件循环里跑（run_embedding_blocking），
#     不能丢到主 Selector 事件循环上（会卡 chat/SSE/checkpointer）。
#   - 全局锁串行化，避免多个后台 job 并发 encode 抢同一个 GPU encoder。
#   - ensure_embeddings 本身幂等：已有 embedding / 已标 itunes_no_preview 的会跳过。
# ---------------------------------------------------------------------------
_embed_lock = threading.Lock()


def _candidates_from_db(track_ids: list[str]) -> list[ResolvedCandidate]:
    """从 tracks 表读元数据，构造 ResolvedCandidate（iTunes 查询要 artist/title）。"""
    if not track_ids:
        return []
    sql = """
        SELECT track_id, artists, name, uri, album, duration_ms
        FROM tracks WHERE track_id = ANY(%s);
    """
    out: list[ResolvedCandidate] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (list(track_ids),))
        for tid, artists, name, uri, album, dur in cur.fetchall():
            out.append(
                ResolvedCandidate(
                    track_id=tid,
                    artist=(artists[0] if artists else ""),
                    title=name or "",
                    spotify_uri=uri or "",
                    album=album,
                    duration_ms=dur,
                )
            )
    return out


async def ensure_embeddings_for_ids(
    track_ids: list[str],
) -> dict[str, Optional[np.ndarray]]:
    """按 track_id 触发 embedding 生成（元数据从 tracks 表读）。幂等。

    前提：track 必须已在 tracks 表（由 like / backfill 先落库），否则被静默跳过。
    """
    cands = await asyncio.to_thread(_candidates_from_db, list(track_ids))
    if not cands:
        return {}
    return await ensure_embeddings(cands)


def run_embedding_blocking(track_ids: list[str]) -> None:
    """同步阻塞包装，供 FastAPI BackgroundTasks / 后台线程调用。

    在独立线程的新事件循环里跑（asyncio.run），避免阻塞主 Selector 循环；全局锁
    串行化多个后台 job。失败仅 log，不影响调用方（like 本身已成功）。
    """
    ids = [t for t in (track_ids or []) if t]
    if not ids:
        return
    with _embed_lock:
        try:
            asyncio.run(ensure_embeddings_for_ids(ids))
        except Exception:  # noqa: BLE001
            log.exception("后台 embedding 生成失败 ids=%s", ids)

    # embedding 落库后，增量把新歌放进歌单地图（不重算 UMAP；失败不影响 embedding）。
    # 锁外执行——纯 DB 操作，不碰 GPU。
    try:
        from src.services.clustering import place_tracks_in_map

        place_tracks_in_map(ids)
    except Exception:  # noqa: BLE001
        log.exception("后台地图增量放置失败 ids=%s", ids)


def _missing_embedding_ids() -> list[str]:
    """曲库（in_liked=TRUE）里未屏蔽、未标 no_preview、且缺 embedding 的歌。"""
    sql = """
        SELECT t.track_id
        FROM tracks t
        WHERE t.in_liked_songs = TRUE
          AND t.excluded = FALSE
          AND t.itunes_no_preview = FALSE
          AND NOT EXISTS (
              SELECT 1 FROM track_embeddings e WHERE e.track_id = t.track_id
          );
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql)
        return [r[0] for r in cur.fetchall()]


def start_reconcile_missing_embeddings() -> None:
    """后端启动时后台补齐缺 embedding 的曲库歌。daemon 线程，不阻塞启动。

    兜底两类漏网：① 后台任务因进程重启丢失；② 历史遗留缺 embedding 的歌。
    iTunes 反查不到的会被 ensure_embeddings 标 itunes_no_preview，下次启动自动跳过。
    """

    def _run() -> None:
        try:
            ids = _missing_embedding_ids()
            if not ids:
                log.info("[reconcile] embedding 无缺口")
                return
            log.info("[reconcile] %d 首缺 embedding，后台补齐中 ...", len(ids))
            run_embedding_blocking(ids)
            log.info("[reconcile] embedding 补齐完成")
        except Exception:  # noqa: BLE001
            log.exception("[reconcile] embedding 补漏失败")

    threading.Thread(target=_run, name="embed-reconcile", daemon=True).start()
