"""可解释的长期记忆：30 天行为归纳 + 用户明确偏好。

原始事实仍留在 ``play_history`` / ``user_events``；本模块只存已经跨天、
跨多次播放验证过的结论。这样 Agent 能使用稳定的自然语言记忆，同时每条
结论都能通过 evidence 回溯到具体的计数和阈值。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import time as datetime_time
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from src.db.connection import conn_ctx

log = logging.getLogger(__name__)

WINDOW_DAYS = 30
_CACHE_TTL_SECONDS = 600.0
_cache: tuple[float, list["LongTermMemory"]] | None = None
_cache_lock = threading.Lock()


@dataclass(frozen=True)
class LongTermMemory:
    memory_key: str
    memory_type: str
    subject: str
    memory_text: str
    polarity: int
    confidence: float
    source: str
    evidence: dict[str, Any]


@dataclass(frozen=True)
class MemoryCandidate:
    memory_key: str
    memory_type: str
    subject: str
    memory_text: str
    polarity: int
    confidence: float
    evidence: dict[str, Any]


def _key(kind: str, subject: str, polarity: int = 1) -> str:
    normalized = " ".join(subject.lower().strip().split())
    return f"{kind}:{polarity}:{normalized}"


def _clamp_confidence(value: float) -> float:
    return round(max(0.0, min(0.95, value)), 3)


def _artist_candidates(rows: Iterable[tuple], positive_total: int) -> list[MemoryCandidate]:
    candidates: list[MemoryCandidate] = []
    for artist, plays, active_days, avg_completion in rows:
        plays, active_days = int(plays), int(active_days)
        avg_completion = float(avg_completion or 0)
        share = plays / max(positive_total, 1)
        if not (
            plays >= 5
            and active_days >= 3
            and avg_completion >= 0.70
            and (share >= 0.12 or plays >= 10)
        ):
            continue
        evidence = {
            "window_days": WINDOW_DAYS,
            "positive_plays": plays,
            "active_days": active_days,
            "avg_completion": round(avg_completion, 3),
            "positive_play_share": round(share, 3),
        }
        candidates.append(
            MemoryCandidate(
                _key("artist_affinity", str(artist)),
                "artist_affinity",
                str(artist),
                f"用户在近 {WINDOW_DAYS} 天反复听 {artist}，是稳定的艺人偏好。",
                1,
                _clamp_confidence(0.48 + plays / 50 + active_days / 30 + share / 3),
                evidence,
            )
        )
    return candidates


def _genre_candidates(rows: Iterable[tuple], positive_total: int) -> list[MemoryCandidate]:
    candidates: list[MemoryCandidate] = []
    ranked = list(rows)
    second_plays = int(ranked[1][1]) if len(ranked) > 1 else 0
    for index, (genre, plays, active_days, avg_completion) in enumerate(ranked):
        plays, active_days = int(plays), int(active_days)
        avg_completion = float(avg_completion or 0)
        share = plays / max(positive_total, 1)
        runner_up = int(ranked[index + 1][1]) if index + 1 < len(ranked) else second_plays
        dominance = plays / max(runner_up, 1)
        if not (
            plays >= 8
            and active_days >= 4
            and avg_completion >= 0.65
            and share >= 0.30
            and dominance >= 1.4
        ):
            continue
        evidence = {
            "window_days": WINDOW_DAYS,
            "positive_plays": plays,
            "active_days": active_days,
            "avg_completion": round(avg_completion, 3),
            "positive_play_share": round(share, 3),
            "dominance_vs_next_genre": round(dominance, 3),
        }
        candidates.append(
            MemoryCandidate(
                _key("genre_affinity", str(genre)),
                "genre_affinity",
                str(genre),
                f"用户近 {WINDOW_DAYS} 天明显偏向 {genre}，这不是一次性的场景选择。",
                1,
                _clamp_confidence(0.45 + share / 2 + active_days / 30 + dominance / 12),
                evidence,
            )
        )
    return candidates


def _avoid_track_candidates(rows: Iterable[tuple]) -> list[MemoryCandidate]:
    candidates: list[MemoryCandidate] = []
    for track_id, name, artist, plays, skipped, avg_completion in rows:
        plays, skipped = int(plays), int(skipped)
        skip_rate = skipped / max(plays, 1)
        avg_completion = float(avg_completion or 0)
        if not (plays >= 4 and skipped >= 3 and skip_rate >= 0.70 and avg_completion <= 0.30):
            continue
        evidence = {
            "window_days": WINDOW_DAYS,
            "plays": plays,
            "early_skips": skipped,
            "early_skip_rate": round(skip_rate, 3),
            "avg_completion": round(avg_completion, 3),
            "track_id": str(track_id),
        }
        subject = f"{artist} — {name}"
        candidates.append(
            MemoryCandidate(
                _key("avoid_track", str(track_id), -1),
                "avoid_track",
                subject,
                f"用户多次早跳 {subject}，近期不要主动推荐。",
                -1,
                _clamp_confidence(0.45 + skip_rate / 3 + skipped / 20),
                evidence,
            )
        )
    return candidates


def _mood_genre_candidates(rows: Iterable[tuple]) -> list[MemoryCandidate]:
    candidates: list[MemoryCandidate] = []
    for vibe, genre, plays, active_days, avg_completion, vibe_total in rows:
        plays, active_days, vibe_total = int(plays), int(active_days), int(vibe_total)
        avg_completion = float(avg_completion or 0)
        share = plays / max(vibe_total, 1)
        if not (plays >= 4 and active_days >= 3 and avg_completion >= 0.70 and share >= 0.60):
            continue
        subject = f"{vibe} → {genre}"
        evidence = {
            "window_days": WINDOW_DAYS,
            "vibe_query": str(vibe),
            "genre": str(genre),
            "positive_plays": plays,
            "active_days": active_days,
            "avg_completion": round(avg_completion, 3),
            "genre_share_within_vibe": round(share, 3),
        }
        candidates.append(
            MemoryCandidate(
                _key("mood_genre_affinity", subject),
                "mood_genre_affinity",
                subject,
                f"当用户想听「{vibe}」时，通常会完整听完 {genre}。",
                1,
                _clamp_confidence(0.42 + share / 3 + active_days / 30 + plays / 40),
                evidence,
            )
        )
    return candidates


def _query_behavioral_candidates(conn) -> list[MemoryCandidate]:
    interval = f"{WINDOW_DAYS} days"
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM play_history
            WHERE started_at >= NOW() - %s::interval
              AND completion_ratio >= 0.65
            """,
            (interval,),
        )
        positive_total = int(cur.fetchone()[0] or 0)
        if positive_total < 8:
            return []

        cur.execute(
            """
            SELECT t.artists[1], COUNT(*), COUNT(DISTINCT ph.started_at::date),
                   AVG(ph.completion_ratio)
            FROM play_history ph
            JOIN tracks t USING (track_id)
            WHERE ph.started_at >= NOW() - %s::interval
              AND ph.completion_ratio >= 0.65
              AND t.artists[1] IS NOT NULL
            GROUP BY t.artists[1]
            ORDER BY COUNT(*) DESC
            LIMIT 20
            """,
            (interval,),
        )
        artist_rows = cur.fetchall()

        cur.execute(
            """
            SELECT genre, COUNT(*), COUNT(DISTINCT ph.started_at::date),
                   AVG(ph.completion_ratio)
            FROM play_history ph
            JOIN tracks t USING (track_id)
            JOIN artists a ON a.artist_id = t.artist_ids[1]
            CROSS JOIN LATERAL unnest(a.genres) AS genre
            WHERE ph.started_at >= NOW() - %s::interval
              AND ph.completion_ratio >= 0.65
            GROUP BY genre
            ORDER BY COUNT(*) DESC
            LIMIT 20
            """,
            (interval,),
        )
        genre_rows = cur.fetchall()

        cur.execute(
            """
            SELECT ph.track_id, t.name, t.artists[1], COUNT(*),
                   COUNT(*) FILTER (WHERE ph.completion_ratio < 0.25),
                   AVG(ph.completion_ratio)
            FROM play_history ph
            JOIN tracks t USING (track_id)
            WHERE ph.started_at >= NOW() - %s::interval
              AND ph.completion_ratio IS NOT NULL
            GROUP BY ph.track_id, t.name, t.artists[1]
            HAVING COUNT(*) >= 4
            ORDER BY COUNT(*) FILTER (WHERE ph.completion_ratio < 0.25) DESC
            LIMIT 20
            """,
            (interval,),
        )
        avoid_rows = cur.fetchall()

        cur.execute(
            """
            WITH positive AS (
                SELECT ph.started_at, ph.completion_ratio, lower(trim(ph.vibe_query)) AS vibe,
                       a.genres
                FROM play_history ph
                JOIN tracks t USING (track_id)
                JOIN artists a ON a.artist_id = t.artist_ids[1]
                WHERE ph.started_at >= NOW() - %s::interval
                  AND ph.completion_ratio >= 0.65
                  AND ph.vibe_query IS NOT NULL
                  AND length(trim(ph.vibe_query)) BETWEEN 2 AND 120
            ), grouped AS (
                SELECT vibe, genre, COUNT(*) AS plays,
                       COUNT(DISTINCT started_at::date) AS active_days,
                       AVG(completion_ratio) AS avg_completion
                FROM positive
                CROSS JOIN LATERAL unnest(genres) AS genre
                GROUP BY vibe, genre
            ), totals AS (
                SELECT vibe, COUNT(*) AS vibe_total FROM positive GROUP BY vibe
            )
            SELECT g.vibe, g.genre, g.plays, g.active_days, g.avg_completion, t.vibe_total
            FROM grouped g JOIN totals t USING (vibe)
            ORDER BY g.plays DESC
            LIMIT 30
            """,
            (interval,),
        )
        mood_rows = cur.fetchall()

    return [
        *_artist_candidates(artist_rows, positive_total),
        *_genre_candidates(genre_rows, positive_total),
        *_avoid_track_candidates(avoid_rows),
        *_mood_genre_candidates(mood_rows),
    ]


def _upsert_candidates(conn, candidates: Iterable[MemoryCandidate], source: str) -> int:
    count = 0
    with conn.cursor() as cur:
        for item in candidates:
            cur.execute(
                """
                INSERT INTO long_term_memories (
                    memory_key, memory_type, subject, memory_text, polarity,
                    confidence, source, evidence, first_observed_at, last_observed_at, active
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW(), NOW(), TRUE)
                ON CONFLICT (memory_key) DO UPDATE SET
                    memory_type = EXCLUDED.memory_type,
                    subject = EXCLUDED.subject,
                    memory_text = EXCLUDED.memory_text,
                    polarity = EXCLUDED.polarity,
                    confidence = EXCLUDED.confidence,
                    source = EXCLUDED.source,
                    evidence = EXCLUDED.evidence,
                    last_observed_at = NOW(),
                    active = TRUE,
                    updated_at = NOW()
                """,
                (
                    item.memory_key,
                    item.memory_type,
                    item.subject,
                    item.memory_text,
                    item.polarity,
                    item.confidence,
                    source,
                    json.dumps(item.evidence, ensure_ascii=False),
                ),
            )
            count += 1
    return count


def refresh_long_term_memories() -> int:
    """归纳近 30 天行为；只有本次仍达阈值的自动记忆保持 active。"""
    started_at = datetime.now()
    with conn_ctx() as conn:
        candidates = _query_behavioral_candidates(conn)
        count = _upsert_candidates(conn, candidates, "behavioral_digest")
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE long_term_memories
                SET active = FALSE, updated_at = NOW()
                WHERE source = 'behavioral_digest'
                  AND active = TRUE
                  AND last_observed_at < %s
                """,
                (started_at,),
            )
    invalidate_long_term_cache()
    log.info("long-term memory digest completed: %d active candidates", count)
    return count


_EXPLICIT_RE = re.compile(
    r"(?:我\s*)?(?P<negative>不喜欢|不想听|别再(?:给我)?(?:推荐|放)|不要(?:给我)?(?:推荐|放))\s*(?P<target>.{2,60}?)(?:[。！!，,；;]|$)"
    r"|(?:我\s*)?(?P<positive>很喜欢|特别喜欢|比较喜欢|偏爱|爱听|常听)\s*(?P<liked>.{2,60}?)(?:[。！!，,；;]|$)"
    r"|(?:(?:以后|今后|之后|每次|默认|记住).{0,18}?)(?P<request>喜欢|想听|要听|不要|别放)\s*(?P<requested>.{2,60}?)(?:[。！!，,；;]|$)",
    re.IGNORECASE,
)
_NON_SPECIFIC_TARGETS = {"这首", "那首", "这歌", "那歌", "它", "音乐", "歌曲"}


def extract_explicit_preferences(text: str) -> list[MemoryCandidate]:
    """提取有明确长期语义的偏好，不把普通的一次性点歌写进长期记忆。"""
    results: list[MemoryCandidate] = []
    for match in _EXPLICIT_RE.finditer(text):
        negative = bool(match.group("negative")) or match.group("request") in {"不要", "别放"}
        target = match.group("target") or match.group("liked") or match.group("requested") or ""
        target = target.strip(" ：:、，,。！!；;\"'“”")
        if len(target) < 2 or target in _NON_SPECIFIC_TARGETS:
            continue
        polarity = -1 if negative else 1
        text_line = (
            f"用户明确表示不喜欢「{target}」，除非主动要求，否则不要推荐。"
            if polarity < 0
            else f"用户明确表示喜欢「{target}」，可作为后续推荐的稳定偏好。"
        )
        results.append(
            MemoryCandidate(
                _key("explicit_preference", target, polarity),
                "explicit_preference",
                target,
                text_line,
                polarity,
                0.9,
                {"statement": text[:500], "extraction": "rule_based_explicit_preference"},
            )
        )
    return results


def record_explicit_preferences(text: str) -> int:
    candidates = extract_explicit_preferences(text)
    if not candidates:
        return 0
    with conn_ctx() as conn:
        count = _upsert_candidates(conn, candidates, "explicit_statement")
    invalidate_long_term_cache()
    return count


def invalidate_long_term_cache() -> None:
    global _cache
    with _cache_lock:
        _cache = None


def get_long_term_memories(*, limit: int = 12, force_refresh: bool = False) -> list[LongTermMemory]:
    global _cache
    if not force_refresh:
        with _cache_lock:
            if _cache is not None and time.time() - _cache[0] < _CACHE_TTL_SECONDS:
                return _cache[1][:limit]
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT memory_key, memory_type, subject, memory_text, polarity,
                   confidence, source, evidence
            FROM long_term_memories
            WHERE active = TRUE
            ORDER BY polarity DESC, confidence DESC, updated_at DESC
            LIMIT 50
            """
        )
        rows = cur.fetchall()
    memories = [
        LongTermMemory(
            memory_key=row[0],
            memory_type=row[1],
            subject=row[2],
            memory_text=row[3],
            polarity=int(row[4]),
            confidence=float(row[5]),
            source=row[6],
            evidence=row[7] if isinstance(row[7], dict) else json.loads(row[7] or "{}"),
        )
        for row in rows
    ]
    with _cache_lock:
        _cache = (time.time(), memories)
    return memories[:limit]


def format_long_term_for_prompt(memories: Iterable[LongTermMemory]) -> str:
    items = list(memories)
    if not items:
        return ""
    positive = [m.memory_text for m in items if m.polarity > 0]
    negative = [m.memory_text for m in items if m.polarity < 0]
    lines = ["# 长期记忆（已由重复行为或用户明确表达验证）"]
    lines.extend(f"  - {text}" for text in positive[:8])
    lines.extend(f"  - {text}" for text in negative[:4])
    lines.append("  - 仅在与当前请求相关时自然使用；当前请求优先于这些记忆。")
    return "\n".join(lines)


def _schedule_settings() -> tuple[ZoneInfo, int, int]:
    timezone = ZoneInfo(os.environ.get("LONG_TERM_MEMORY_TIMEZONE", "Asia/Shanghai"))
    hour = min(23, max(0, int(os.environ.get("LONG_TERM_MEMORY_HOUR", "3"))))
    minute = min(59, max(0, int(os.environ.get("LONG_TERM_MEMORY_MINUTE", "15"))))
    return timezone, hour, minute


def _claim_daily_run(run_date) -> bool:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO long_term_memory_runs (run_date, status)
            VALUES (%s, 'running')
            ON CONFLICT (run_date) DO UPDATE SET
                status = 'running', started_at = NOW(), completed_at = NULL, error = NULL
            WHERE long_term_memory_runs.status = 'failed'
               OR (long_term_memory_runs.status = 'running'
                   AND long_term_memory_runs.started_at < NOW() - INTERVAL '2 hours')
            RETURNING run_date
            """,
            (run_date,),
        )
        return cur.fetchone() is not None


def run_daily_digest_if_due(now: datetime | None = None) -> bool:
    """在配置时间后执行一次；重启后的当天补跑和多进程去重都由 run 表处理。"""
    timezone, hour, minute = _schedule_settings()
    local_now = (now or datetime.now(timezone)).astimezone(timezone)
    if local_now.time() < datetime_time(hour, minute):
        return False
    run_date = local_now.date()
    if not _claim_daily_run(run_date):
        return False
    try:
        count = refresh_long_term_memories()
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE long_term_memory_runs
                SET status = 'succeeded', completed_at = NOW(), candidate_count = %s
                WHERE run_date = %s
                """,
                (count, run_date),
            )
        return True
    except Exception as exc:  # noqa: BLE001
        log.exception("long-term memory digest failed")
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE long_term_memory_runs SET status = 'failed', error = %s
                WHERE run_date = %s
                """,
                (str(exc)[:2000], run_date),
            )
        return False


async def _scheduler_loop() -> None:
    while True:
        await asyncio.to_thread(run_daily_digest_if_due)
        timezone, hour, minute = _schedule_settings()
        now = datetime.now(timezone)
        tomorrow = now.date().fromordinal(now.date().toordinal() + 1)
        next_run = datetime.combine(tomorrow, datetime_time(hour, minute), tzinfo=timezone)
        await asyncio.sleep(max(1.0, (next_run - now).total_seconds()))


def start_long_term_memory_scheduler() -> asyncio.Task[None]:
    """启动应用内每日任务；调用方在 FastAPI lifespan 关闭时取消它。"""
    return asyncio.create_task(_scheduler_loop(), name="long-term-memory-digest")
