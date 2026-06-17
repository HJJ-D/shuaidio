"""LLM 给 artist 打 genre 标签入库（Phase 4.3 Step 0）。

为什么不用 Spotify：Spotify Dev Mode 在 2026-06 前后把 genres 字段从 artist 端点
全部剥除（单个 GET 返回 None，batch / search 也是）。详见 scripts/diag_spotify_artists.py。

方案 C：用 LLM 给 ~800 个 unique artist 零样本打标，从受控词表选 0-3 个 tag。
未知艺人返回空 list（绝不猜）。详见 docs/memory_system.md §4.3。

用法：
    python scripts/fetch_artist_genres.py              # 跳过已有非空 genres 的 artist
    python scripts/fetch_artist_genres.py --force      # 全部重打
    python scripts/fetch_artist_genres.py --dry-run    # 只统计待打数量
    python scripts/fetch_artist_genres.py --limit 50   # 只跑前 N 个（调参用）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from psycopg2.extras import execute_values
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.llm import get_llm
from src.db.connection import conn_ctx

# ---------------------------------------------------------------------------
# 受控词表（~30 个）
# ---------------------------------------------------------------------------
# 选择原则：覆盖用户 1264 首 Liked Songs 主要分布（中文流行/独立 + 西方独立摇滚/民谣 +
# 日系），保留通用 pop / electronic / jazz 兜底。新增词加在末尾即可。
GENRE_VOCAB: list[str] = [
    # Pop family
    "pop", "dance-pop", "electro-pop", "synth-pop", "dream-pop",
    # Rock family
    "rock", "indie-rock", "alternative", "post-rock", "punk", "metal", "shoegaze",
    # Folk family
    "folk", "indie-folk", "singer-songwriter", "americana",
    # Electronic
    "electronic", "edm", "house", "techno", "ambient", "lo-fi",
    # Hip-hop / R&B / Soul
    "hip-hop", "r-and-b", "soul",
    # Jazz / Classical / Soundtrack
    "jazz", "classical", "soundtrack",
    # Asian / regional
    "mandopop", "c-rock", "chinese-folk", "cantopop",
    "j-pop", "j-rock", "city-pop", "k-pop",
]
VOCAB_SET = set(GENRE_VOCAB)


# ---------------------------------------------------------------------------
# Pydantic schema（LLM structured output）
# ---------------------------------------------------------------------------
class _ArtistGenres(BaseModel):
    artist_id: str = Field(description="The artist_id from input. Echo verbatim.")
    genres: list[str] = Field(
        default_factory=list,
        description=(
            "0 to 3 genre tags from the controlled vocabulary. "
            "Empty list if you don't know the artist or are unsure."
        ),
    )


class _GenreBatch(BaseModel):
    items: list[_ArtistGenres]


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a music expert. Given a list of artists, label each \
with 0-3 genre tags drawn ONLY from the controlled vocabulary below.

CONTROLLED VOCABULARY (use these exact tag strings — case-sensitive, with hyphens):
{vocab}

RULES:
1. Use ONLY tags from the vocabulary. Never invent new tags.
2. If you don't know an artist or are uncertain, return an empty list. \
DO NOT GUESS — empty is the correct answer for unknown artists.
3. Prefer 1-2 tags per artist. Use 3 only for genuinely multi-genre artists.
4. For Asian artists, prefer language/region-specific tags (mandopop, \
cantopop, j-pop, j-rock, city-pop, k-pop, chinese-folk, c-rock) when \
they apply, in addition to (or instead of) generic tags.
5. Echo each input's artist_id verbatim. Do NOT reorder or drop entries.
"""

USER_TEMPLATE = """ARTISTS TO LABEL (JSON list):

{artists_json}

Return a JSON object with key "items", each entry containing the artist_id and \
its genres list. Maintain the same order as input."""


# ---------------------------------------------------------------------------
# DB I/O
# ---------------------------------------------------------------------------
def fetch_artist_pairs(conn, skip_existing: bool = True, limit: int | None = None):
    """返回 [(artist_id, name), ...]。

    unnest + WITH ORDINALITY 把 artist_ids ↔ artists 数组对齐取出，去重。
    skip_existing=True 时跳过 artists 表里 genres 非空的（已打过标）。
    """
    sql = """
        SELECT DISTINCT u.aid, a.name
        FROM tracks t,
             unnest(t.artist_ids) WITH ORDINALITY AS u(aid, ord1),
             unnest(t.artists)    WITH ORDINALITY AS a(name, ord2)
        WHERE u.ord1 = a.ord2
          AND u.aid IS NOT NULL AND u.aid <> ''
    """
    if skip_existing:
        sql += """
          AND NOT EXISTS (
              SELECT 1 FROM artists ar
              WHERE ar.artist_id = u.aid
                AND array_length(ar.genres, 1) IS NOT NULL  -- 非空数组
          )
        """
    sql += " ORDER BY u.aid"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"

    with conn.cursor() as cur:
        cur.execute(sql)
        return cur.fetchall()


def upsert_artists(conn, rows: list[tuple]) -> None:
    """rows: [(artist_id, name, genres_list), ...]   popularity 一律写 NULL。"""
    if not rows:
        return
    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO artists (artist_id, name, genres, popularity, fetched_at)
            VALUES %s
            ON CONFLICT (artist_id) DO UPDATE SET
                name       = EXCLUDED.name,
                genres     = EXCLUDED.genres,
                fetched_at = NOW()
            """,
            rows,
            template="(%s, %s, %s, NULL, NOW())",
        )


# ---------------------------------------------------------------------------
# LLM 调用
# ---------------------------------------------------------------------------
def label_batch(llm_structured, batch: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    """对一批 artists 调 LLM 返回 [(artist_id, [genres...]), ...]"""
    import json

    artists_json = json.dumps(
        [{"artist_id": aid, "name": name} for aid, name in batch],
        ensure_ascii=False,
        indent=2,
    )
    system = SYSTEM_PROMPT.format(vocab=", ".join(GENRE_VOCAB))
    user = USER_TEMPLATE.format(artists_json=artists_json)

    resp: _GenreBatch = llm_structured.invoke(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )

    # 词表外的 tag 过滤掉（hallucination 防御）
    out: list[tuple[str, list[str]]] = []
    for item in resp.items:
        cleaned = [g for g in item.genres if g in VOCAB_SET][:3]
        out.append((item.artist_id, cleaned))
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def chunked(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="不调 LLM，只统计")
    parser.add_argument("--force", action="store_true", help="重打已有 genres 的 artist")
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个（调试用）")
    parser.add_argument("--provider", default=None, help="覆盖 LLM_PROVIDER")
    parser.add_argument("--model", default=None, help="覆盖默认 model")
    args = parser.parse_args()

    with conn_ctx() as conn:
        pairs = fetch_artist_pairs(
            conn,
            skip_existing=not args.force,
            limit=args.limit,
        )
        print(f"待打标 artist: {len(pairs)}（skip_existing={not args.force}）")

        if not pairs:
            print("没有待打标的 artist，退出。")
            return

        if args.dry_run:
            print("\n样例 10 个：")
            for aid, name in pairs[:10]:
                print(f"  {aid}  {name}")
            print("\n[dry-run] 不调 LLM，退出。")
            return

        # 词表前 8 个 / 总数提示
        print(f"词表: {len(GENRE_VOCAB)} 个 ({', '.join(GENRE_VOCAB[:8])}, ...)")

        llm = get_llm(provider=args.provider, model=args.model, temperature=0.1)
        llm_structured = llm.with_structured_output(_GenreBatch)

        batches = list(chunked(pairs, args.batch_size))
        stats = {
            "fetched": 0,
            "empty": 0,
            "labeled": 0,
            "failed_batches": 0,
            "total_tags": 0,
        }

        t0 = time.time()
        for i, batch in enumerate(batches, 1):
            try:
                labeled = label_batch(llm_structured, batch)
            except Exception as e:
                stats["failed_batches"] += 1
                print(f"  [batch {i}/{len(batches)}] LLM 失败：{type(e).__name__}: {e}")
                continue

            # 把 batch 里没在 labeled 里出现的 artist 补成空 list（LLM 漏 echo 兜底）
            labeled_map = {aid: gs for aid, gs in labeled}
            rows = []
            for aid, name in batch:
                gs = labeled_map.get(aid, [])
                rows.append((aid, name, gs))
                if gs:
                    stats["labeled"] += 1
                    stats["total_tags"] += len(gs)
                else:
                    stats["empty"] += 1
                stats["fetched"] += 1

            upsert_artists(conn, rows)
            print(
                f"  [batch {i}/{len(batches)}] size={len(batch)} "
                f"labeled={sum(1 for _, _, gs in rows if gs)} empty={sum(1 for _, _, gs in rows if not gs)}"
            )

        elapsed = time.time() - t0
        print("\n" + "=" * 60)
        print(f"已 UPSERT artist: {stats['fetched']}")
        print(f"  打到标签的: {stats['labeled']}")
        print(f"  空（LLM 不认识）: {stats['empty']}")
        print(f"  平均 tag 数: {stats['total_tags'] / max(stats['labeled'], 1):.2f}")
        print(f"失败 batch: {stats['failed_batches']}")
        print(f"耗时: {elapsed:.1f}s")

        # 全局覆盖率
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM artists WHERE array_length(genres, 1) IS NOT NULL")
            (labeled_total,) = cur.fetchone()
            cur.execute("SELECT COUNT(DISTINCT u.aid) FROM tracks t, unnest(t.artist_ids) AS u(aid) WHERE u.aid IS NOT NULL AND u.aid <> ''")
            (total_artists,) = cur.fetchone()
        coverage = labeled_total / total_artists * 100 if total_artists else 0
        print(f"全局 genre 覆盖: {labeled_total}/{total_artists} = {coverage:.1f}%")


if __name__ == "__main__":
    main()
