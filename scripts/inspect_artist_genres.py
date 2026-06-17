"""抽查 artists 表的 LLM 打标质量。

用法：
    python scripts/inspect_artist_genres.py            # 最近 30 条已标 + 10 条未标
    python scripts/inspect_artist_genres.py --tag rock # 含某 tag 的 artist
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db.connection import conn_ctx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", help="只显示含该 tag 的 artist")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    with conn_ctx() as conn:
        with conn.cursor() as cur:
            if args.tag:
                cur.execute(
                    "SELECT name, genres FROM artists WHERE %s = ANY(genres) ORDER BY name LIMIT %s",
                    (args.tag, args.limit),
                )
                rows = cur.fetchall()
                print(f"含 tag '{args.tag}' 的 artist：{len(rows)}")
                for name, gs in rows:
                    print(f"  {name[:35]:35}  {gs}")
                return

            # 已标
            cur.execute(
                """SELECT name, genres FROM artists
                   WHERE array_length(genres, 1) IS NOT NULL
                   ORDER BY fetched_at DESC LIMIT %s""",
                (args.limit,),
            )
            print(f"=== 最近 {args.limit} 条已标 ===")
            for name, gs in cur.fetchall():
                print(f"  {name[:35]:35}  {gs}")

            # 未标
            cur.execute(
                """SELECT name FROM artists
                   WHERE array_length(genres, 1) IS NULL
                   ORDER BY fetched_at DESC LIMIT 10"""
            )
            empties = cur.fetchall()
            if empties:
                print(f"\n=== LLM 不认识的（最近 10 条）===")
                for (name,) in empties:
                    print(f"  {name}")

            # tag 频次
            cur.execute(
                """SELECT unnest(genres) as tag, COUNT(*) as cnt
                   FROM artists
                   GROUP BY tag ORDER BY cnt DESC"""
            )
            tag_rows = cur.fetchall()
            if tag_rows:
                print(f"\n=== Tag 频次（已标 artist 中）===")
                for tag, cnt in tag_rows:
                    print(f"  {tag:25}  {cnt}")


if __name__ == "__main__":
    main()
