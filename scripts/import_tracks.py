"""把 data/ 下的元数据和 CLAP embedding 导入 PostgreSQL。

使用前提：
    docker compose up -d postgres
    psql ... -f src/db/schema.sql   # 或用脚本里的 --apply-schema 选项

用法：
    python scripts/import_tracks.py                  # 全量导入（幂等）
    python scripts/import_tracks.py --apply-schema   # 跑 schema.sql 再导入
    python scripts/import_tracks.py --dry-run        # 只统计不写库

幂等：使用 ON CONFLICT DO UPDATE，重复跑安全。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db.connection import conn_ctx, get_conn

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "data" / "spotify_metadata.json"
EMBEDDINGS_PATH = ROOT_DIR / "data" / "clap_embeddings.npz"
PREVIEWS_DIR = ROOT_DIR / "data" / "previews"
SCHEMA_PATH = ROOT_DIR / "src" / "db" / "schema.sql"

MODEL_VERSION = "music_audioset_epoch_15"


def apply_schema():
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    # 首次建库时 vector 扩展还不存在，不能让 register_vector 先跑
    conn = get_conn(register_pgvector=False)
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        print(f"[schema] 已应用 {SCHEMA_PATH}")
    finally:
        conn.close()


def load_metadata_file() -> dict:
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    return data["track_ids"].astype(str), data["embeddings"].astype(np.float32)


def to_track_row(tid: str, t: dict) -> tuple:
    preview_path = PREVIEWS_DIR / f"{tid}.m4a"
    return (
        tid,
        t.get("name") or "",
        t.get("artists") or [],
        t.get("artist_ids") or [],
        t.get("album"),
        t.get("album_id"),
        t.get("duration_ms"),
        t.get("popularity"),
        t.get("uri"),
        t.get("external_url"),
        bool(t.get("is_local", False)),
        t.get("itunes_preview_url"),
        t.get("itunes_track_id"),
        str(preview_path.relative_to(ROOT_DIR)) if preview_path.exists() else None,
        bool(t.get("itunes_no_preview", False)),
    )


TRACK_COLS = (
    "track_id", "name", "artists", "artist_ids", "album", "album_id",
    "duration_ms", "popularity", "uri", "external_url", "is_local",
    "itunes_preview_url", "itunes_track_id", "preview_local_path",
    "itunes_no_preview",
)
TRACK_UPDATE_COLS = [c for c in TRACK_COLS if c != "track_id"]


def upsert_tracks(rows: list[tuple]) -> int:
    """幂等插入。已存在的行只更新业务字段，不动 excluded / created_at / source。"""
    if not rows:
        return 0
    cols_sql = ", ".join(TRACK_COLS)
    update_sql = ", ".join(f"{c} = EXCLUDED.{c}" for c in TRACK_UPDATE_COLS)
    query = (
        f"INSERT INTO tracks ({cols_sql}) VALUES %s "
        f"ON CONFLICT (track_id) DO UPDATE SET {update_sql}"
    )
    with conn_ctx() as conn, conn.cursor() as cur:
        execute_values(cur, query, rows, page_size=500)
    return len(rows)


def upsert_embeddings(track_ids: np.ndarray, embeddings: np.ndarray,
                      valid_ids: set[str]) -> int:
    """幂等插入 embedding，跳过没有对应 track 的行。"""
    rows = []
    skipped = 0
    for tid, emb in zip(track_ids, embeddings):
        tid_s = str(tid)
        if tid_s not in valid_ids:
            skipped += 1
            continue
        rows.append((tid_s, emb, MODEL_VERSION))

    if skipped:
        print(f"[embeddings] 跳过 {skipped} 条无对应 track 的 embedding")

    if not rows:
        return 0

    query = (
        "INSERT INTO track_embeddings (track_id, embedding, model_version) "
        "VALUES %s "
        "ON CONFLICT (track_id) DO UPDATE SET "
        "  embedding = EXCLUDED.embedding, "
        "  model_version = EXCLUDED.model_version, "
        "  created_at = NOW()"
    )
    with conn_ctx() as conn, conn.cursor() as cur:
        execute_values(
            cur, query, rows,
            template="(%s, %s, %s)",
            page_size=200,
        )
    return len(rows)


def mark_liked_membership(current_ids: list[str], removed_ids: list[str] | None = None) -> tuple[int, int]:
    """按【当前 Liked Songs 全集】权威判定成员状态：in_liked_songs = (track_id ∈ current_ids)。

    与早期实现的区别（2026-06-06）：FALSE 侧不再依赖 json 的 removed diff，而是取
    current_ids 的补集。这样推荐引入但从未收藏的歌（不在 json、过去永远漏标）也会被
    正确置 FALSE。`removed_ids` 参数保留以兼容旧调用，但不再使用。

    - 在收藏中 → in_liked_songs=TRUE，清掉 liked_removed_at
    - 不在收藏中 → in_liked_songs=FALSE；liked_removed_at 仅对曾属曲库的来源
      （spotify_liked / llm_recommended_accepted）补 NOW，纯推荐保持 NULL，避免
      伪造"取消收藏时间"
    数据本身不删，仅打标记。
    """
    if not current_ids:
        # 空集会把全表判为 FALSE，几乎肯定是上游抓取失败，拒绝执行以防误清。
        print("  [warn] current_ids 为空，跳过成员标记（防止误清全表）")
        return 0, 0

    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE tracks SET in_liked_songs = TRUE, liked_removed_at = NULL "
            "WHERE track_id = ANY(%s) AND in_liked_songs IS NOT TRUE",
            (current_ids,),
        )
        n_cur = cur.rowcount
        cur.execute(
            "UPDATE tracks SET in_liked_songs = FALSE, "
            "    liked_removed_at = CASE "
            "        WHEN source IN ('spotify_liked', 'llm_recommended_accepted') "
            "        THEN COALESCE(liked_removed_at, NOW()) ELSE liked_removed_at END "
            "WHERE track_id <> ALL(%s) AND in_liked_songs IS NOT FALSE",
            (current_ids,),
        )
        n_rem = cur.rowcount
    return n_cur, n_rem


def stats():
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM tracks")
        n_tracks = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM tracks WHERE excluded = FALSE")
        n_active = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM track_embeddings")
        n_emb = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM tracks WHERE preview_local_path IS NOT NULL")
        n_prev = cur.fetchone()[0]
    print(f"  tracks         : {n_tracks} ({n_active} 未屏蔽)")
    print(f"  with preview   : {n_prev}")
    print(f"  embeddings     : {n_emb}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply-schema", action="store_true",
                        help="导入前先执行 src/db/schema.sql")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计不写库")
    args = parser.parse_args()

    if not METADATA_PATH.exists():
        sys.exit(f"找不到 {METADATA_PATH}")
    if not EMBEDDINGS_PATH.exists():
        sys.exit(f"找不到 {EMBEDDINGS_PATH}")

    if args.apply_schema:
        apply_schema()

    data = load_metadata_file()
    meta = data["tracks"]
    current_ids = data.get("liked_current_ids", [])
    removed_ids = data.get("liked_removed_ids", [])
    track_ids, embeddings = load_embeddings()

    print(f"metadata    : {len(meta)} tracks")
    print(f"embeddings  : {len(track_ids)} (dim={embeddings.shape[1]})")
    print(f"liked diff  : current={len(current_ids)} removed={len(removed_ids)}")

    if args.dry_run:
        n_with_preview = sum(1 for tid in meta if (PREVIEWS_DIR / f"{tid}.m4a").exists())
        n_meta_in_emb = sum(1 for tid in track_ids if str(tid) in meta)
        print(f"dry-run:")
        print(f"  本地预览存在 : {n_with_preview}")
        print(f"  embedding 有对应 metadata : {n_meta_in_emb}/{len(track_ids)}")
        return

    print("\n[1/3] 导入 tracks ...")
    rows = [to_track_row(tid, t) for tid, t in meta.items()]
    n = upsert_tracks(rows)
    print(f"  upserted {n}")

    print("\n[2/3] 导入 embeddings ...")
    valid_ids = set(meta.keys())
    n = upsert_embeddings(track_ids, embeddings, valid_ids)
    print(f"  upserted {n}")

    print("\n[3/3] 标记 Liked Songs 成员状态 ...")
    if current_ids or removed_ids:
        n_cur, n_rem = mark_liked_membership(current_ids, removed_ids)
        print(f"  恢复/确认在收藏: {n_cur}  | 标记已移除: {n_rem}")
    else:
        print("  json 无 liked diff（旧格式或未重新 fetch），跳过")

    print("\n=== 当前库状态 ===")
    stats()


if __name__ == "__main__":
    main()
