"""Spotify Liked Songs 元数据抓取模块。

从用户的 Liked Songs（已点赞的歌曲）中获取歌曲基础信息（名字、艺术家、专辑、时长、
收藏时间）。

设计要点（2026-06-02 改造为可增量）：
- **merge 模式**：重跑抓取不再覆盖整个 json，而是与现有 data/spotify_metadata.json 合并。
  已有歌只刷新 Spotify 侧字段，保留 iTunes 反查结果（itunes_*），避免逼着老歌全部重新
  反查 + 重新 embed。
- **保留移除的歌**：用户从 Liked Songs 取消收藏的歌仍留在 json（数据不丢），仅记入
  liked_removed_ids，由 import_tracks 置 in_liked_songs=FALSE。
- Spotify audio_features 端点 2024.11 已废，相关代码已删除。
"""

import json
import time
from pathlib import Path

import spotipy

ROOT_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT_DIR / "data"
METADATA_PATH = OUTPUT_DIR / "spotify_metadata.json"

# Spotify 侧字段：每次抓取都以 Spotify 为准刷新这些
SPOTIFY_FIELDS = (
    "name", "artists", "artist_ids", "album", "album_id", "duration_ms",
    "popularity", "preview_url", "external_url", "uri", "is_local", "added_at",
)


def fetch_liked_songs(sp: spotipy.Spotify) -> list[dict]:
    """获取用户的 Liked Songs（已点赞的歌曲），按 saved_tracks 返回顺序（新→旧）。"""
    tracks = []
    results = sp.current_user_saved_tracks(limit=50)

    while results:
        for item in results["items"]:
            track = item.get("track")
            if not track or not track.get("id"):
                continue

            tracks.append({
                "track_id": track["id"],
                "name": track["name"],
                "artists": [a["name"] for a in track["artists"]],
                "artist_ids": [a["id"] for a in track["artists"]],
                "album": track["album"]["name"],
                "album_id": track["album"]["id"],
                "duration_ms": track["duration_ms"],
                "popularity": track.get("popularity", 0),
                "preview_url": track.get("preview_url"),
                "external_url": track["external_urls"].get("spotify"),
                "uri": track["uri"],
                "is_local": track.get("is_local", False),
                # saved_tracks 端点在 item 层给收藏时间，之前被丢弃，现在补上
                "added_at": item.get("added_at"),
            })

        print(f"    已抓取 {len(tracks)} 首...")
        results = sp.next(results) if results.get("next") else None
        time.sleep(0.3)

    return tracks


def load_existing_tracks() -> dict[str, dict]:
    """加载现有 json 的 tracks（首次运行返回空 dict）。"""
    if not METADATA_PATH.exists():
        return {}
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f).get("tracks", {})


def merge_metadata(existing: dict[str, dict], fresh: list[dict]) -> dict:
    """把新抓取的 Liked Songs 合并进现有元数据。

    - 已有歌：只用 Spotify 字段覆盖，保留 iTunes 反查结果
    - 新歌：原样加入（iTunes 字段留空，待 enrich 补）
    - 移除的歌：留在 merged 里不删，记入 liked_removed_ids

    返回结构：
        {
            "tracks": {track_id: {...}},
            "liked_current_ids": [...],   # 当前仍在 Liked Songs 的
            "liked_removed_ids": [...],   # 曾在 json、此次不在 Liked Songs 的
        }
    """
    fresh_by_id = {t["track_id"]: t for t in fresh}
    current_ids = set(fresh_by_id)
    existing_ids = set(existing)
    removed_ids = existing_ids - current_ids

    merged: dict[str, dict] = {tid: dict(t) for tid, t in existing.items()}
    for tid, t in fresh_by_id.items():
        if tid in merged:
            # 已有歌：刷新 Spotify 字段，iTunes 字段原地保留
            for f in SPOTIFY_FIELDS:
                merged[tid][f] = t.get(f)
        else:
            merged[tid] = dict(t)

    return {
        "tracks": merged,
        "liked_current_ids": sorted(current_ids),
        "liked_removed_ids": sorted(removed_ids),
    }


def fetch_all_metadata(sp: spotipy.Spotify) -> dict:
    """抓取 Liked Songs 全量元数据并与现有 json 合并。"""
    existing = load_existing_tracks()
    print(f"现有 json: {len(existing)} 首")

    print("正在获取 Liked Songs...")
    liked = fetch_liked_songs(sp)
    print(f"  Liked Songs 共 {len(liked)} 首")

    data = merge_metadata(existing, liked)

    new_ids = set(data["liked_current_ids"]) - set(existing)
    print("\n=== 增量 diff ===")
    print(f"  新增（待 enrich + embed）: {len(new_ids)}")
    print(f"  已移除（取消收藏，置 in_liked_songs=FALSE）: {len(data['liked_removed_ids'])}")
    print(f"  当前 Liked Songs 总数: {len(data['liked_current_ids'])}")
    print(f"  json 总条目（含移除保留）: {len(data['tracks'])}")

    return data


def save_metadata(data: dict, filename: str = "spotify_metadata.json"):
    """将元数据保存到 data/ 目录。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 元数据已保存到 {output_path}")
    tracks = data["tracks"]
    has_preview = sum(1 for t in tracks.values() if t.get("itunes_preview_url"))
    print(f"  json 条目: {len(tracks)}")
    print(f"  有 iTunes 预览 URL: {has_preview}")
