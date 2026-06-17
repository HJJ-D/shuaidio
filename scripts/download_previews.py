"""批量下载 iTunes 30s 预览音频到本地。

用法：
    python scripts/download_previews.py

读取 data/spotify_metadata.json 中所有 itunes_preview_url，下载到
data/previews/{track_id}.m4a。已存在的文件自动跳过（断点续传）。
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "data" / "spotify_metadata.json"
PREVIEWS_DIR = ROOT_DIR / "data" / "previews"

CONCURRENCY = 8
TIMEOUT = 30.0


async def download_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    track_id: str,
    url: str,
    counter: dict,
) -> tuple[str, str]:
    """下载单个预览文件。返回 (track_id, status)。"""
    out_path = PREVIEWS_DIR / f"{track_id}.m4a"

    async with sem:
        try:
            resp = await client.get(url, timeout=TIMEOUT, follow_redirects=True)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            status = "ok"
        except Exception as e:
            status = f"error: {e}"

        counter["done"] += 1
        if counter["done"] % 50 == 0:
            print(f"  [{counter['done']}/{counter['total']}] 进度…")

        return track_id, status


async def run(tasks_meta: list[tuple[str, str]]):
    sem = asyncio.Semaphore(CONCURRENCY)
    counter = {"done": 0, "total": len(tasks_meta)}

    limits = httpx.Limits(max_connections=CONCURRENCY * 2, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(limits=limits) as client:
        tasks = [
            download_one(client, sem, tid, url, counter)
            for tid, url in tasks_meta
        ]
        return await asyncio.gather(*tasks)


def main():
    if not METADATA_PATH.exists():
        print(f"找不到 {METADATA_PATH}")
        sys.exit(1)

    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    with open(METADATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    tracks = data["tracks"]
    total = len(tracks)

    with_url = [
        (tid, t["itunes_preview_url"])
        for tid, t in tracks.items()
        if t.get("itunes_preview_url")
    ]
    print(f"总歌曲: {total}")
    print(f"有 iTunes URL: {len(with_url)}")

    pending = [
        (tid, url) for tid, url in with_url
        if not (PREVIEWS_DIR / f"{tid}.m4a").exists()
    ]
    already = len(with_url) - len(pending)
    print(f"已下载（跳过）: {already}")
    print(f"待下载: {len(pending)}\n")

    if not pending:
        print("全部已下载。")
        return

    results = asyncio.run(run(pending))

    ok = sum(1 for _, s in results if s == "ok")
    errors = [(tid, s) for tid, s in results if s != "ok"]

    print(f"\n{'=' * 50}")
    print(f"本轮下载: {len(pending)}")
    print(f"  成功: {ok}")
    print(f"  失败: {len(errors)}")

    if errors:
        print(f"\n失败样例（最多 10 个）：")
        for tid, s in errors[:10]:
            t = tracks[tid]
            artist = t["artists"][0] if t["artists"] else "?"
            print(f"  {artist} - {t['name'][:40]}: {s}")
        print(f"\n失败的歌曲可重跑此脚本继续尝试。")

    total_size_mb = sum(
        f.stat().st_size for f in PREVIEWS_DIR.glob("*.m4a")
    ) / 1024 / 1024
    print(f"\n本地预览总大小: {total_size_mb:.1f} MB")


if __name__ == "__main__":
    main()
