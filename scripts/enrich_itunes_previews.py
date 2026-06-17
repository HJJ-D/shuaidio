"""为 Liked Songs 补充 iTunes 30s 预览 URL。

用法：
    python scripts/enrich_itunes_previews.py

逻辑（2026-06-02 升级，仅作用于尚未反查的新歌）：
- 用 "artist + title" 查 iTunes Search API（limit=8 取候选）
- 按 artist 归一化匹配 + Spotify 权威 duration_ms 接近度给候选打分，选最佳
- 没有候选同时满足 artist 匹配 + 时长接近 → 标 itunes_no_preview，**不塞翻唱**
- 老歌靠 itunes_lookup_done 标记自动跳过，中断后重跑会继续
"""

import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "data" / "spotify_metadata.json"

ITUNES_ENDPOINT = "https://itunes.apple.com/search"
CHECKPOINT_EVERY = 50
SLEEP_BETWEEN = 3.0  # 避开 iTunes 20/min 限流

# 校验阈值
DURATION_TOL_MS = 6000      # artist 匹配时允许的时长偏差
DURATION_STRICT_MS = 1500   # artist 不匹配但时长几乎一致也接受（编曲翻译/romanization 情形）


def _norm(s: str | None) -> str:
    """归一化：小写 + 只保留字母数字和 CJK，去掉空格标点。"""
    if not s:
        return ""
    return re.sub(r"[^0-9a-z一-鿿]", "", s.lower())


def _artist_match(spotify_artists: list[str], itunes_artist: str | None) -> bool:
    """任一 Spotify 艺人名与 iTunes artistName 互为子串（归一化后）即算匹配。"""
    ia = _norm(itunes_artist)
    if not ia:
        return False
    for a in spotify_artists or []:
        na = _norm(a)
        if na and (na in ia or ia in na):
            return True
    return False


def pick_best_itunes(client: httpx.Client, track: dict) -> dict | None:
    """查 iTunes 候选并按 artist/duration 打分选最佳，没有合格的返回 None。"""
    artists = track.get("artists") or []
    title = track.get("name") or ""
    dur = track.get("duration_ms")
    query = f"{artists[0] if artists else ''} {title}".strip()

    try:
        resp = client.get(
            ITUNES_ENDPOINT,
            params={"term": query, "entity": "song", "limit": 8},
            timeout=10.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except Exception as e:
        print(f"      ⚠ 请求失败: {e}")
        return None

    candidates = [r for r in results if r.get("previewUrl")]
    if not candidates:
        return None

    best = None
    best_diff = None
    for r in candidates:
        a_ok = _artist_match(artists, r.get("artistName"))
        it_ms = r.get("trackTimeMillis")
        diff = abs(it_ms - dur) if (it_ms and dur) else None

        # 接受条件：artist 匹配且时长在容差内；或时长几乎完全一致
        accept = (a_ok and diff is not None and diff <= DURATION_TOL_MS) or (
            diff is not None and diff <= DURATION_STRICT_MS
        )
        if not accept:
            continue
        # 在合格候选里选时长最接近的
        if best_diff is None or diff < best_diff:
            best, best_diff = r, diff

    return best


def save_checkpoint(data: dict):
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    if not METADATA_PATH.exists():
        print(f"找不到 {METADATA_PATH}，请先运行 scripts/fetch_metadata.py")
        sys.exit(1)

    with open(METADATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    tracks = data["tracks"]
    total = len(tracks)

    pending = [tid for tid, t in tracks.items() if "itunes_lookup_done" not in t]
    done_count = total - len(pending)

    print(f"总条目: {total}")
    print(f"已反查: {done_count}")
    print(f"待反查: {len(pending)}")
    if not pending:
        print("\n全部已反查。")
        return
    eta_min = len(pending) * SLEEP_BETWEEN / 60
    print(f"预计耗时: ~{eta_min:.1f} 分钟\n")

    hits = sum(1 for t in tracks.values() if t.get("itunes_preview_url"))
    processed_this_run = 0

    with httpx.Client() as client:
        for tid in pending:
            t = tracks[tid]
            result = pick_best_itunes(client, t)

            t["itunes_lookup_done"] = True
            if result and result.get("previewUrl"):
                t["itunes_preview_url"] = result.get("previewUrl")
                t["itunes_track_id"] = result.get("trackId")
                t["itunes_artist"] = result.get("artistName")
                t["itunes_title"] = result.get("trackName")
                t["itunes_duration_ms"] = result.get("trackTimeMillis")
                t["itunes_no_preview"] = False
                hits += 1
                status = "✓"
            else:
                t["itunes_no_preview"] = True
                status = "✗ 无合格匹配"

            processed_this_run += 1
            done = done_count + processed_this_run
            artist = t["artists"][0] if t.get("artists") else ""
            print(f"  [{done}/{total}] {artist[:20]} - {t.get('name', '')[:40]} {status}")

            if processed_this_run % CHECKPOINT_EVERY == 0:
                save_checkpoint(data)
                print(f"      💾 checkpoint @ {done}/{total} | 命中 {hits}")

            time.sleep(SLEEP_BETWEEN)

    save_checkpoint(data)

    print(f"\n{'=' * 50}")
    print(f"完成！总 {total} 条")
    print(f"  有 iTunes preview URL: {hits} ({hits / total * 100:.1f}%)")
    print(f"  无合格预览: {total - hits}")


if __name__ == "__main__":
    main()
