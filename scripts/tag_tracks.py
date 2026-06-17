"""Phase 3 Step 1：LLM 逐首打标签（mood / scene / style）→ track_tags。

模型默认 gpt-5.4-mini（A/B 实测 ≈ Gemini Pro，更便宜；Gemini Pro 2026-04 起付费），
6 首/批，节流 8s，**断点续跑用 DB 本身做进度**（已打标的歌跳过）。
设计详见 docs/phase3_workflow.md §2 + §10.1。

用法：
    python scripts/tag_tracks.py                      # 跑全部未打标的曲库歌
    python scripts/tag_tracks.py --limit 12           # 只跑前 12 首（验证质量用）
    python scripts/tag_tracks.py --batch 6 --delay 8  # 自定义批量 / 节流秒数
    python scripts/tag_tracks.py --dry-run            # 只打印 LLM 输出，不写库

断点续跑：每批 commit；启动时只取「曲库内 + 有 embedding + 尚无 tags」的歌。
撞到限流（429/ResourceExhausted）会重试几次，仍失败则干净退出 —— 重跑自动从断点续。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from src.agent.llm import get_llm  # noqa: E402
from src.db.connection import conn_ctx  # noqa: E402


# ---------------------------------------------------------------------------
# 结构化输出 schema
# ---------------------------------------------------------------------------
class SongTags(BaseModel):
    """单首歌的标签。index 对应输入列表里的编号，用于对齐。"""

    index: int = Field(description="歌曲编号，对应输入列表中的序号（从 1 开始）")
    mood: List[str] = Field(
        description="1-3 个情绪标签（中文），如 忧郁/治愈/激昂/平静/慵懒/甜蜜/怀旧/孤独"
    )
    scene: List[str] = Field(
        description="1-3 个场景标签（中文），如 深夜/通勤/咖啡馆/运动/雨天/派对/独处/旅途"
    )
    style: List[str] = Field(
        description="1-3 个曲目级中文风格标签，如 粤语金曲/独立民谣/城市流行/朋克摇滚/电子/华语流行"
    )
    confidence: float = Field(
        description="对这首歌标签整体把握程度 0-1（不熟悉的歌给低分，便于人工抽查）"
    )


class BatchTagResult(BaseModel):
    songs: List[SongTags]


SYSTEM_PROMPT = """你是资深音乐编辑，为一个**个人歌单地图**给每首歌打标签。
对每首歌输出三类标签（全部中文，受控词表风格，简洁名词/形容词）：
- mood  情绪：这首歌让人产生的核心感受（1-3 个）
- scene 场景：最适合在什么情境下听（1-3 个）
- style 风格：曲目级的中文风格描述，比"流行"更具体（1-3 个）

利用提供的「客观音质感」（CLAP 模型分析的 4 个轴，0-1）避免凭歌名臆测：
  温暖高 = 原声/人声厚实；明亮低 = 偏忧郁暗色调；密度低 = 编曲稀疏空旷；紧张高 = 情绪张力大。
若你不熟悉某首歌，就主要依据音质感 + 艺人风格，并把 confidence 调低。
务必为输入的**每一首**歌返回一项，index 与输入编号严格对应。"""


def _fmt_perception(w, d, t, b) -> str:
    if w is None:
        return "（无音质感数据）"
    return f"温暖={w:.2f} 密度={d:.2f} 紧张={t:.2f} 明亮={b:.2f}"


def build_user_prompt(batch: list[dict]) -> str:
    lines = ["请给下面这批歌打标签：\n"]
    for i, row in enumerate(batch, start=1):
        genres = ", ".join(row["genres"][:4]) if row["genres"] else "未知"
        lines.append(
            f"{i}. 歌名：{row['name']}\n"
            f"   艺人：{', '.join(row['artists'][:2])}\n"
            f"   专辑：{row['album'] or '未知'}\n"
            f"   艺人风格(Spotify)：{genres}\n"
            f"   客观音质感：{_fmt_perception(row['w'], row['d'], row['t'], row['b'])}\n"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------
def fetch_untagged(limit: Optional[int]) -> list[dict]:
    """曲库内 + 有 embedding + 尚无 tags 的歌（断点续跑核心）。"""
    sql = """
        SELECT t.track_id, t.name, t.artists, t.album,
               p.warmth, p.density, p.tension, p.brightness,
               (SELECT array_agg(DISTINCT g)
                  FROM unnest(t.artist_ids) aid
                  JOIN artists a ON a.artist_id = aid, unnest(a.genres) g) AS genres
        FROM tracks t
        JOIN track_embeddings e USING (track_id)
        LEFT JOIN track_perception p USING (track_id)
        WHERE t.in_liked_songs = TRUE AND t.excluded = FALSE
          AND t.track_id NOT IN (SELECT DISTINCT track_id FROM track_tags)
        ORDER BY t.track_id
    """
    if limit:
        sql += f" LIMIT {int(limit)}"
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    return [
        {
            "track_id": r[0], "name": r[1], "artists": r[2], "album": r[3],
            "w": r[4], "d": r[5], "t": r[6], "b": r[7], "genres": r[8] or [],
        }
        for r in rows
    ]


def write_batch_tags(batch: list[dict], result: BatchTagResult) -> int:
    """把一批结果写库（整批一个事务）。返回写入的歌曲数。"""
    by_index = {s.index: s for s in result.songs}
    written = 0
    with conn_ctx() as conn, conn.cursor() as cur:
        for i, row in enumerate(batch, start=1):
            tags = by_index.get(i)
            if tags is None:
                print(f"    ⚠ 第 {i} 首（{row['name']}）LLM 未返回，跳过")
                continue
            conf = max(0.0, min(float(tags.confidence), 1.0))
            rows_to_insert = []
            for tag_type, values in (
                ("mood", tags.mood), ("scene", tags.scene), ("style", tags.style)
            ):
                for v in values:
                    v = (v or "").strip()
                    if v:
                        rows_to_insert.append((row["track_id"], tag_type, v, conf))
            if not rows_to_insert:
                continue
            cur.executemany(
                """
                INSERT INTO track_tags (track_id, tag_type, tag_value, confidence)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (track_id, tag_type, tag_value) DO NOTHING
                """,
                rows_to_insert,
            )
            written += 1
    return written


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def tag_one_batch(llm, batch: list[dict], max_retries: int = 3) -> Optional[BatchTagResult]:
    """调 LLM 打一批，带退避重试。返回 None 表示重试耗尽（让上层停止续跑）。"""
    delay = 10.0
    for attempt in range(1, max_retries + 1):
        try:
            return llm.invoke(
                [("system", SYSTEM_PROMPT), ("user", build_user_prompt(batch))]
            )
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            is_rate = any(k in msg.lower() for k in ("429", "resource", "quota", "rate"))
            tag = "限流" if is_rate else "错误"
            print(f"    [{tag}] 第 {attempt}/{max_retries} 次：{type(e).__name__}: {msg[:120]}")
            if attempt < max_retries:
                print(f"    退避 {delay:.0f}s 后重试…")
                time.sleep(delay)
                delay *= 2.5
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=6, help="每批歌数（默认 6，质量优先）")
    parser.add_argument("--delay", type=float, default=8.0, help="每批之间 sleep 秒数（默认 8）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 首（验证质量用）")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--dry-run", action="store_true", help="只打印 LLM 输出，不写库")
    args = parser.parse_args()

    pending = fetch_untagged(args.limit)
    if not pending:
        print("✓ 没有待打标的歌（全部已完成或曲库为空）")
        return

    n_batches = (len(pending) + args.batch - 1) // args.batch
    print(f"待打标 {len(pending)} 首，分 {n_batches} 批（{args.batch} 首/批，{args.delay}s 节流）")
    print(f"模型：{args.provider}/{args.model}  dry_run={args.dry_run}\n")

    llm = get_llm(provider=args.provider, model=args.model, temperature=0).with_structured_output(
        BatchTagResult
    )

    total_written = 0
    for bi in range(n_batches):
        batch = pending[bi * args.batch : (bi + 1) * args.batch]
        names = " / ".join(r["name"] for r in batch)
        print(f"[批 {bi + 1}/{n_batches}] {names}")

        result = tag_one_batch(llm, batch)
        if result is None:
            print("\n✗ 多次失败（疑似日限/限流），干净退出。稍后重跑会从这里续。")
            print(f"  本次已完成 {total_written} 首。")
            return

        if args.dry_run:
            by_index = {s.index: s for s in result.songs}
            for i, row in enumerate(batch, start=1):
                s = by_index.get(i)
                if s:
                    print(f"    {row['name']} → mood{s.mood} scene{s.scene} style{s.style} (c={s.confidence:.2f})")
        else:
            w = write_batch_tags(batch, result)
            total_written += w
            print(f"    ✓ 写入 {w} 首（累计 {total_written}）")

        if bi < n_batches - 1:
            time.sleep(args.delay)

    print(f"\n✓ 完成。本次打标 {total_written} 首。")


if __name__ == "__main__":
    main()
