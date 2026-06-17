"""Phase 3 Step 5：LLM 给每个簇起中文名 + 一句话描述 → 回填 clusters 表。

**跨簇差异化命名（2026-06-06 升级）**：一次把全部簇喂给 LLM，要求它给出
**互相区分、不重复、不近似**的名字。原因：本曲库以"温暖怀旧华语抒情"为主，
逐簇独立命名会撞车（多个簇都叫"深夜情歌/月光私语"），只有让模型同时看到所有簇、
才能抓住每簇**区别于其他簇**的特征（语种/年代/速度/编曲/情绪细微差别/场景）来区分。

每簇输入：离簇心最近的代表歌 + top mood/scene/style 标签 + 平均 perception 4 轴。

用法：
    python scripts/name_clusters.py                  # 给 v1 所有簇跨簇命名
    python scripts/name_clusters.py --version v1
    python scripts/name_clusters.py --dry-run        # 只打印，不回填
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from src.agent.llm import get_llm  # noqa: E402
from src.db.connection import conn_ctx  # noqa: E402


class ClusterNameItem(BaseModel):
    cluster_id: int = Field(description="簇编号，与输入严格对应")
    name: str = Field(description="2-6 个字中文簇名，像歌单名")
    description: str = Field(description="一句话描述这个簇的气质与适听场景")


class ClusterNameSet(BaseModel):
    clusters: List[ClusterNameItem]


SYSTEM_PROMPT = """你在为一个个人音乐地图给**全部**歌曲簇统一命名。每个簇是一组音质感相近的歌。

这个曲库以"温暖 / 怀旧 / 华语抒情"为主，很多簇彼此接近——**你的核心任务是让所有名字
互相区分、绝不重复也不近似**（不要出现一堆"深夜情歌 / 月光私语 / 深夜回忆"这种几乎一样的名字）。

区分的抓手：语种（粤语/华语/日系/欧美）、年代（千禧/经典/新生代）、速度与能量（慢板/律动/躁动）、
编曲（原声民谣/钢琴/电子/摇滚/弦乐）、情绪细微差别（治愈 vs 感伤 vs 孤独 vs 浪漫）、场景。

为**每个**簇输出：name（2-6 字中文、像歌单名、有画面感、避免笼统的"流行歌曲"）+ 一句话 description。
cluster_id 必须与输入严格对应，且每个簇都要返回。"""


def fetch_clusters(version: str) -> list[dict]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT cluster_id, size, centroid_x, centroid_y FROM clusters "
            "WHERE clustering_version = %s ORDER BY cluster_id",
            (version,),
        )
        return [
            {"cluster_id": r[0], "size": r[1], "cx": r[2], "cy": r[3]}
            for r in cur.fetchall()
        ]


def fetch_cluster_context(version: str, cid: int, cx: float, cy: float, n_rep: int = 8) -> dict:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.name, t.artists[1],
                   (SELECT array_agg(DISTINCT g)
                      FROM unnest(t.artist_ids) aid
                      JOIN artists a ON a.artist_id = aid, unnest(a.genres) g) AS genres
            FROM track_clusters tc JOIN tracks t USING (track_id)
            WHERE tc.clustering_version = %s AND tc.cluster_id = %s
            ORDER BY (tc.umap_x - %s)^2 + (tc.umap_y - %s)^2
            LIMIT %s
            """,
            (version, cid, cx, cy, n_rep),
        )
        reps = [
            {"name": r[0], "artist": r[1], "genres": (r[2] or [])[:3]}
            for r in cur.fetchall()
        ]

        cur.execute(
            """
            SELECT AVG(p.warmth), AVG(p.density), AVG(p.tension), AVG(p.brightness)
            FROM track_perception p JOIN track_clusters tc USING (track_id)
            WHERE tc.clustering_version = %s AND tc.cluster_id = %s
            """,
            (version, cid),
        )
        w, d, t, b = cur.fetchone()

        cur.execute(
            """
            SELECT tg.tag_type, tg.tag_value, COUNT(*) c
            FROM track_tags tg JOIN track_clusters tc USING (track_id)
            WHERE tc.clustering_version = %s AND tc.cluster_id = %s
            GROUP BY tg.tag_type, tg.tag_value ORDER BY c DESC LIMIT 40
            """,
            (version, cid),
        )
        tags: dict[str, list[str]] = {"mood": [], "scene": [], "style": []}
        for tt, tv, _ in cur.fetchall():
            if tt in tags and len(tags[tt]) < 6:
                tags[tt].append(tv)

    return {"reps": reps, "perception": (w, d, t, b), "tags": tags}


def build_all_prompt(clusters: list[dict], ctxs: dict[int, dict]) -> str:
    lines = [f"共 {len(clusters)} 个簇，请给每个起一个互相区分的中文名 + 描述：\n"]
    for c in clusters:
        cid = c["cluster_id"]
        ctx = ctxs[cid]
        w, d, t, b = ctx["perception"]
        tg = ctx["tags"]
        reps = "、".join(f"{r['artist']}—{r['name']}" for r in ctx["reps"])
        lines.append(f"## 簇 {cid}（{c['size']} 首）")
        if any(tg.values()):
            lines.append(
                f"  情绪[{', '.join(tg['mood'])}] 场景[{', '.join(tg['scene'])}] 风格[{', '.join(tg['style'])}]"
            )
        if w is not None:
            lines.append(f"  音质感：温暖{w:.2f} 密度{d:.2f} 紧张{t:.2f} 明亮{b:.2f}")
        lines.append(f"  代表：{reps}")
        lines.append("")
    return "\n".join(lines)


def update_cluster(version: str, cid: int, name: str, description: str) -> None:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE clusters SET name = %s, description = %s "
            "WHERE clustering_version = %s AND cluster_id = %s",
            (name, description, version, cid),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    clusters = fetch_clusters(args.version)
    if not clusters:
        print(f"✗ 没有 version={args.version} 的簇，先跑 cluster_tracks.py")
        return

    print(f"跨簇差异化命名 {len(clusters)} 个簇（{args.provider}/{args.model}）…\n")
    ctxs = {
        c["cluster_id"]: fetch_cluster_context(args.version, c["cluster_id"], c["cx"], c["cy"])
        for c in clusters
    }

    llm = get_llm(provider=args.provider, model=args.model, temperature=0.5).with_structured_output(
        ClusterNameSet
    )
    result: ClusterNameSet = llm.invoke(
        [("system", SYSTEM_PROMPT), ("user", build_all_prompt(clusters, ctxs))]
    )

    by_id = {item.cluster_id: item for item in result.clusters}
    missing = [c["cluster_id"] for c in clusters if c["cluster_id"] not in by_id]
    if missing:
        print(f"⚠ LLM 漏了簇 {missing}，这些保持原名")

    # 重名检查（提示用，不阻断）
    seen: dict[str, int] = {}
    for c in clusters:
        item = by_id.get(c["cluster_id"])
        if not item:
            continue
        dup = "  ⚠重名" if item.name in seen else ""
        seen[item.name] = c["cluster_id"]
        size = c["size"]
        reps = "、".join(r["name"] for r in ctxs[c["cluster_id"]]["reps"][:3])
        print(f"[簇 {c['cluster_id']} · {size}首] 「{item.name}」{dup} — {item.description}")
        print(f"           代表: {reps}…")
        if not args.dry_run:
            update_cluster(args.version, c["cluster_id"], item.name, item.description)

    print("\n[done]")


if __name__ == "__main__":
    main()
