"""离线验证：CLAP「库内最近邻相似度」能否当推荐准入闸门（gate）。

背景见 docs 讨论 / 与 itunes_enrich.ensure_embeddings 同源的外部推荐升级方案。
核心假设：一首歌对用户曲库的「最大余弦相似度」(NN-sim) 越高，越合用户口味。
本脚本用留一法（leave-one-out）检验这个假设到底成不成立，成立才值得建闭环。

实验设计
--------
正样本 = 库内歌 (in_liked_songs=TRUE, excluded=FALSE)：
    逐首「藏起来」，算它对【其余库歌】的最大余弦 → 模拟「一首真属于口味的歌
    能拿到多高的 NN 分」。
负样本（两组，分开报告）：
    A. excluded=TRUE        —— 用户拉黑的，真负样本
    B. in_liked_songs=FALSE —— 外部推荐过但没收藏的，弱负样本
    各自算对【整库】的最大余弦。

诚实性控制
----------
同艺人泄漏：留一的歌容易撞到库里【同一艺人】的另一首，把 NN 分虚高；但真正的
曲库外新歌通常没有这种「同艺人孪生」。所以同时报「含同艺人 / 剔同艺人」两套数。
剔同艺人那套，才更接近这个 gate 用在【陌生外部歌】上的真实表现。

指标
----
- ROC AUC：正样本 NN 分是否系统性高于负样本（0.5=瞎猜，>0.7 才算有用）。
- 各组分位数。
- 阈值扫描：在库内 NN 的 p10/p25/p50 处设闸，看正样本召回 vs 各负样本组的误放率。

运行
----
    D:/Anaconda3/envs/llm/python.exe scripts/validate_clap_gate.py
可选：--min-artist-gap 让正样本剔同艺人时也顺带看分布；--png 存直方图。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db.connection import conn_ctx  # noqa: E402


# ---------------------------------------------------------------------------
# 取数
# ---------------------------------------------------------------------------
def _fetch(where: str) -> tuple[np.ndarray, list[frozenset[str]], list[str]]:
    """拉一组 (embedding, 艺人集合, "artist — title") 。

    embedding 经 register_vector 直接是 numpy；这里堆成 (N, 512) float32。
    艺人集合用于同艺人剔除（tracks.artists 是 TEXT[]）。
    """
    sql = f"""
        SELECT t.track_id, t.name, t.artists, e.embedding
        FROM track_embeddings e
        JOIN tracks t USING (track_id)
        WHERE {where}
          AND e.embedding IS NOT NULL;
    """  # noqa: S608 — where 由本文件内部常量拼接，无外部输入
    embs: list[np.ndarray] = []
    artists: list[frozenset[str]] = []
    labels: list[str] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql)
        for _tid, name, arts, emb in cur.fetchall():
            arts = arts or []
            embs.append(np.asarray(emb, dtype=np.float32))
            artists.append(frozenset(a.lower().strip() for a in arts if a))
            labels.append(f"{(arts[0] if arts else '?')} — {name}")
    if not embs:
        return np.empty((0, 512), dtype=np.float32), [], []
    return np.vstack(embs), artists, labels


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
def _loo_positive_scores(
    lib: np.ndarray,
    lib_artists: list[frozenset[str]],
    drop_same_artist: bool,
) -> np.ndarray:
    """正样本留一：每首库歌对【其余库歌】的最大余弦。

    drop_same_artist=True 时，与该歌共享任意艺人的邻居一并排除。
    """
    sims = lib @ lib.T  # (N, N) 余弦（已归一）
    np.fill_diagonal(sims, -np.inf)  # 排除自身
    if drop_same_artist:
        n = len(lib_artists)
        for i in range(n):
            ai = lib_artists[i]
            if not ai:
                continue
            for j in range(n):
                if i != j and ai & lib_artists[j]:
                    sims[i, j] = -np.inf
    best = sims.max(axis=1)
    return best[np.isfinite(best)]


def _negative_scores(
    neg: np.ndarray,
    neg_artists: list[frozenset[str]],
    lib: np.ndarray,
    lib_artists: list[frozenset[str]],
    drop_same_artist: bool,
) -> np.ndarray:
    """负样本：每首对【整库】的最大余弦。drop_same_artist 时剔同艺人库邻居。"""
    if len(neg) == 0:
        return np.empty(0, dtype=np.float32)
    sims = neg @ lib.T  # (M, N)
    if drop_same_artist:
        for i in range(len(neg_artists)):
            ai = neg_artists[i]
            if not ai:
                continue
            for j in range(len(lib_artists)):
                if ai & lib_artists[j]:
                    sims[i, j] = -np.inf
    best = sims.max(axis=1)
    return best[np.isfinite(best)]


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """ROC AUC = P(随机正样本分 > 随机负样本分)，秩和法（含并列 0.5）。"""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # 处理并列：同值取平均秩
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    avg = sums / cnt
    ranks = avg[inv]
    r_pos = ranks[: len(pos)].sum()
    n_p, n_n = len(pos), len(neg)
    return (r_pos - n_p * (n_p + 1) / 2) / (n_p * n_n)


def _pcts(x: np.ndarray) -> str:
    if len(x) == 0:
        return "（空）"
    q = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
    return (
        f"n={len(x):>4d}  "
        f"p5={q[0]:.3f} p10={q[1]:.3f} p25={q[2]:.3f} "
        f"p50={q[3]:.3f} p75={q[4]:.3f} p90={q[5]:.3f} p95={q[6]:.3f}  "
        f"mean={x.mean():.3f}"
    )


def _threshold_sweep(
    pos: np.ndarray,
    negs: dict[str, np.ndarray],
) -> None:
    """在正样本（库内 NN）p10/p25/p50 处设闸，看召回 vs 各负样本组误放。"""
    print("\n  阈值扫描（阈值取自正样本 NN 分位）:")
    for p in (10, 25, 50):
        t = float(np.percentile(pos, p))
        recall = float((pos >= t).mean())  # 正样本通过率（≈ 1 - p/100）
        parts = [f"  阈值=p{p}({t:.3f})  正样本召回={recall:5.1%}"]
        for name, neg in negs.items():
            if len(neg):
                fa = float((neg >= t).mean())
                parts.append(f"{name}误放={fa:5.1%}")
        print("   " + "  ".join(parts))


# ---------------------------------------------------------------------------
def _maybe_png(pos, neg_a, neg_b, tag: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  （未装 matplotlib，跳过直方图）")
        return
    plt.figure(figsize=(8, 4))
    bins = np.linspace(0, 1, 60)
    plt.hist(pos, bins=bins, alpha=0.6, density=True, label=f"正样本/库内LOO (n={len(pos)})")
    if len(neg_a):
        plt.hist(neg_a, bins=bins, alpha=0.6, density=True, label=f"负A/excluded (n={len(neg_a)})")
    if len(neg_b):
        plt.hist(neg_b, bins=bins, alpha=0.5, density=True, label=f"负B/未收藏外部 (n={len(neg_b)})")
    plt.xlabel("对库最大余弦 (NN-sim)")
    plt.ylabel("密度")
    plt.title(f"CLAP gate 留一验证 — {tag}")
    plt.legend()
    out = ROOT / "data" / f"clap_gate_loo_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"  直方图已存: {out}")


def _run_config(
    lib, lib_art, neg_a, neg_a_art, neg_b, neg_b_art, drop_same_artist: bool, png: bool
) -> None:
    tag = "剔同艺人" if drop_same_artist else "含同艺人"
    print("\n" + "=" * 78)
    print(f"配置：{tag}")
    print("=" * 78)

    pos = _loo_positive_scores(lib, lib_art, drop_same_artist)
    na = _negative_scores(neg_a, neg_a_art, lib, lib_art, drop_same_artist)
    nb = _negative_scores(neg_b, neg_b_art, lib, lib_art, drop_same_artist)

    print(f"  正样本(库内LOO)   : {_pcts(pos)}")
    print(f"  负A (excluded)    : {_pcts(na)}")
    print(f"  负B (未收藏外部)  : {_pcts(nb)}")

    print("\n  ROC AUC（>0.7 才算这个 gate 有用）:")
    print(f"    正 vs 负A(excluded)   : {_auc(pos, na):.3f}")
    print(f"    正 vs 负B(未收藏外部) : {_auc(pos, nb):.3f}")

    _threshold_sweep(pos, {"负A": na, "负B": nb})
    if png:
        _maybe_png(pos, na, nb, tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true", help="存直方图到 data/")
    args = ap.parse_args()

    print("拉取 embedding ...")
    lib, lib_art, _ = _fetch("t.in_liked_songs = TRUE AND t.excluded = FALSE")
    neg_a, neg_a_art, _ = _fetch("t.excluded = TRUE")
    neg_b, neg_b_art, _ = _fetch(
        "t.in_liked_songs = FALSE AND t.excluded = FALSE"
    )

    print(
        f"  库(正样本)={len(lib)}  excluded(负A)={len(neg_a)}  "
        f"未收藏外部(负B)={len(neg_b)}"
    )
    if len(lib) < 50:
        print("⚠ 库内带 embedding 的歌太少，结果不可信。先把曲库 embedding 补全。")
        return
    if len(neg_a) == 0 and len(neg_b) == 0:
        print("⚠ 没有任何负样本（既无 excluded 也无未收藏外部歌）。")
        print("  → 至少需要负B：跑几次外部推荐攒一批未收藏的候选，或手动拉黑几首。")
        return

    # 归一化（CLAP 输出通常已近似单位向量，这里再保险一次）
    lib = _l2norm(lib)
    neg_a = _l2norm(neg_a) if len(neg_a) else neg_a
    neg_b = _l2norm(neg_b) if len(neg_b) else neg_b

    for drop in (False, True):
        _run_config(lib, lib_art, neg_a, neg_a_art, neg_b, neg_b_art, drop, args.png)

    print("\n" + "-" * 78)
    print("读法：")
    print("  · 看「剔同艺人」那组的 AUC —— 它更接近 gate 用在陌生外部歌上的真实表现。")
    print("  · AUC<0.6：信号太弱，别建闭环，改用文本侧度量（标签/CLAP text）。")
    print("  · AUC>0.7 且阈值扫描里能找到「召回高、负样本误放低」的点：信号成立，可建闭环，")
    print("    该阈值就是准入闸门的初值。")


if __name__ == "__main__":
    main()
