"""4 轴感知值 → "WARM · SPARSE · CALM" 风格 mood label。

与前端 src/frontend/src/app/page.tsx:deriveVibeLabel 完全一致的算法，便于
后端注入 planner prompt 和前端 PerceptionGauges 显示的标签风格统一。

算法（前端逻辑直接 port）：
    1. 4 个轴 + 各自正负词配对
    2. 按 abs(value - 0.5) 降序排序（离中性最远的最显著）
    3. 取前 3 个，>= 0.5 用正向词，< 0.5 用负向词，用 " · " 拼起来
"""

from __future__ import annotations

_AXES: list[tuple[str, str]] = [
    ("WARM", "COOL"),
    ("DENSE", "SPARSE"),
    ("TENSE", "CALM"),
    ("BRIGHT", "DARK"),
]


def derive_vibe_label(
    warmth: float,
    density: float,
    tension: float,
    brightness: float,
) -> str:
    """4 个轴取前 3 个最显著的，拼成形如 'WARM · SPARSE · CALM' 的 mood 标签。"""
    values = [warmth, density, tension, brightness]
    triples = [
        (pos, neg, v) for (pos, neg), v in zip(_AXES, values)
    ]
    triples.sort(key=lambda t: abs(t[2] - 0.5), reverse=True)
    return " · ".join(
        pos if v >= 0.5 else neg for pos, neg, v in triples[:3]
    )
