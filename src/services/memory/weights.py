"""信号 → raw_weight 的纯函数（无 IO，方便单元测试）。

与 docs/memory_system.md §6.1 权重表一一对应。所有阈值/权重作为模块常量
暴露，外部可 import 用于断言或调参。

权重表概览：
    play_history.completion_ratio
        >= 0.9                       → +1.0
        0.4 - 0.9                    → +0.3
        0.25 - 0.4                   → 0 （中性）
        < 0.25 (早跳) 动态：
            历史均值 >= 0.7 (熟)     → 0  （fatigue 不污染长期）
            0.5 - 0.7                → -0.2
            < 0.5 / 无历史           → -0.5

    user_events.action
        like                         → +1.5
        unlike                       → -1.5
        dislike                      → -2.0
        其它（exclude/remove/...）   → 0  （不计入画像）

    recency_decay(age_days) = exp(-age_days / tau_days)
"""

from __future__ import annotations

import math
from typing import Optional

# ---------------------------------------------------------------------------
# 阈值常量（暴露给测试 / 调参；改这里 = 改权重表语义，docs §6.1 要同步更新）
# ---------------------------------------------------------------------------
HIGH_COMPLETION = 0.9
MID_COMPLETION = 0.4
NEUTRAL_LOW = 0.25         # < 这里就算早跳，进入动态权重分支
EARLY_SKIP_FAMILIAR = 0.7  # 历史均值 >= 这里 → fatigue 不计
EARLY_SKIP_LUKEWARM = 0.5  # 0.5 - 0.7 → 弱负

WEIGHT_HIGH = 1.0
WEIGHT_MID = 0.3
WEIGHT_FATIGUE = 0.0       # 动态早跳：fatigue
WEIGHT_LUKEWARM_SKIP = -0.2
WEIGHT_UNKNOWN_SKIP = -0.5

WEIGHT_LIKE = 1.5
WEIGHT_UNLIKE = -1.5
WEIGHT_DISLIKE = -2.0


def play_event_weight(
    completion_ratio: float,
    historical_mean: Optional[float],
) -> float:
    """一条 play_history 行的 raw weight。

    Args:
        completion_ratio: 该播放的完成率（0.0 - 1.0）
        historical_mean: 该 track **全部历史**的 AVG(completion_ratio)。
            包含当前这条记录（简化处理；详见 docs/memory_system.md §6.1 trade-off）。
            None 表示无历史可查（recommend_like 引入的新歌从未播过等）。
    """
    if completion_ratio >= HIGH_COMPLETION:
        return WEIGHT_HIGH
    if completion_ratio >= MID_COMPLETION:
        return WEIGHT_MID
    if completion_ratio >= NEUTRAL_LOW:
        return 0.0
    # 早跳 — 动态分支
    if historical_mean is None or historical_mean < EARLY_SKIP_LUKEWARM:
        return WEIGHT_UNKNOWN_SKIP
    if historical_mean < EARLY_SKIP_FAMILIAR:
        return WEIGHT_LUKEWARM_SKIP
    return WEIGHT_FATIGUE


def user_event_weight(action: str) -> float:
    """一条 user_events 行的 raw weight。

    未识别 action 返回 0（不抛错 — 未来新增 action 类型时 forward-compatible）。
    """
    if action == "like":
        return WEIGHT_LIKE
    if action == "unlike":
        return WEIGHT_UNLIKE
    if action == "dislike":
        return WEIGHT_DISLIKE
    return 0.0


def recency_decay(age_days: float, tau_days: float) -> float:
    """exp(-age_days / tau_days)，时钟漂移防御 age<0 → 1.0。"""
    if age_days < 0:
        return 1.0
    if tau_days <= 0:
        return 1.0  # 退化保护，理论不该发生
    return math.exp(-age_days / tau_days)
