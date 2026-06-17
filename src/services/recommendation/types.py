"""共享数据类型 — 各模块之间传递的结构。

放在独立文件避免循环依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np


SeedKind = Literal["track", "artist", "free_text", "centroid", "not_found"]


@dataclass
class ResolvedSeed:
    """reference_resolver 输出 — 描述"用户参考"被解析成了什么。

    kind:
        - "track":     找到具体歌，embedding 来自该歌的 audio CLAP embedding
        - "artist":    找到艺术家，embedding 来自该 artist 第 1 首 top track 的 audio embedding
        - "free_text": 没找到，把 reference 当自由描述（Step 1 决策 5: 不走兜底，直接返回失败）
        - "not_found": 完全找不到，调用方应让 DJ 反问用户（Step 1 决策 5）
    """

    kind: SeedKind
    text_hint: str                                  # 给 LLM prompt 用的简短描述
    embedding: Optional[np.ndarray] = None          # (512,) seed embedding，重排用
    representative_tracks: list[dict] = field(default_factory=list)
    # 例: [{"artist": "Bon Iver", "title": "Holocene", "track_id": "..."}]

    # 原始 reference 文本（debug / 反问用）
    raw_reference: str = ""


@dataclass
class LLMCandidate:
    """LLM 生成的单个候选歌（artist + title）。"""

    artist: str
    title: str


@dataclass
class ResolvedCandidate:
    """Spotify Search 解析后的候选 — 已绑定 Spotify track_id。"""

    track_id: str
    artist: str
    title: str
    spotify_uri: str
    album: Optional[str] = None
    duration_ms: Optional[int] = None


@dataclass
class ScoredCandidate:
    """重排后的候选 — 附带与 seed 的相似度。"""

    track_id: str
    artist: str
    title: str
    similarity: float           # [0, 1] 余弦相似度
    is_new: bool = True         # recommend_like 的输出固定 True；search_by_vibe 是 False
