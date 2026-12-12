"""记忆系统服务 — 中期 / 长期画像的聚合视图层。

设计原则（详见 docs/memory_system.md）：
- 全部 view-based，不引入新的存储表
- 进程内 LRU 缓存，事件落地 = 自动失效（TTL 内允许 staleness）
- 短期记忆已由 LangGraph PostgresSaver checkpointer 覆盖，不在本模块
"""

from src.services.memory.cooldown import get_recent_skipped_ids
from src.services.memory.exclusion import build_exclusion_set
from src.services.memory.long_term import (
    LongTermMemory,
    format_long_term_for_prompt,
    get_long_term_memories,
    record_explicit_preferences,
)
from src.services.memory.recent_summary import (
    RecentSummary,
    format_for_prompt,
    get_recent_summary,
)
from src.services.memory.taste_vector import (
    TasteVectorMeta,
    compute_user_taste_vector,
)
from src.services.memory.vibe_label import derive_vibe_label

__all__ = [
    "RecentSummary",
    "LongTermMemory",
    "TasteVectorMeta",
    "build_exclusion_set",
    "compute_user_taste_vector",
    "derive_vibe_label",
    "format_for_prompt",
    "format_long_term_for_prompt",
    "get_long_term_memories",
    "get_recent_skipped_ids",
    "get_recent_summary",
    "record_explicit_preferences",
]
