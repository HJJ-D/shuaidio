"""LangGraph 状态 schema。

DJState 是整个图的"共享黑板"。每个节点读 / 写自己关心的字段。
设计原则：
- messages 走 add_messages reducer，自动追加（不覆盖）
- 其他字段是简单覆盖语义（节点 return 的 dict 直接 merge）
- 用 total=False 让节点可以只更新自己关心的子集
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

# reflector 的判定信号（驱动 graph 条件边）
ReflectionAction = Literal["ok", "retry", "cap"]

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# 用户意图分类（intent_router 节点输出）
# play_by_name 与 recommend 的区别是路由核心：前者句中出现了具体的艺人名/歌名
# （走 Spotify 按名检索），后者只描述情绪/场景/曲风（走 CLAP vibe 检索）。
Intent = Literal["chat", "recommend", "play_by_name", "remove", "play", "unknown"]

# 推荐来源模式（前端常驻开关，详见 docs/recommend_source_toggle.md）
# - "discover"：曲库外发现新歌（默认）
# - "library" ：只在用户自己的 Liked Songs 内推荐
# planner 据此决定暴露哪一套推荐类工具（物理隔离，杜绝路由漂移）。
RecommendSource = Literal["discover", "library"]


class PendingRequest(TypedDict, total=False):
    """当前轮要满足的请求 —— 一个「指代指针」，每轮被 intent_router 覆盖。

    职责是回答"当前这句省略句指向谁"，供下一轮的省略句（"随便推荐"/"换一个"）
    继承。要累积的会话画像不放这里，放 session_context（见 docs/conversation_context.md）。

    槽位由 intent_router 一次产出且**已清洗**（去掉"来点/想听/的歌"等中文修饰），
    planner 可直接当工具参数用，不必再从原文猜名字。

    Fields:
        intent: 本请求的意图（与 DJState.intent 同步）
        artist: 已清洗的艺人名，如 "Green Day"；无则 None
        track: 已清洗的歌名（A1 单曲场景）；无则 None
        vibe: 情绪/场景描述（recommend 场景）；无则 None
        fulfilled: 预留字段 —— 本请求是否已被某次工具成功满足。当前指代消解与兜底
            都不依赖它（router 一律按"是否省略句"决定继承），故暂恒为 False；
            留给后续需要"已满足就不再继承"等更细策略时再接 executor 维护。
    """

    intent: Intent
    artist: Optional[str]
    track: Optional[str]
    vibe: Optional[str]
    fulfilled: bool


class DJState(TypedDict, total=False):
    """DJ Agent 的全局状态。

    Fields:
        messages: 对话历史（含 system / human / ai / tool 消息）
        intent: 当前轮用户意图（intent_router 写入）
        enriched_context: 时间、最近播放、用户状态等结构化上下文
        candidates: 当前轮工具产出的候选歌列表（structured，供 reflector / responder 使用）
        reflection_count: reflector 已尝试次数（防无限循环；reflector 写入）
        revised_query: reflector 给 planner 的修正建议（planner 读取后传给 search_by_vibe）
        reflection_note: reflector 最近一次的判定说明（debug / SSE 用）

        session_played_ids: 本 thread 内成功播放过的 track_id（FIFO 上限 50）。
            executor 在 play_song / play_track_by_name 成功后追加。跨轮保留，
            context_enricher **不重置**。
        session_recommended_ids: 本 thread 内 search_by_vibe / recommend_like /
            list_by_artist 展示过的候选 track_id（FIFO 上限 50）。同上规则。

        pending_request: 当前轮的指代指针（PendingRequest）。intent_router 每轮覆盖，
            executor/reflector 更新 fulfilled / 触发兜底重试。跨轮保留（checkpointer），
            供下一轮省略句继承。
        session_context: 本次会话的累积画像（dict）。context_enricher 累积 + 压缩
            （最近提到的 artist / vibe / 轮次），喂给 planner / responder 用来"懂你"。
            **不**喂 intent_router（避免旧话题污染分类）。详见 src/agent/session_context.py。
        recommend_source: 推荐来源模式（"discover" | "library"）。前端开关每轮带入，
            planner 据此选暴露哪套推荐工具。缺省按 "discover"（见 planner）。
    """

    messages: Annotated[list[BaseMessage], add_messages]
    intent: Intent
    enriched_context: dict
    candidates: list[dict]
    reflection_count: int
    revised_query: str
    reflection_note: str
    reflection_action: ReflectionAction
    session_played_ids: list[str]
    session_recommended_ids: list[str]
    pending_request: Optional[PendingRequest]
    session_context: Optional[dict]
    recommend_source: RecommendSource
    # 按键强制调用工具（绕过 planner LLM 选工具）。当前仅用于 deep_discover（"深度推荐"
    # 按钮 / 歌单地图种子篮子）。planner 看到 forced_tool 就直接构造该工具的 tool_call。
    # forced_vibe / seed_track_ids 是它的参数（详见 docs/external_rec_cf.md §A / planner）。
    forced_tool: Optional[str]
    forced_vibe: Optional[str]
    seed_track_ids: Optional[list[str]]
