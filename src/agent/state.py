"""LangGraph 状态 schema。

DJState 是整个图的"共享黑板"。每个节点读 / 写自己关心的字段。
设计原则：
- messages 走 add_messages reducer，自动追加（不覆盖）
- 其他字段是简单覆盖语义（节点 return 的 dict 直接 merge）
- 用 total=False 让节点可以只更新自己关心的子集
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.agent.quality import QualityReport

# reflector 的判定信号（驱动 graph 条件边）
ReflectionAction = Literal["ok", "retry", "cap"]

# 用户意图分类（intent_router 节点输出）
# play_by_name 与 recommend 的区别是路由核心：前者句中出现了具体的艺人名/歌名
# （走 Spotify 按名检索），后者只描述情绪/场景/曲风（走 CLAP vibe 检索）。
Intent = Literal["chat", "recommend", "play_by_name", "remove", "play", "unknown"]

# intent 的细粒度语义分类。intent 负责图的一级分流；request_kind 负责让 planner
# 只加载当前请求所需的规则片段，避免每轮重复阅读完整工具决策树。
RequestKind = Literal[
    "exact_track",
    "artist_catalog",
    "similar_to_reference",
    "vibe",
    "open_recommendation",
    "playback_control",
    "candidate_playback",
    "negative_feedback",
    "library_remove",
    "now_playing_query",
    "chat",
    "unknown",
]

ResponseTemplate = Literal["vibe", "artist_catalog", "similar_to_reference"]

# 推荐来源模式（前端常驻开关，详见 docs/recommend_source_toggle.md）
# - "discover"：曲库外发现新歌（默认）
# - "library" ：只在用户自己的 Liked Songs 内推荐
# planner 据此决定暴露哪一套推荐类工具（物理隔离，杜绝路由漂移）。
RecommendSource = Literal["discover", "library"]


class RetryDirective(TypedDict):
    """Reflector 给 Planner 的确定性重试动作，避免靠自然语言 note 猜工具。"""

    tool: str
    args: dict[str, object]
    reason: str


class PendingRequest(TypedDict, total=False):
    """当前轮要满足的请求，每轮被 intent_router 覆盖。

    持续的听歌目标保存在 recommendation_goal，曲目指代以队列和在播状态为准。

    request_kind 和槽位由 intent_router 一次产出；槽位已清洗（去掉"来点/想听/的歌"
    等中文修饰），planner 据 request_kind 只加载对应规则，并直接使用槽位参数。

    Fields:
        intent: 本请求的意图（与 DJState.intent 同步）
        request_kind: 比 intent 更细的请求语义类型，用于 Planner 渐进式加载规则
        artist: 已清洗的艺人名，如 "Green Day"；无则 None
        track: 已清洗的歌名（A1 单曲场景）；无则 None
        vibe: 情绪/场景描述（recommend 场景）；无则 None
        fulfilled: 预留字段 —— 本请求是否已被某次工具成功满足。当前指代消解与兜底
            都不依赖它（router 一律按"是否省略句"决定继承），故暂恒为 False；
            留给后续需要"已满足就不再继承"等更细策略时再接 executor 维护。
    """

    intent: Intent
    request_kind: RequestKind
    artist: Optional[str]
    track: Optional[str]
    vibe: Optional[str]
    fulfilled: bool


class RecommendationGoal(TypedDict):
    request: PendingRequest
    refinement: str | None


class VisibleTrack(TypedDict):
    track_id: str
    name: str
    artist: str


class CandidateQueue(TypedDict):
    tool: str
    args: dict
    candidates: list[dict]


class DJState(TypedDict, total=False):
    """DJ Agent 的全局状态。

    Fields:
        messages: 对话历史（含 system / human / ai / tool 消息）
        intent: 当前轮用户意图（intent_router 写入）
        request_kind: 当前轮的细粒度请求类型（intent_router 写入）
        response_template: Router 为本轮预选的候选回复模板，None 走 LLM
        enriched_context: 时间、最近播放、用户状态等结构化上下文
        long_term_memories: 每轮读取的稳定偏好结论；由 long_term_memory_capture 写入，
            responder / planner 可按当前请求相关性自然使用。
        candidates: 当前轮工具产出的候选歌列表（structured，供 reflector / responder 使用）
        reflection_count: reflector 已尝试次数（防无限循环；reflector 写入）
        revised_query: reflector 的修订查询（主要用于 SSE/debug；旧 checkpoint 仍可供
            planner 兼容消费）
        reflection_note: reflector 最近一次的判定说明（debug / SSE 用）
        reflection_retry: reflector 生成的结构化重试动作；Planner 消费后清空
        quality_reports: 本轮推荐工具产生的统一质量报告（Executor 追加）

        session_played_ids: 本 thread 内成功播放过的 track_id（FIFO 上限 50）。
            executor 在 play_song / play_track_by_name 成功后追加。跨轮保留，
            context_enricher **不重置**。
        session_recommended_ids: 本 thread 内 search_by_vibe / recommend_like /
            list_by_artist 展示过的候选 track_id（FIFO 上限 50）。同上规则。

        pending_request: Router 为本轮解析的意图与槽位。
        recommendation_goal: 跨轮保存的推荐目标与当前听感调整。
        published_queue: Reflector 通过后发布的候选队列，供对话和播放归因使用。
        visible_queue: 客户端随本轮请求带来的队列快照，含自动续播结果。
        session_context: 本次会话的累积画像（dict）。intent_router 累积 + 压缩
            （最近提到的 artist / vibe / 轮次），喂给 planner / responder 用来"懂你"。
            **不**喂 intent_router（避免旧话题污染分类）。详见 src/agent/session_context.py。
        recommend_source: 推荐来源模式（"discover" | "library"）。前端开关每轮带入，
            planner 据此选暴露哪套推荐工具。缺省按 "discover"（见 planner）。
    """

    messages: Annotated[list[BaseMessage], add_messages]
    intent: Intent
    request_kind: RequestKind
    response_template: ResponseTemplate | None
    enriched_context: dict
    long_term_memories: list
    archive_context_id: str
    published_queue_context_id: str | None
    memory_profile: str
    memory_reply: str | None
    scene_memory: str
    scene_seed_ids: list[str]
    candidates: list[dict]
    published_queue: CandidateQueue
    visible_queue: list[VisibleTrack] | None
    reflection_count: int
    revised_query: str
    reflection_note: str
    reflection_action: ReflectionAction
    reflection_retry: Optional[RetryDirective]
    quality_reports: list[QualityReport]
    session_played_ids: list[str]
    session_recommended_ids: list[str]
    pending_request: Optional[PendingRequest]
    recommendation_goal: RecommendationGoal
    track_clarification: str | None
    session_context: Optional[dict]
    recommend_source: RecommendSource
    # 按键强制调用工具（绕过 planner LLM 选工具）。当前仅用于 deep_discover（"深度推荐"
    # 按钮 / 歌单地图种子篮子）。planner 看到 forced_tool 就直接构造该工具的 tool_call。
    # forced_vibe / seed_track_ids 是它的参数（详见 docs/external_rec_cf.md §A / planner）。
    forced_tool: Optional[str]
    forced_vibe: Optional[str]
    seed_track_ids: Optional[list[str]]
