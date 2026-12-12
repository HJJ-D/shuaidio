"""意图识别节点 — 一次产出一级 intent、细粒度 request_kind 和已清洗槽位。

设计选择：
- 单独一次轻量 LLM 调用 + 结构化输出，而不是塞进 planner 的系统提示
  理由：(1) 路由决策可独立测试 / 调参 (2) 后续可换便宜模型 (3) 显式条件边能在
  LangGraph studio / smith 里直接看到分支，演示效果好
- temperature=0 ，分类任务不需要随机性
- **短窗口 + 指代消解**（docs/conversation_context.md §2.A）：喂最近 N 轮对话 +
  上一轮未满足的 pending_request，让"随便推荐 / 换一个 / 那首呢"这类省略句能继承
  上一轮的 artist/track/vibe。窗口故意短（默认 3 轮）——分类器吃长历史会被旧话题
  带偏；"长期了解用户状态"由 session_context 承担，不在这里。
- **一次产出 intent + 清洗后的槽位**：planner 直接用结构化槽位选工具，不再从原文
  二次猜名字（这是之前"随便推荐丢上下文 / 知名艺人没找到"两个 bug 的根子）。
"""

from __future__ import annotations

from typing import Callable, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm import Provider, get_llm, get_structured_llm, invoke_llm
from src.agent.message_context import recent_dialogue
from src.agent.session_context import update_session_context
from src.agent.state import (
    DJState,
    Intent,
    PendingRequest,
    RecommendationGoal,
    RequestKind,
    ResponseTemplate,
)

# intent_router 看几轮对话（一轮 = 一条用户 + 一条 DJ 回复）。故意短。
RECENT_TURNS = 3

INTENT_ROUTER_PROMPT = """你是一个音乐请求分类器 + 槽位抽取器。读「当前这句」，结合最近
对话和上一轮请求，输出一级 intent、细粒度 request_kind 和清洗后的槽位。

可选意图：
- play_by_name: 句子里**出现了一个具体的艺人名或歌名**，用户想听它 / 想听类似它的。
                （"想听点陈奕迅的歌"、"放周杰伦的晴天"、"来点林俊杰"、
                 "像 Bon Iver 那种的"、"周杰伦风格的歌"）
- recommend:    用户**只描述了情绪 / 场景 / 曲风 / 感觉**，没有报任何具体的名字。
                （"想听点放松的"、"雨夜安静的歌"、"来点燃的"、"适合写代码的音乐"）
- play:         对**已经在放或上文已出现**的歌做控制，不含新名字。
                （"下一首"、"暂停"、"继续放"、"放这首"、"把第一首放了"）
- remove:       用户说不想要某首歌、想从收藏里删掉、"别再推 XXX"。
- chat:         纯闲聊、问候、问 DJ 的看法，但不要求放歌。
- unknown:      都不像，需要反问。

# 细粒度请求类型 request_kind
- exact_track:          点名播放一首具体歌曲，如“放周杰伦的晴天”
- artist_catalog:       想听某艺人本人的歌，但没指定歌曲，如“来点陈奕迅”
- similar_to_reference: 以艺人/歌曲为参照，要相似的、别人的或新歌，如“像 Bon Iver 的新歌”
- vibe:                 给出了情绪、场景或曲风，如“雨夜安静的歌”
- open_recommendation:  没有参考和 vibe，泛泛要求推荐，如“随便推荐点”
- playback_control:     暂停、继续、下一首等播放控制
- candidate_playback:   播放上文出现的候选，如“放这首”“播放第一首”
- negative_feedback:    不喜欢、别再推荐，但没有明确要求从 Spotify 删除
- library_remove:       明确要求取消收藏或从 Spotify 删除
- now_playing_query:    询问当前播放的歌曲/艺人，或要基于当前歌曲继续推荐
- chat / unknown:       分别对应纯闲聊 / 无法判断

intent 与 request_kind 必须一致：
- exact_track / artist_catalog / similar_to_reference → play_by_name
- vibe / open_recommendation → recommend
- playback_control / candidate_playback / now_playing_query → play
- negative_feedback / library_remove → remove
- chat → chat；unknown → unknown

# 关键区分（最容易错的地方）
对于用户发起的**新音乐搜索**，play_by_name vs recommend 的判据是：句子里有没有出现
一个能去音乐库搜的具体名字（艺人 / 歌曲 / 乐队）。播放控制、上文候选指代和当前在播
查询不适用这条判据，应分别使用 play 对应的 request_kind。
- 有名字 → play_by_name（哪怕用了"想听点…的歌"这种口语句式）
- 只有形容词 / 情绪 / 场景，没名字 → recommend
绝不要因为句子里有"想听""推荐""来点"这些词就一律判 recommend —— 先看有没有名字。

# 延续推荐目标
- 「下一首」「换一首」「暂停」「继续放」是播放控制，保持 playback_control。
- 「再推荐一批」「再来点」「还有吗」在有当前推荐目标时，沿用其 request_kind，
  recommendation_update=continue，inherited_from_prev=true。
- 「更轻一点」「再慢一点」延续已有场景，recommendation_update=refine，
  vibe 填写调整后的听感，例如「更轻一点」。保留此前调整里本次未改变的部分，原场景由程序合并。
- 「换成跑步听的」「来点陈奕迅」开启新目标，填写新的槽位，recommendation_update 填 null。
- 若只是延续上一轮尚未解决的点歌，例如点了 Green Day 后说「随便推荐下吧」，可以继承其参照。
  优先根据当前这句区分播放、延续推荐和切换目标。

# 槽位抽取与清洗（很重要）
抽 artist / track / vibe 时**必须去掉中文口语修饰**，只留干净的可检索内容：
- "来点 Green Day 的歌曲" → artist="Green Day"（不是 "Green Day的歌曲"）
- "放周杰伦的晴天" → artist="周杰伦", track="晴天"
- "想听点放松的雨天音乐" → vibe="放松的雨天音乐"
没有对应槽位就填 null。play_by_name 至少应抽出 artist 或 track 之一。
播放候选、负反馈或删除时，仅把用户明确说出的曲名填入 track。「这首」「第二首」不算曲名。

# 预选回复模板 response_template
当用户只想拿到一组歌时，可选择与 request_kind 同名的模板：vibe、artist_catalog、
similar_to_reference。模板会在检索通过质量检查后填入真实候选。用户还要求推荐理由、
逐首介绍、额外条件或其他动作时，填 null，交给 DJ 根据结果回答。其他请求也填 null。

只输出结构化字段，不要回复用户。"""


class IntentDecision(BaseModel):
    intent: Intent = Field(description="用户意图，必须是预定义枚举之一")
    request_kind: RequestKind = Field(description="更细的请求类型，必须与 intent 一致")
    artist: Optional[str] = Field(
        default=None, description="已清洗的艺人名，无则 null（去掉'来点/的歌'等修饰）"
    )
    track: Optional[str] = Field(
        default=None, description="已清洗的歌名，无则 null"
    )
    vibe: Optional[str] = Field(
        default=None, description="情绪/场景/曲风描述（recommend 场景），无则 null"
    )
    inherited_from_prev: bool = Field(
        default=False, description="本次 intent/槽位是否继承自上一轮未满足请求"
    )
    recommendation_update: Literal["continue", "refine"] | None = Field(
        default=None, description="续推一批或调整原有推荐目标。新场景和播放控制填 null"
    )
    rationale: str = Field(description="一句话说明你为什么这么判断，10-30 字")
    response_template: ResponseTemplate | None = Field(
        default=None, description="简单候选推荐的模板 ID，需与 request_kind 一致，其他请求填 null"
    )


_INTENT_BY_REQUEST_KIND: dict[RequestKind, Intent] = {
    "exact_track": "play_by_name",
    "artist_catalog": "play_by_name",
    "similar_to_reference": "play_by_name",
    "vibe": "recommend",
    "open_recommendation": "recommend",
    "playback_control": "play",
    "candidate_playback": "play",
    "negative_feedback": "remove",
    "library_remove": "remove",
    "now_playing_query": "play",
    "chat": "chat",
    "unknown": "unknown",
}


_RECOMMENDATION_KINDS = {"vibe", "artist_catalog", "similar_to_reference", "open_recommendation"}


def _recent_dialogue(state: DJState, max_turns: int = RECENT_TURNS) -> str:
    messages = recent_dialogue(state.get("messages") or [], limit=max_turns)
    return "\n".join(
        f"{'用户' if isinstance(msg, HumanMessage) else 'DJ'}: {msg.text}" for msg in messages
    ) or "(无)"


def _format_prev_pending(prev: Optional[dict]) -> str:
    """把上一轮 pending_request 压成一行，供指代消解参考。已满足的标出来。"""
    if not prev:
        return "(无)"
    parts: list[str] = []
    for key in ("intent", "request_kind", "artist", "track", "vibe"):
        val = prev.get(key)
        if val:
            parts.append(f"{key}={val}")
    parts.append(f"fulfilled={bool(prev.get('fulfilled'))}")
    return ", ".join(parts)


def _recommendation_request(
    state: DJState, decision: IntentDecision, pending: PendingRequest,
) -> tuple[PendingRequest, RecommendationGoal | None]:
    previous = state.get("recommendation_goal")
    if previous is None:
        # 升级前的 checkpoint 可能只有上一轮请求。
        old = state.get("pending_request") or {}
        if old.get("request_kind") in _RECOMMENDATION_KINDS:
            previous = {"request": old, "refinement": None}
    if pending["request_kind"] not in _RECOMMENDATION_KINDS:
        return pending, previous
    action = decision.recommendation_update
    if previous and (action or decision.inherited_from_prev):
        base = previous["request"]
        refinement = previous["refinement"]
        if action == "refine" and decision.vibe:
            refinement = decision.vibe
        effective: PendingRequest = {**base}
        if refinement:
            effective["vibe"] = "，".join(
                value for value in (base.get("vibe"), refinement) if value
            )
            if base.get("request_kind") == "open_recommendation":
                effective["request_kind"] = "vibe"
        return effective, {"request": base, "refinement": refinement}
    return pending, {"request": pending, "refinement": None}


def make_intent_router(provider: Provider | None = None) -> Callable[[DJState], dict]:
    """构造 intent_router 节点（柯里化 — 用闭包绑住 LLM 实例避免每次调用重建）。"""
    llm = get_llm(provider=provider, temperature=0.0, managed_retries=True)
    classifier = get_structured_llm(llm, IntentDecision, provider)

    def intent_router(state: DJState) -> dict:
        last_user_msg = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None,
        )
        if last_user_msg is None:
            return {
                "intent": "unknown",
                "request_kind": "unknown",
                "pending_request": None,
                "response_template": None,
            }

        dialogue = _recent_dialogue(state)
        prev_block = _format_prev_pending(state.get("pending_request"))
        goal = state.get("recommendation_goal")
        goal_block = _format_prev_pending(goal["request"] if goal else None)
        if goal and goal["refinement"]:
            goal_block += f"，听感调整：{goal['refinement']}"

        decision = invoke_llm(classifier, [
            SystemMessage(content=INTENT_ROUTER_PROMPT),
            HumanMessage(
                content=(
                    f"# 最近对话\n{dialogue}\n\n"
                    f"# 上一轮请求\n{prev_block}\n\n"
                    f"# 当前推荐目标\n{goal_block}\n\n"
                    f"# 当前这句（以此为准）\n{last_user_msg.content}"
                )
            ),
        ], operation="intent_router")

        # request_kind 比 intent 更具体，以它为单一事实来源，避免模型给出互相矛盾的
        # 两个枚举后 Router 与 Planner 分流不一致。
        intent = _INTENT_BY_REQUEST_KIND[decision.request_kind]
        pending: PendingRequest = {
            "intent": intent,
            "request_kind": decision.request_kind,
            "artist": decision.artist,
            "track": decision.track,
            "vibe": decision.vibe,
            "fulfilled": False,
        }
        pending, goal = _recommendation_request(state, decision, pending)
        intent = pending["intent"]
        kind = pending["request_kind"]
        template = decision.response_template
        if template != kind or state.get("forced_tool"):
            template = None
        update = {
            "intent": intent,
            "request_kind": kind,
            "pending_request": pending,
            "response_template": template,
        }
        if goal is not None:
            update["recommendation_goal"] = goal
        if intent != "chat":
            update["session_context"] = update_session_context(
                state.get("session_context"), pending
            )
        return update

    return intent_router
