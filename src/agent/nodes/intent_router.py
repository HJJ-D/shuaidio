"""意图识别节点 — 把用户最新一句话分类成 chat / recommend / remove / play，
并**一次产出**已清洗的结构化槽位（artist / track / vibe）。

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

from typing import Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm import Provider, get_llm
from src.agent.state import DJState, Intent, PendingRequest

# intent_router 看几轮对话（一轮 = 一条用户 + 一条 DJ 回复）。故意短。
RECENT_TURNS = 3

INTENT_ROUTER_PROMPT = """你是一个意图分类器 + 槽位抽取器。读「当前这句」，结合最近对话
和上一轮未满足的请求，判断用户意图并抽出结构化槽位。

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

# 关键区分（最容易错的地方）
play_by_name vs recommend 的**唯一判据是：句子里有没有出现一个能去音乐库搜的
具体名字（艺人 / 歌曲 / 乐队）**。
- 有名字 → play_by_name（哪怕用了"想听点…的歌"这种口语句式）
- 只有形容词 / 情绪 / 场景，没名字 → recommend
绝不要因为句子里有"想听""推荐""来点"这些词就一律判 recommend —— 先看有没有名字。

# 指代消解（很重要）
「当前这句」如果是**省略句 / 追问**（没有自己的名字也没有自己的情绪描述，例如
"随便推荐下吧"、"换一个"、"那首呢"、"再来点"、"还有吗"、"行"），就**继承上一轮
请求**的 intent 和 artist/track/vibe（不管它满没满足）。
  例：上一轮 artist="Green Day" 未满足，当前句"随便推荐下吧"
      → intent=play_by_name, artist="Green Day"（继承）, inherited_from_prev=true
反之，「当前这句」一旦给出了**新的名字或新的情绪**，就以它为准，不要继承旧的。
最近对话只用于补全指代，**以「当前这句」为准**。

# 槽位抽取与清洗（很重要）
抽 artist / track / vibe 时**必须去掉中文口语修饰**，只留干净的可检索内容：
- "来点 Green Day 的歌曲" → artist="Green Day"（不是 "Green Day的歌曲"）
- "放周杰伦的晴天" → artist="周杰伦", track="晴天"
- "想听点放松的雨天音乐" → vibe="放松的雨天音乐"
没有对应槽位就填 null。play_by_name 至少应抽出 artist 或 track 之一。

只输出分类结果、槽位、是否继承、一句话理由，不要回复用户。"""


class IntentDecision(BaseModel):
    intent: Intent = Field(description="用户意图，必须是预定义枚举之一")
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
    rationale: str = Field(description="一句话说明你为什么这么判断，10-30 字")


def _recent_dialogue(state: DJState, max_turns: int = RECENT_TURNS) -> str:
    """把最近若干轮对话渲染成 '用户: … / DJ: …' 文本（只取面向用户的消息）。

    跳过 planner 的中间 AIMessage（带 tool_calls）和 ToolMessage —— 那些是内部
    执行细节，对指代消解没用。末尾那条用户消息（= 当前这句）会被剔除，避免和
    单独展示的「当前这句」重复。
    """
    lines: list[tuple[str, str]] = []
    for m in state.get("messages", []):
        if isinstance(m, HumanMessage):
            lines.append(("用户", str(m.content)))
        elif (
            isinstance(m, AIMessage)
            and not getattr(m, "tool_calls", None)
            and str(m.content).strip()
        ):
            lines.append(("DJ", str(m.content)))
    # 剔除当前这句（最后一条用户消息）
    if lines and lines[-1][0] == "用户":
        lines = lines[:-1]
    lines = lines[-(max_turns * 2):]
    return "\n".join(f"{role}: {text}" for role, text in lines) or "(无)"


def _format_prev_pending(prev: Optional[dict]) -> str:
    """把上一轮 pending_request 压成一行，供指代消解参考。已满足的标出来。"""
    if not prev:
        return "(无)"
    parts: list[str] = []
    for key in ("intent", "artist", "track", "vibe"):
        val = prev.get(key)
        if val:
            parts.append(f"{key}={val}")
    parts.append(f"fulfilled={bool(prev.get('fulfilled'))}")
    return ", ".join(parts)


def make_intent_router(provider: Provider | None = None) -> Callable[[DJState], dict]:
    """构造 intent_router 节点（柯里化 — 用闭包绑住 LLM 实例避免每次调用重建）。"""
    llm = get_llm(provider=provider, temperature=0.0)
    classifier = llm.with_structured_output(IntentDecision)

    def intent_router(state: DJState) -> dict:
        last_user_msg = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None,
        )
        if last_user_msg is None:
            return {"intent": "unknown"}

        dialogue = _recent_dialogue(state)
        prev_block = _format_prev_pending(state.get("pending_request"))

        decision = classifier.invoke([
            SystemMessage(content=INTENT_ROUTER_PROMPT),
            HumanMessage(
                content=(
                    f"# 最近对话\n{dialogue}\n\n"
                    f"# 上一轮未满足的请求\n{prev_block}\n\n"
                    f"# 当前这句（以此为准）\n{last_user_msg.content}"
                )
            ),
        ])

        pending: PendingRequest = {
            "intent": decision.intent,
            "artist": decision.artist,
            "track": decision.track,
            "vibe": decision.vibe,
            "fulfilled": False,
        }
        return {"intent": decision.intent, "pending_request": pending}

    return intent_router
