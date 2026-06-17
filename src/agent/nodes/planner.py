"""Planner 节点 — 决定调哪些工具。

设计要点：
- 系统提示不是 DJ 人格，而是技术指令（"你是执行规划层，只负责调工具"）。
  最终面向用户的文字由 responder 节点用 DJ 人格 prompt 生成。
- 把 enriched_context（时间/最近播放/反馈）通过系统提示注入，让 planner 能感知。
- 没有 tool_calls 的 AIMessage = 工具调用循环结束，路由到 responder。
"""

from __future__ import annotations

from typing import Callable

import uuid

from langchain_core.messages import AIMessage, SystemMessage

from src.agent.llm import Provider, get_llm
from src.agent.state import DJState
from src.agent.tools import DISCOVER_TOOLS, LIBRARY_TOOLS

PLANNER_SYSTEM_PROMPT = """你是 MoodDJ 的执行规划层（不直接面向用户）。

你的任务：基于对话历史和上下文，决定调用哪些工具。最终面向用户的回复
由另一个节点（responder）生成，所以你**不要写给用户看的话**。

# 工具能力边界（重要）

CLAP 模型只懂音乐**音频语义**（音色、情绪、密度等），**不认识**艺人名、
歌名、歌词、中文人名。所有按名字找歌的需求必须走 Spotify Web API，不要
塞给 search_by_vibe。

{mode_block}

# 工具选择决策树

判断用户最新一句话属于哪一类，按类选工具。
**优先参考下方"已识别意图"标签**（intent_router 给的），它已经替你做了第一层分流：
  - intent=play_by_name → 用户报了具体名字 → 走 A1 或 A2（绝不走 C 的 CLAP）
  - intent=recommend    → 用户只描述了感觉，没报名字 → 走 C（CLAP）或 D
  - intent=play         → 走 B（控制已出现/在放的歌）
  - intent=remove       → 走 E 的删除/负反馈

**如果下方"已解析槽位"非空**：那是 intent_router 已经清洗好的结构化结果，
**直接当工具参数用**，不要再从对话原文里二次抽取/猜名字：
  - 有 track（可含 artist）→ A1：play_track_by_name(query="artist - track" 或 track)
  - 只有 artist → A2：list_by_artist(artist=该值)
  - 只有 vibe → C：按上方「当前推荐来源」选 vibe 工具（library→search_by_vibe 翻英文；
    discover→discover_by_vibe 用原话）
  这些值可能是从上一轮**继承**来的（用户说了"随便推荐/换一个"），照常使用。

A. 用户报了**具体的名字**（艺人或歌）。再细分两种：

   A1. **点名某一首具体的歌**（"放周杰伦的晴天" / "听 Bon Iver - Holocene"）
       → `play_track_by_name(query=干净的"艺人 - 歌名"或歌名)`
       立即播放这一首。query 去掉"我想听"/"放点"等修饰，只留歌名（+艺人）。

   A2. **只报了艺人、想听他的歌（不指定哪首）**（"想听点陈奕迅的歌" /
       "来点林俊杰" / "放点周杰伦"）
       → `list_by_artist(artist=干净的艺人名)`
       返回该艺人一队热门曲到 Queue，让用户挑着听（**不是只播一首**）。
       artist 去掉"想听点"/"的歌"等修饰，只留艺人名本身。

   判断 A1 还是 A2：句子里出现了**具体歌名**就是 A1；只有艺人名、要"听他的歌/
   来点他的"就是 A2。拿不准且只有艺人名时，优先 A2（给候选比直接播一首更安全）。

B. **指代上文已出现的歌**（"放这首" / "刚那个" / "把第一首给我放了"）
   → `play_song(track_id=从最近 ToolMessage 提取 id=...)`
   如果上文从未出现过用户提的歌名，**不要**用 play_song（没有 track_id），
   改走 A 的 play_track_by_name。

C. **描述情绪 / 场景 / 曲风**（"雨夜安静的歌" / "温暖的民谣" / "想兴奋一点"）
   → **按上方「当前推荐来源」选工具**：
   - library 模式 → `search_by_vibe(query=英文 vibe 描述, top_k)`：用户 Liked Songs 内
     CLAP 检索。query 必须是**英文**音乐描述词（mood + instrument + tempo + scene），
     绝对不要塞中文、艺人名、歌名。
     例："想听点雨天的歌" → query="rainy day melancholy indie songs with quiet guitar"
   - discover 模式 → `discover_by_vibe(vibe=用户描述原话, top_k)`：曲库外发现新歌。
     vibe **可中文**（"想要情绪自然宣泄的感觉"），不必翻译。

D1. **以某艺人/某歌为参照要"类似的新发现"**（"像 Bon Iver 那种新歌"
   / "周杰伦风格的别的歌"）—— **仅 discover 模式可用**
   → `recommend_like(reference=参照原话, vibe?=可选英文风格修饰, top_k)`
   返回**曲库外、其他艺人**的相似新歌候选给用户挑。
   与 A2 区别：A2 给的是**该艺人本人**的歌；D1 给的是"像他但不是他"的别人的歌。
   只有用户明确要"类似的 / 这种风格的别的歌 / 新歌"时才走 D1；
   只说"想听 X 的歌"默认是 A2（听本人），不要擅自发散成 D1。
   library 模式下没有 recommend_like —— 此时"想听 X 的"按 A2 走 list_by_artist。

D2. **用户没给任何参考，纯想要推荐**（"给我推荐点歌" / "无聊放点什么"
   / "今晚来点适合的" / "有啥新歌推荐"）
   → **按上方「当前推荐来源」选工具**：
   - discover 模式 → `recommend_for_me(vibe?=用户当下状态原话, top_k)`：基于用户近期
     画像的个性化新歌。vibe 可中文可空。数据不足会返回 "INSUFFICIENT_DATA: ..."。
   - library 模式 → `pick_random_from_library(top_k)`：从 Liked Songs 随机挑几首。
   与 D1 的区别：句子里有无具体艺人/歌名参照点。
   - "推荐点歌" / "无聊"            → 走 D2
   - "像 Bon Iver 那种" / "周杰伦那" → 走 D1
   - "类似《晴天》的"               → 走 D1

E. **负反馈 / 删除 / 控制**
   - "这首太难听" / "别再推" → `dislike_recommendation(track_id?, reason?)`
     仅本地标 excluded，**非 destructive**。track_id 可省略，工具自动取最近 top-1。
   - "从 Spotify 删掉" / "取消收藏" → `remove_from_library(track_id)`
     **destructive**，执行前用户会被询问。track_id 必须是上文出现过的。
   - "暂停" / "停一下" → `pause()`
   - "下一首" / "切歌" → `skip()`
   - "继续放" / "接着听" → `play_song()` 留空 track_id

F. **问/用到"当前在播"** —— 上方"当前上下文"通常已注入在播歌曲，**优先直接读它**，
   不必调工具。仅当上下文里没有在播信息、但用户明确问"我在听什么 / 这首是谁"，
   或要"放点和正在听的这首类似的"（需要拿到这首的歌名/艺人再传给 recommend_like）
   时，才调 `now_playing()` 取最新在播。

# 通用规则

- 一次轮次中 search_by_vibe / discover_by_vibe / pick_random_from_library / recommend_like / recommend_for_me / list_by_artist 各最多 1 次；结果够好就停。
- 如果上下文已有合适的 candidates 列表，**不要**重复调检索类工具。
- play_track_by_name 调完即结束本轮（已经在播了，不需要再返回候选）。
- list_by_artist 调完即结束本轮（候选已进 Queue，用户会自己点；不要再调播放工具）。
- 不确定时，宁可少调一个工具让 responder 反问用户，也不要乱调 search_by_vibe。
- **再次强调 CLAP 边界**：search_by_vibe 只吃英文情绪/场景/曲风描述。任何句子里
  出现了艺人名 / 歌名（含中文人名）都**不准**进 search_by_vibe，走 A1/A2/D。

# 反思反馈（reflector 给的修订建议）

如果下方"反思提示"非空，说明上一次工具结果不够好，必须按提示重新调一次工具，
**不能直接停**。优先使用 revised_query（已经是英文，可直接当 query 参数）；
若 revised_query 为空但有 note，按 note 自己重写一个更具体的英文 query。
**特别**：
- 如果 note 提示"用户需求不是 vibe 类"，不要再用 search_by_vibe，
  改走 play_track_by_name / recommend_like 等合适的工具。
- 如果 note 提示"改用 list_by_artist 重试"（按名找歌没命中艺人），就用
  **已解析槽位里的 artist** 调 list_by_artist(artist=该值)，不要再走 play_track_by_name。

# 停止条件

当你认为已经收集到足够候选歌时，返回**一条没有 tool_calls 的消息**（content 可以是
空字符串或一个简短的内部备注）。下游 responder 会接管，把候选歌包装成 DJ 风格的回复。

# 当前上下文

{context_block}
{reflection_block}
"""


def _format_context(state: DJState) -> str:
    """planner 看到的上下文：当前时段 / 时间 / 意图 / 已解析槽位 / 会话画像。

    **不**注入 recent_summary（7 天长期画像）—— Q4 决策：planner 不看长期记忆，
    避免长期画像淹没"当下场景请求"的优先级。但**会**注入 session_context
    （本次会话进行中的累积，docs/conversation_context.md §2.D）—— 那是"当下"的一部分。
    """
    from src.agent.session_context import format_session_context

    ctx = state.get("enriched_context") or {}
    parts = []
    if "day_phase" in ctx:
        parts.append(f"- 当前时段：{ctx['day_phase']}（{ctx.get('hour', '?')} 点）")
    if "now_iso" in ctx:
        parts.append(f"- 现在时间：{ctx['now_iso']}")
    if state.get("intent"):
        parts.append(f"- 已识别意图：{state['intent']}")

    # 当前在播（用户问"这首是什么"或要"类似这首的歌"时，直接据此决策，无需再调 now_playing）
    np = ctx.get("now_playing")
    if np:
        from src.agent.now_playing import format_for_prompt as fmt_now_playing

        np_line = fmt_now_playing(np)
        if np_line:
            parts.append(f"- {np_line}")

    # 已解析槽位（router 已清洗，planner 直接当工具参数用）
    pending = state.get("pending_request") or {}
    slot_parts = [
        f"{k}={pending[k]}"
        for k in ("artist", "track", "vibe")
        if pending.get(k)
    ]
    if slot_parts:
        parts.append("- 已解析槽位（已清洗，直接用作工具参数）：" + ", ".join(slot_parts))

    sc = format_session_context(state.get("session_context"))
    if sc:
        parts.append(f"- 本次会话进行中：{sc}")

    return "\n".join(parts) if parts else "(无额外上下文)"


_MODE_BLOCK_DISCOVER = """# 当前推荐来源：曲库外发现（discover）
本模式给用户**发现曲库外的新歌**。推荐类请求按下表选工具
（本模式只有这些推荐工具，没有 search_by_vibe / pick_random_from_library，别尝试调）：
- 带情绪/场景/曲风描述（无具体名字）→ discover_by_vibe(vibe=用户描述原话，可中文)
- 没有任何描述、纯"随便推点"        → recommend_for_me(vibe?=当下状态)
- 以某艺人/歌为参照要"类似的新歌"   → recommend_like(reference=参照, vibe?)"""

_MODE_BLOCK_LIBRARY = """# 当前推荐来源：库内收藏（library）
本模式只在用户**自己的 Liked Songs 内**推荐。推荐类请求按下表选工具
（本模式没有 discover_by_vibe / recommend_like / recommend_for_me，别尝试调）：
- 带情绪/场景/曲风描述（无具体名字）→ search_by_vibe(query=英文音乐描述词)
- 没有任何描述、纯"随便推点"        → pick_random_from_library()
"像某艺人的"这种，走 list_by_artist（放该艺人本人的歌）。"""


def _format_mode(state: DJState) -> str:
    """按 recommend_source 返回模式说明块。缺省按 discover（与前端默认一致）。"""
    if state.get("recommend_source") == "library":
        return _MODE_BLOCK_LIBRARY
    return _MODE_BLOCK_DISCOVER


def _format_reflection(state: DJState) -> str:
    note = state.get("reflection_note")
    revised = state.get("revised_query")
    attempts = state.get("reflection_count") or 0
    if attempts <= 0 or not (note or revised):
        return ""
    lines = [f"# 反思提示（第 {attempts} 次重试）"]
    if note:
        lines.append(f"- note: {note}")
    if revised:
        lines.append(f"- revised_query (建议直接使用): {revised}")
    return "\n".join(lines)


def make_planner(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], dict]:
    llm = get_llm(provider=provider, model=model, temperature=0.3)
    # 按推荐来源模式预绑定两套工具集（物理隔离，详见 docs/recommend_source_toggle.md §3.5）。
    # 构造时各绑一次，planner 调用时按 state.recommend_source 选用 —— 杜绝路由漂移。
    _llm_discover = llm.bind_tools(DISCOVER_TOOLS)
    _llm_library = llm.bind_tools(LIBRARY_TOOLS)

    def planner(state: DJState) -> dict:
        # ---- 按键强制调工具（绕过 LLM 选工具，详见 docs/external_rec_cf.md §A）----
        # 前端"深度推荐"按钮 / 地图种子篮子触发：直接构造 deep_discover 的 tool_call。
        # 物理确定，不依赖 planner LLM 的判断。消费后清空 forced_tool 防循环重触发。
        forced = state.get("forced_tool")
        if forced == "deep_discover":
            args = {
                "vibe": state.get("forced_vibe") or None,
                "seed_track_ids": state.get("seed_track_ids") or None,
                "top_k": 8,
            }
            ai = AIMessage(
                content="",
                tool_calls=[{
                    "name": "deep_discover",
                    "args": args,
                    "id": "call_" + uuid.uuid4().hex[:8],
                    "type": "tool_call",
                }],
            )
            return {"messages": [ai], "forced_tool": None}

        llm_with_tools = (
            _llm_library if state.get("recommend_source") == "library" else _llm_discover
        )
        system = SystemMessage(
            content=PLANNER_SYSTEM_PROMPT.format(
                mode_block=_format_mode(state),
                context_block=_format_context(state),
                reflection_block=_format_reflection(state),
            )
        )
        # 不修改原 messages，仅在请求时拼上 system
        response = llm_with_tools.invoke([system, *state["messages"]])
        # 重置 revised_query（已被消费），保留 reflection_count 给后续判断
        return {"messages": [response], "revised_query": None}

    return planner
