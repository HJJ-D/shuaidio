"""用 LLM 召回"某艺人**本人**的歌"，并按用户画像排序。

与 llm_candidates.py 的区别（两者都"LLM 生成 → Spotify 验证"，但意图相反）：
    - llm_candidates：生成**类似参考但不是该艺人本人**的歌（曲库外发现，recommend_*）
    - 本模块：生成**确实由该艺人演唱**的歌（list_by_artist 想听某艺人）

为什么不直接用 Spotify get_artist_tracks：Spotify 2026.2 删了 artist_top_tracks 端点，
只能靠 Search（limit≤10）+ Albums 兜底凑，实测对陈奕迅这种大牌也常只召回 5 首，
画像重排几乎触发不了。改让 LLM 当召回源——它知道艺人的完整曲目，不受 Search limit 限制，
生成时就按画像排好序（推荐+重排一步到位），再用 Spotify 验证存在性、剔除查无此歌的。

防幻觉：LLM 只输出**歌名**，艺人名由调用方用 Spotify 规范名填充，避免 LLM 写成变体
（"Eason Chan" vs "陈奕迅"）导致 artist:"X" track:"Y" 验证查不到。
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm import Provider, get_llm, get_structured_llm, invoke_llm
from src.services.recommendation.types import LLMCandidate

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 结构化输出 schema —— 只要歌名，艺人名由调用方填规范名
# ---------------------------------------------------------------------------
class _SongTitles(BaseModel):
    titles: list[str] = Field(
        description="该艺人本人的真实歌曲名（按 Spotify 官方拼写），按最贴合用户当下口味降序"
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """用户想听「{artist}」的歌（不指定哪一首）。请列出 {n} 首**确实由
{artist} 本人演唱/演奏**的真实歌曲，让另一个系统去 Spotify 上验证并播放。

# 重要规则
1. 必须是 **{artist} 本人**的歌——不要列翻唱、合作方的歌、或别人的歌。
2. 必须**真实存在**于 Spotify 上——不要编造歌名。宁可少列也不要瞎编。
3. 歌名按 Spotify 上的官方拼写（中文歌就中文，英文就英文）。
4. **只输出歌名**，不要输出艺人名。
5. 按"最贴合用户当下口味"降序排列（见下方用户画像）；没有画像信息时，
   按这位艺人最具代表性 / 传唱度高的歌降序。

# 如何"贴合用户口味"
下方可能附一段「# 用户画像」，列出用户常听风格、CLAP 质感偏好（温暖/密度/张力/明亮）、
近期完整播完的类型、近期不喜欢的歌。如果有：
- 优先挑这位艺人作品里**符合用户质感偏好**的（如用户偏温暖放松 → 多挑抒情慢歌而非快歌）
- 用户"近期不喜欢"的歌不要列
- 画像只是底色——仍要保证列出的都是这位艺人的代表作，别为贴口味挑太冷门的

# 用户画像
{profile_block}

# 输出
按 JSON schema 输出 {n} 首歌名。"""


def generate_artist_candidates(
    artist: str,
    profile=None,  # type: Optional[UserProfile] —— 避免顶层 import 形成循环
    n: int = 20,
    provider: Provider | None = None,
    model: str | None = None,
    *,
    vibe: str | None = None,
) -> list[LLMCandidate]:
    """LLM 召回某艺人本人的歌（按画像排序）。返回 LLMCandidate（artist 已填规范名）。

    Args:
        artist: Spotify 规范艺人名（调用方先 search artist 拿到，保证验证查询一致）。
        profile: UserProfile 或 None（None 时降级为按代表性排序，不注入画像段）。
        n: 生成数量。

    Returns:
        list[LLMCandidate]。LLM 异常 / 解析失败时返回 []，由调用方兜底。
    """
    name = (artist or "").strip()
    if not name:
        return []

    profile_block = "（暂无画像数据，按代表性排序）"
    if profile is not None:
        from src.services.recommendation.user_profile import format_for_prompt

        rendered = format_for_prompt(profile)
        if rendered:
            profile_block = rendered

    llm = get_llm(provider=provider, model=model, temperature=0.7, managed_retries=True)
    structured = get_structured_llm(llm, _SongTitles, provider)

    system = SystemMessage(
        content=_SYSTEM_PROMPT.format(artist=name, n=n, profile_block=profile_block)
    )
    request = f"请列出 {n} 首「{name}」的歌。"
    if vibe:
        request += f"这次要听「{vibe}」。先满足这个听感，再参考画像来排序。"
    user = HumanMessage(content=request)

    try:
        result = invoke_llm(structured, [system, user], operation="artist_candidates")
    except Exception as e:  # noqa: BLE001
        log.exception("LLM 召回艺人歌曲失败 artist=%r: %s", name, e)
        return []

    titles = result.titles or []
    out: list[LLMCandidate] = []
    seen: set[str] = set()
    for t in titles[:n]:
        title = (t or "").strip()
        key = title.lower()
        if title and key not in seen:
            seen.add(key)
            out.append(LLMCandidate(artist=name, title=title))
    return out
