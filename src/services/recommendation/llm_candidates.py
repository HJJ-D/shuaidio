"""用 LLM 生成 20 个 (artist, title) 候选歌。

Step 1 决策 4：Zero-shot + with_structured_output 强约束 JSON 结构。
Step 8 升级（2026-06-04）：消费真正的 UserProfile，注入画像段到 prompt。

输入：
    - seed: ResolvedSeed（已解析的参考歌/艺术家）
    - vibe: 可选的风格修饰文本（"warmer" / "but more upbeat"）
    - user_profile: 可选的 UserProfile（None 时降级为不注入画像段）
    - n: 要生成多少个候选（默认 20）

输出：list[LLMCandidate]
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm import Provider, get_llm, get_structured_llm, invoke_llm
from src.services.recommendation.types import LLMCandidate, ResolvedSeed

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 结构化输出 schema
# ---------------------------------------------------------------------------
class _CandidateItem(BaseModel):
    artist: str = Field(description="艺术家名（按 Spotify 上的官方拼写，能英文就英文）")
    title: str = Field(description="歌曲名（按 Spotify 上的官方拼写）")


class _CandidateList(BaseModel):
    candidates: list[_CandidateItem] = Field(
        description="20 个候选歌曲，按推荐质量降序"
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """你是一个音乐推荐生成器。基于给定的"参考"和可选的"风格修饰"，
列出 20 首具体的歌曲（artist + title），让另一个系统去做后续解析与重排。

# 重要规则
1. 输出的歌**必须真实存在**于 Spotify 上 — 不要编造艺术家或歌名。
2. 推荐**与参考类似但不同的歌** — 不要把参考歌/参考艺术家自己的歌大量放进去。
3. 风格要扣紧参考；如果给了"风格修饰"，按修饰方向调整。
4. 名字按 Spotify 上的官方拼写（中文歌就中文，英文就英文）。
5. 同一艺术家不要超过 2 首。
6. 输出 20 首，按你认为的"贴近度 × 推荐价值"降序。

# 用户画像（如果有）

下面的"当前任务"块可能附带一段「# 用户画像」描述，列出用户常听的艺人、风格、
质感偏好、近期不喜欢的歌。如果有：
- **让推荐贴近用户画像，但不要全部局限于此**——既要顺着口味，也要带一点新鲜感
- 用户"近期不喜欢"列出的歌不要再推，也不要推太相似的
- 用户画像和参考的优先级：参考 > 画像。参考说"像 Bon Iver"时不要因为用户常听
  K-pop 就推 K-pop——参考是当下意图，画像是底色

# 曲库锚定（如果有）

下面的"当前任务"块可能附带一段「# 用户曲库中与本次请求方向最接近的歌」，
列出用户收藏里与本次推荐方向最接近的歌（附带它们的 mood/style/scene 标签）。
如果有，这些是非常重要的参考信号：
- **它们体现了"对这个用户来说，这个方向意味着什么"** ——仔细看这些歌共有的
  风格/情绪特征，你推荐的歌应该贴合这种特征，而不是泛泛地推同类大众热门
- 不要直接推荐这些歌（它们已经在用户库里了），但要推荐**与它们风格一致的新歌**
- 标签中的 mood、style、scene 维度帮助你理解用户在这个区域的偏好细节

# 当前任务

{context_block}

# 输出
按 JSON schema 输出 20 个候选。"""


def _format_context(
    seed: ResolvedSeed,
    vibe: Optional[str],
    user_profile,  # type: Optional[UserProfile] — 避免顶层 import 形成循环
    library_anchors=None,  # type: Optional[list] — LibraryAnchor 列表
) -> str:
    """把 seed / vibe / user_profile / library_anchors 渲染成 prompt 的上下文段落。"""
    lines: list[str] = []

    # seed
    lines.append(f"- {seed.text_hint}")
    if seed.representative_tracks:
        rep = seed.representative_tracks[0]
        lines.append(
            f"- 参考曲示例: {rep.get('artist', '?')} — {rep.get('title', '?')}"
        )

    # vibe
    if vibe:
        lines.append(f"- 风格修饰: {vibe}")

    # user_profile — None 时降级为不注入
    if user_profile is not None:
        from src.services.recommendation.user_profile import format_for_prompt

        block = format_for_prompt(user_profile)
        if block:
            lines.append("")  # 空行分隔
            lines.append(block)

    # library_anchors — 曲库锚定上下文
    if library_anchors:
        from src.services.recommendation.library_anchor import (
            format_anchors_for_prompt,
        )

        block = format_anchors_for_prompt(library_anchors)
        if block:
            lines.append("")  # 空行分隔
            lines.append(block)

    return "\n".join(lines) if lines else "(无额外上下文)"


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------
def generate_candidates(
    seed: ResolvedSeed,
    vibe: Optional[str] = None,
    n: int = 20,
    user_profile=None,  # noqa: ANN001
    library_anchors=None,  # noqa: ANN001 — list[LibraryAnchor] | None
    provider: Provider | None = None,
    model: str | None = None,
) -> list[LLMCandidate]:
    """调 LLM 生成候选歌列表。

    失败（LLM 异常 / 结构化解析失败）时返回 []，由上层决定怎么兜底。
    """
    if seed.kind == "not_found":
        # reference 没解析出来时这个函数不该被调用（pipeline 提前 return）
        # 防御性地返回空
        log.warning("generate_candidates 收到 kind=not_found 的 seed，跳过")
        return []

    llm = get_llm(provider=provider, model=model, temperature=0.7, managed_retries=True)
    structured = get_structured_llm(llm, _CandidateList, provider)

    context = _format_context(seed, vibe, user_profile, library_anchors)
    system = SystemMessage(content=_SYSTEM_PROMPT.format(context_block=context))
    user = HumanMessage(content=f"请输出 {n} 首候选。")

    try:
        result = invoke_llm(structured, [system, user], operation="llm_candidates")
    except Exception as e:  # noqa: BLE001
        log.exception("LLM 候选生成失败: %s", e)
        return []

    items = (result.candidates or [])[:n]
    return [LLMCandidate(artist=it.artist.strip(), title=it.title.strip()) for it in items]
