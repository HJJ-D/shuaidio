"""Phase 4.2c Step 1 端到端烟雾测试。

直接调 recommend_like tool，验证：
    1. reference 能解析（Bon Iver）
    2. LLM 生成 20 候选
    3. Spotify Search 命中 → 候选数 > 0
    4. iTunes + CLAP 跑通 → 大多数候选有 embedding
    5. 重排后输出符合 search_by_vibe 文本格式

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_recommend_like.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Win UTF-8 兜底
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

from src.agent.tools import recommend_like


async def run(reference: str, vibe: str | None = None, top_k: int = 5):
    print(f"\n{'=' * 60}")
    print(f"reference = {reference!r}, vibe = {vibe!r}, top_k = {top_k}")
    print(f"{'=' * 60}")

    t0 = time.time()
    result = await recommend_like.ainvoke(
        {"reference": reference, "vibe": vibe, "top_k": top_k}
    )
    elapsed = time.time() - t0

    print(f"\n--- 结果 (用时 {elapsed:.1f}s) ---")
    print(result)


async def main():
    # 用例 1: 英文知名 artist，应解析成 artist seed
    await run("Bon Iver", vibe="warmer", top_k=5)

    # 用例 2: 中文歌手（测中文 → Spotify Search 兜底）
    # 注释掉以节省 CLAP encode 时间；想跑可解除
    # await run("周杰伦", top_k=3)

    # 用例 3: 编造的 reference，应触发 REFERENCE_NOT_FOUND
    await run("林老板瞎编名字测试xyz123abc", top_k=3)


if __name__ == "__main__":
    asyncio.run(main())
