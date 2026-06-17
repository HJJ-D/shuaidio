"""后端启动器（Windows 友好）。

直接 `uvicorn src.api.main:app` 在 Windows 上会崩溃：uvicorn 先用默认的
ProactorEventLoop 建好事件循环，之后才 import app，等 main.py 里设置
WindowsSelectorEventLoopPolicy 已经晚了，psycopg async 无法运行。

这里在 *import uvicorn 之前、模块顶层* 就把事件循环政策切到 Selector。
reload 模式下 uvicorn 用 spawn 重新 import 本模块（__main__），顶层这段会
再次执行，因此 worker 子进程也拿到正确的政策。

用法:
    python run.py            # 默认 :8000 + reload
"""

from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["src"],
    )
