"""FastAPI app 入口。

启动：
    uvicorn src.api.main:app --reload --port 8000

lifespan 钩子负责：
- 加载 .env
- 预热 CLAP 权重（避免首个请求 5s 卡顿）
- 进入 AsyncPostgresSaver 上下文（HITL interrupt 必须依赖 checkpointer）
- 构造 LangGraph agent 单例（挂上 checkpointer）
- 加载感知轴
"""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Windows: psycopg async 不兼容 ProactorEventLoop（uvicorn 默认），必须切回 Selector。
# 必须在 import psycopg / AsyncPostgresSaver 之前设置。
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# 性能埋点 logger（chat.py 逐节点耗时）——独立 handler 直写 stdout，
# 不受 uvicorn root logging 配置影响，保证 backend 窗口能看到。
import logging  # noqa: E402

_perf = logging.getLogger("mooddj.perf")
if not _perf.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("[perf] %(message)s"))
    _perf.addHandler(_h)
    _perf.setLevel(logging.INFO)
    _perf.propagate = False

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # noqa: E402

from src.agent.graph import build_agent  # noqa: E402
from src.agent.tools import warmup_encoder  # noqa: E402
from src.api.perception import load_axes, load_norm_stats  # noqa: E402
from src.api.routes.auth import router as auth_router  # noqa: E402
from src.api.routes.chat import router as chat_router  # noqa: E402
from src.api.routes.clusters import router as clusters_router  # noqa: E402
from src.api.routes.events import router as events_router  # noqa: E402
from src.api.routes.library import router as library_router  # noqa: E402
from src.api.routes.perception import router as perception_router  # noqa: E402
from src.api.routes.playback import router as playback_router  # noqa: E402
from src.db.connection import get_dsn_url  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[lifespan] 打开 PostgresSaver ...")
    dsn = get_dsn_url()
    saver_cm = AsyncPostgresSaver.from_conn_string(dsn)
    saver = await saver_cm.__aenter__()
    long_term_memory_task: asyncio.Task[None] | None = None
    try:
        # setup() 会创建 checkpoint 相关表（幂等）
        await saver.setup()
        app.state.checkpointer = saver
        from src.db.migrate import upgrade_database

        await asyncio.to_thread(upgrade_database)

        print("[lifespan] 构建 agent ...")
        app.state.agent = build_agent(checkpointer=saver)

        print("[lifespan] 预热 CLAP ...")
        warmup_encoder()

        print("[lifespan] 加载感知轴 ...")
        load_axes()
        load_norm_stats()

        # 后台补齐"已收藏但缺 embedding"的歌（daemon 线程，不阻塞启动）：
        # 兜底后台任务因进程重启丢失 + 历史遗留缺口。
        print("[lifespan] 启动 embedding 补漏（后台）...")
        from src.services.recommendation.itunes_enrich import (
            start_reconcile_missing_embeddings,
        )

        start_reconcile_missing_embeddings()
        print("[lifespan] 启动场景记忆归纳任务...")
        from src.services.memory.file_memory import maintain_file_memory

        long_term_memory_task = asyncio.create_task(maintain_file_memory(), name="file-memory")
        print("[lifespan] 就绪。")
        yield
    finally:
        if long_term_memory_task is not None:
            long_term_memory_task.cancel()
            try:
                await long_term_memory_task
            except asyncio.CancelledError:
                pass
        await saver_cm.__aexit__(None, None, None)


app = FastAPI(title="MoodDJ API", version="0.4.2", lifespan=lifespan)

# 前端 Next dev server 用 localhost:3100（3000 落在 Windows winnat 保留端口区间内），Tauri 内嵌时是 tauri://localhost
_cors_origins = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:3100,http://127.0.0.1:3100,tauri://localhost,http://tauri.localhost",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(chat_router, prefix="/api")
app.include_router(clusters_router, prefix="/api")
app.include_router(perception_router, prefix="/api")
app.include_router(events_router, prefix="/api")
app.include_router(auth_router, prefix="/api")
app.include_router(playback_router, prefix="/api")
app.include_router(library_router, prefix="/api")

# Tauri 和浏览器共用 Next 的静态导出。放在 API 路由之后，保留流式响应。
web_dist = ROOT / "src" / "frontend" / "out"
if (web_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=web_dist, html=True), name="frontend")
