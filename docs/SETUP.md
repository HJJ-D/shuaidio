# MoodDJ — Setup Guide / 上手指南

# 启动（先确保 postgres 在跑）
docker start mooddj-postgres
docker compose up -d backend

# 看启动日志（CLAP 加载 ~30-60s 才 ready）
docker logs shuaidio-backend-1 -f

# 停止
docker compose stop backend

cd src/frontend
npm run tauri dev


This guide takes you from a fresh `git clone` to a running app. It is **bilingual**:
English is primary, with 中文 notes on the steps that bite people.

本指南带你从 `git clone` 一路跑到应用启动。英文为主，关键易错步骤附中文注解。

> MoodDJ is a **single-user, self-hosted** app: it indexes *your own* Spotify Liked
> Songs and runs entirely on your machine. There is no shared server — every user
> goes through the setup below with their own keys and their own library.
>
> MoodDJ 是**单用户、自托管**应用：它索引**你自己**的 Spotify 收藏并完全在本机运行。
> 没有公共服务器——每个人都用自己的密钥、自己的曲库走一遍下面的流程。

---

## 0. The big picture / 全流程一览

```
        ┌─────────────── you do this once, by hand / 手动一次 ───────────────┐
clone ▶ install deps ▶ get keys (Spotify/LLM) ▶ fill .env ▶ download CLAP weights ▶ start Postgres
        └────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                    python scripts/preflight.py          ← checks everything above
                                      │
                                      ▼
                  python scripts/setup_pipeline.py        ← scripted: OAuth → fetch library →
                                      │                      previews → CLAP → DB → tags → map
                                      ▼
        python run.py   +   cd src/frontend && npm run tauri dev   ← run the app
```

**Estimated time:** ~30–60 min hands-on, plus the pipeline run (mostly unattended;
CLAP embeddings are minutes on GPU / tens of minutes on CPU, LLM tagging is the long pole).

**预计耗时**：手动部分约 30–60 分钟；管线运行大多无人值守（CLAP embedding 在 GPU 上几分钟、
CPU 上几十分钟；LLM 打标签最慢，按曲库大小和 API 限速从十几分钟到数小时）。

---

## 1. Prerequisites / 前置条件

Install these first. The setup scripts assume they exist.

| Tool | Version | Why / 用途 |
|---|---|---|
| **Python** | 3.10 or 3.11 | Backend + data pipeline. 3.11 recommended (pyproject), 3.10 works. |
| **Node.js** | 20+ | Frontend (Next.js 16 / React 19). |
| **Rust + Tauri prereqs** | latest stable | Desktop shell. See [tauri.app prerequisites](https://tauri.app/start/prerequisites/). On Windows you also need **WebView2** (preinstalled on Win11 / updated Win10). |
| **Docker Desktop** | latest | Runs Postgres + pgvector. |
| **Disk** | ~3 GB free | CLAP weights (~2.4 GB) + previews + DB. |

Accounts / 账号：

- A **Spotify Premium** account (Premium is required for playback control via the Web API).
- One **LLM provider** key — Google Gemini (default), OpenAI, **or** Anthropic.
- *(Optional)* a free **last.fm** API key — only the "deep discover" recommendation uses it.

> 🇨🇳 Spotify **必须是会员（Premium）**，否则播放控制 API 不可用。LLM 三选一即可。
> last.fm 可选，只有"深度推荐"功能用到。

---

## 2. Get the code / 获取代码

```bash
git clone <your-fork-url> mooddj
cd mooddj
```

---

## 3. Accounts & keys (manual) / 账号与密钥（手动，无法脚本化）

### 3.1 Spotify developer app

1. Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and
   **Create app**.
2. **Redirect URI** — add **exactly**:
   ```
   http://127.0.0.1:8888/callback
   ```
   It must match `SPOTIFY_REDIRECT_URI` in `.env` character-for-character, or OAuth fails
   with `INVALID_CLIENT: Invalid redirect URI`.
   🇨🇳 回调地址必须与 `.env` 里 **一字不差**，否则授权报错。
3. Under **Which API/SDKs** tick **Web API** and **Web Playback SDK**.
4. Copy the **Client ID** and **Client Secret**.
5. **Add yourself as a user.** Personal-tier apps require an allowlisted account.
   Go to **Settings → User Management** and add the email of the
   Spotify account you'll log in with. **Skip this and OAuth returns 403.**
   🇨🇳 Personal 应用必须在 *User Management* 把自己的 Spotify 邮箱加进白名单，
   否则授权 403。

### 3.2 LLM provider key

Pick **one** and set `LLM_PROVIDER` accordingly in `.env`:

| Provider | `LLM_PROVIDER` | Get a key |
|---|---|---|
| OpenAI `gpt-5.4-mini` *(default)* | `openai` | https://platform.openai.com/api-keys |
| 智谱 `glm-4-flash` | `zhipu` | https://open.bigmodel.cn/usercenter/apikeys |
| Google Gemini | `google` | https://aistudio.google.com/apikey |
| Anthropic | `anthropic` | https://console.anthropic.com/ |

The agent and the offline tagging/naming steps all read this provider transparently.
When using `zhipu`, set `ZHIPUAI_API_KEY`; its default OpenAI-compatible endpoint is
`https://open.bigmodel.cn/api/paas/v4/`.

### 3.3 last.fm key (optional)

Instant free key (only the API key is used, not the shared secret):
https://www.last.fm/api/account/create

---

## 4. Configure environment / 配置环境变量

```bash
cp .env.example .env
# Fill: Spotify client id/secret, your LLM key, (optional) last.fm key.

cp src/frontend/.env.local.example src/frontend/.env.local
# Default points the frontend at http://localhost:8000 — fine for local dev.
```

`.env` and the token cache are git-ignored. **Never commit them.**
🇨🇳 `.env` 已在 `.gitignore` 中，切勿提交密钥。

The default Postgres values in `.env.example` already match `docker-compose.yml`
(host port **5434**, db `mooddj_db`). Change the password for anything non-local.

### Optional LangSmith tracing / 可选的 LangSmith 追踪

In your EU LangSmith workspace, register an agent with the identifier `mooddj` and
create an API key from that workspace. Add these values to the backend `.env`.
在 LangSmith 的 EU 工作区注册标识符为 `mooddj` 的 Agent，并在同一工作区创建 API key。
把以下变量加到后端 `.env`。

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
LANGSMITH_AGENT_ID=mooddj
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_HIDE_INPUTS=true
LANGSMITH_HIDE_OUTPUTS=true
```

Remove any `LANGSMITH_PROJECT`, `LANGCHAIN_PROJECT`, or `LANGCHAIN_SESSION` settings.
Restart the local backend or run `docker compose up -d --build backend`. Send a chat
message, then select `mooddj` → **Tracing** → **Local** in LangSmith. The trace shows
graph nodes, model and tool calls, latency, and errors. Turns and approval resumes
share a thread ID. Each terminal session has its own thread and the `cli` tag.

移除旧的 `LANGSMITH_PROJECT`、`LANGCHAIN_PROJECT` 或 `LANGCHAIN_SESSION`。重启本地后端，或用
`docker compose up -d --build backend` 更新容器。发一条消息后，在 LangSmith 选择 `mooddj` →
**Tracing** → **Local** 查看节点、模型和工具的耗时及错误。多轮对话与审批续跑按会话 ID 归组，
CLI 按每次启动归组并带 `cli` 标签。

The `HIDE` settings omit the input and output fields from uploaded traces. Tracing
still uploads metadata, events, and errors. Set `LANGSMITH_TRACING=false` to disable
uploads entirely.

示例中的 `HIDE` 开关会隐藏上传记录的输入和输出字段，元数据、事件和错误仍会上报。
设 `LANGSMITH_TRACING=false` 可关闭追踪。

For a key scoped to multiple workspaces, set `LANGSMITH_WORKSPACE_ID`. See the
[LangSmith agent addressing guide](https://docs.langchain.com/langsmith/log-traces-to-agent).

---

## 5. Install Python dependencies / 安装 Python 依赖

Use a fresh virtual env (conda or `venv`):

```bash
# conda
conda create -n mooddj python=3.11 -y
conda activate mooddj

# OR venv
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install the project with the ML extras (CLAP / torch / umap / sklearn):

```bash
pip install --upgrade pip
pip install -e ".[ml]"
```

> **Want the exact versions this project is verified on?** Use the pinned
> [`requirements.txt`](../requirements.txt) instead — it's a `pip freeze` snapshot of the
> working conda env. Install PyTorch from the PyTorch index first (see the file header),
> then `pip install -r requirements.txt`.
> 🇨🇳 想要逐版本锁定、与开发环境完全一致，用根目录的 `requirements.txt`（先按文件头装 torch，
> 再 `pip install -r requirements.txt`）。

> **GPU torch (optional but recommended).** `pip install -e ".[ml]"` gives you CPU torch.
> For an NVIDIA GPU, install the CUDA build *first* (then the line above won't override it):
> ```bash
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```
> 🇨🇳 想用 GPU 跑 CLAP，先按上面装 CUDA 版 torch，再 `pip install -e ".[ml]"`。

**Two known gotchas** (already pinned, but if you build the env by hand):

- `numpy` must stay on **1.26.x** — `laion-clap` is not compatible with numpy 2.x.
- If you hit a `libsndfile` DLL error on import:
  `pip install --force-reinstall "soundfile>=0.12.1"`.

🇨🇳 两个坑：numpy 锁 1.26.x（laion-clap 不兼容 2.x）；soundfile 报 libsndfile DLL 缺失时强制重装。

> Server-only / headless CLAP environments (e.g. an A100 box) have a separate pinned
> recipe in [`requirements-berzelius.txt`](../requirements-berzelius.txt).

---

## 6. Download the CLAP weights / 下载 CLAP 权重 (~2.4 GB)

```bash
mkdir -p clap_ckpt
# curl
curl -L -o clap_ckpt/music_audioset_epoch_15_esc_90.14.pt \
  https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt
# or wget
wget -P clap_ckpt \
  https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt
```

The default `CLAP_CKPT_PATH` in `.env` already points at this location. Put it elsewhere?
Update `CLAP_CKPT_PATH`. The file is git-ignored.

🇨🇳 默认路径已对齐 `.env`，放别处就改 `CLAP_CKPT_PATH`。

---

## 7. Start Postgres / 启动数据库

```bash
docker compose up -d postgres
```

This brings up `pgvector/pgvector:pg16` on host port **5434**. The schema is created
automatically by the pipeline's `import` step (or `import_tracks.py --apply-schema`).

🇨🇳 数据库用 Docker 起，schema 由管线的 `import` 步自动建表，无需手动 `psql`。

---

## 8. Preflight check / 环境自检

Before the long pipeline, verify everything above is wired up:

```bash
python scripts/preflight.py
```

It checks Python, all ML imports, GPU/CPU, ffmpeg, every `.env` key, the CLAP weights file,
and the Postgres connection — printing a fix hint for each problem. Exit code 0 = ready.

🇨🇳 一次性体检：Python / 依赖 / GPU / ffmpeg / 各项密钥 / CLAP 权重 / 数据库连接，
逐项给修复提示。返回 0 即就绪。

---

## 9. Run the data pipeline / 跑数据管线

One command runs every data-prep step in order. **Every step is idempotent and
resumable** — if it crashes or you Ctrl-C, just run it again and it skips finished work.

```bash
python scripts/setup_pipeline.py
```

What it does, in order (see `--list`):

| # | Step | Notes |
|---|---|---|
| 1 | `auth` | **Opens a browser** for Spotify OAuth on first run; token cached in `data/`. |
| 2 | `metadata` | Fetches *your* Liked Songs → `data/spotify_metadata.json`. |
| 3 | `previews-enrich` | Finds 30s preview URLs via the iTunes Search API (~97% hit). |
| 4 | `previews-download` | Downloads previews → `data/previews/`. |
| 5 | `verify-audio` | Sample-checks that previews decode. |
| 6 | `embeddings` | **CLAP audio embeddings.** Uses your GPU if present, else CPU (slower). |
| 7 | `import` | Applies the DB schema + loads metadata/embeddings into Postgres. |
| 8 | `perception` | Computes the 4 interpretable axes (warmth/density/tension/brightness). |
| 9 | `tag` | **LLM tags every song** (mood/scene/style). Costs API tokens; resumable. |
| 10 | `cluster` | UMAP→2D + KMeans → the library map clusters. |
| 11 | `name` | LLM names each cluster (all clusters at once, differentiated). |

Useful flags:

```bash
python scripts/setup_pipeline.py --list             # show steps, run nothing
python scripts/setup_pipeline.py --dry-run          # print the commands it would run
python scripts/setup_pipeline.py --from embeddings  # resume from a step
python scripts/setup_pipeline.py --only tag,cluster,name
python scripts/setup_pipeline.py --skip verify-audio
python scripts/setup_pipeline.py --tag-limit 12     # tag only 12 songs first (quick taste test)
```

> **The `tag` step is the long pole** — one LLM call per batch across your whole library,
> throttled to respect rate limits. Start with `--tag-limit 12` to sanity-check quality and
> your API key, then run it unthrottled. It resumes from the DB, so partial runs are fine.
> 🇨🇳 打标签最慢（按曲库逐批调 LLM + 节流）。建议先 `--tag-limit 12` 验证质量与密钥，
> 再全量跑；进度记在数据库里，断了重跑会续。

The pipeline runs `preflight.py` first and aborts on blockers (bypass with `--skip-preflight`).

---

## 10. Run the app / 运行应用

**Backend** (FastAPI on :8000):

```bash
python run.py
```

> ⚠️ On Windows, **always start with `python run.py`, not bare `uvicorn`**. The async
> Postgres checkpointer needs the Selector event loop policy, which `run.py` sets before
> uvicorn imports anything. Bare `uvicorn` will crash with a psycopg `InterfaceError`.
> 🇨🇳 Windows 上必须用 `python run.py` 启动，不能裸 `uvicorn`（事件循环政策坑）。

**Frontend** (Tauri desktop app — full in-window playback):

```bash
cd src/frontend
npm install
npm run tauri dev
```

The desktop app registers itself as a Spotify Connect device via the Web Playback SDK.
For local browser development, `npm run dev` serves Next.js on port 3100.

**Windows one-click:** `start.ps1` (or double-click `start.bat`) starts Docker/Postgres,
the backend, and the frontend in separate windows. Note it points at the conda env path
`D:\Anaconda3\envs\llm\python.exe` — edit `$CondaPy` in `start.ps1` to match your env.
🇨🇳 Windows 可用 `start.ps1` 一键起；脚本里 `$CondaPy` 改成你自己的 Python 路径。

### 10.1 iPhone 网页（Tailscale Serve）

1. 在电脑上进入 `src/frontend` 执行 `npm run build`，生成 `out/`。前后端使用同一个地址，构建时让 `NEXT_PUBLIC_API_BASE` 保持未设置。构建后启动或重启 `run.py`。用 `http://127.0.0.1:8000/` 检查电脑能否打开页面。
2. 在 Tailscale 管理后台启用 MagicDNS 和 HTTPS Certificates。MoodDJ 是单用户实例，页面和 API 共用你的聊天、曲库及 Spotify 授权。共享 tailnet 时，先让管理员用访问规则将电脑的 Serve `443` 限给你允许的设备。电脑上运行以下命令，记下输出的 `https://…ts.net` 地址。[Tailscale Serve 文档](https://tailscale.com/docs/features/tailscale-serve)

   ```powershell
   & "$env:ProgramFiles\Tailscale\tailscale.exe" serve --bg http://127.0.0.1:8000
   ```

3. 如果后端已有有效的 Spotify 授权，iPhone 会直接复用它。若要在 iPhone 上首次授权或重新授权，在根目录 `.env` 里设置 `SPOTIFY_WEB_ORIGIN` 为上一步的 HTTPS 地址，并在现有 Spotify 应用的 Redirect URIs 里额外登记该地址加上 `/api/auth/spotify/callback`。保存后重启后端。Spotify 要求回调地址逐字符匹配，并使用 Premium 账号播放。[回调地址规则](https://developer.spotify.com/personal/documentation/web-api/concepts/redirect_uri) · [Web Playback SDK](https://developer.spotify.com/personal/documentation/web-playback-sdk)
4. 在 iPhone 上打开 Tailscale，然后用 Safari 打开 HTTPS 地址。需要授权时点 **Connect Spotify**，用这套 MoodDJ 的 Spotify 账号登录。回到页面后点 **Play on this device**，再请 DJ 放歌或从 Queue 点歌。Safari 提示 **Resume audio** 时，再点一次以继续播放。[Spotify 移动浏览器播放说明](https://developer.spotify.com/personal/documentation/web-playback-sdk/tutorials/getting-started)

---

## 11. (Optional) Backend in Docker / 后端容器部署

For a packaged/demo backend (GPU passthrough, CLAP in-container):

```bash
docker compose up -d backend
```

It connects to Postgres via `host.docker.internal:5434` and mounts `./clap_ckpt` + `./data`
read-from-host. Needs `nvidia-container-toolkit` for GPU and WSL2 memory ≥ 8 GB. Day-to-day
development uses local `run.py` instead (the backend service has `restart: "no"`).

---

## 12. Troubleshooting / 常见问题

| Symptom | Fix |
|---|---|
| `INVALID_CLIENT: Invalid redirect URI` | Register the exact redirect URI from `SPOTIFY_REDIRECT_URI` for desktop, or `SPOTIFY_WEB_ORIGIN` plus `/api/auth/spotify/callback` for Tailscale. |
| OAuth returns **403** | Add your Spotify email under the app's **User Management** (dev-mode allowlist). |
| You changed scopes and auth is stale | Delete `data/.spotify_token_cache` and re-run the `auth` step to re-consent. |
| `no_active_device` when playing | Needs Spotify **Premium** + an active device. Open the desktop app (it registers one) or play once on any Spotify client. |
| `libsndfile` / soundfile import error | `pip install --force-reinstall "soundfile>=0.12.1"`. |
| numpy errors from laion-clap | Pin `numpy==1.26.4` (not 2.x). |
| Postgres won't connect | Is the container up (`docker compose up -d postgres`)? Port **5434** free? Do `POSTGRES_*` in `.env` match `docker-compose.yml`? |
| Backend crashes on Windows with psycopg `InterfaceError` | Start with `python run.py`, not bare `uvicorn`. |
| CLAP embeddings very slow | You're on CPU. Install CUDA torch (§5) for GPU, or just let it run — it's one-time and resumable. |
| ffmpeg / can't decode `.m4a` | `pip install -e ".[ml]"` installs `imageio-ffmpeg` (bundled binary); or install system ffmpeg. |

---

## 13. Manual vs. scripted — at a glance / 手动 vs 脚本

| Must do by hand / 手动 | Scripted for you / 已脚本化 |
|---|---|
| Install Python/Node/Rust/Docker (§1) | Environment self-check (`preflight.py`) |
| Register Spotify app + allowlist yourself (§3.1) | Spotify OAuth + fetch your library |
| Get an LLM key (§3.2) | iTunes preview lookup + download |
| Fill `.env` / `.env.local` (§4) | CLAP embedding generation (GPU/CPU auto) |
| `pip install -e ".[ml]"` (§5) | DB schema + import |
| Download CLAP weights (§6) | Perception axes, LLM tagging, clustering, naming |
| `docker compose up -d postgres` (§7) | All orchestrated by `setup_pipeline.py` |

Once the pipeline finishes, day-to-day is just: `python run.py` + `npm run tauri dev`.
