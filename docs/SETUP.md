# MoodDJ — Setup Guide / 上手指南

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
   http://localhost:8888/callback
   ```
   It must match `SPOTIFY_REDIRECT_URI` in `.env` character-for-character, or OAuth fails
   with `INVALID_CLIENT: Invalid redirect URI`.
   🇨🇳 回调地址必须与 `.env` 里 **一字不差**，否则授权报错。
3. Under **Which API/SDKs** tick **Web API** and **Web Playback SDK**.
4. Copy the **Client ID** and **Client Secret**.
5. **Add yourself as a user.** A new app is in *Development Mode* — only allowlisted users
   can authorize it (max 25). Go to **Settings → User Management** and add the email of the
   Spotify account you'll log in with. **Skip this and OAuth returns 403.**
   🇨🇳 新应用处于开发模式，必须在 *User Management* 把自己的 Spotify 邮箱加进白名单，
   否则授权 403。

### 3.2 LLM provider key

Pick **one** and set `LLM_PROVIDER` accordingly in `.env`:

| Provider | `LLM_PROVIDER` | Get a key |
|---|---|---|
| Google Gemini *(default)* | `google` | https://aistudio.google.com/apikey |
| OpenAI | `openai` | https://platform.openai.com/api-keys |
| Anthropic | `anthropic` | https://console.anthropic.com/ |

The agent and the offline tagging/naming steps all read this provider transparently.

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
(host port **5433**, db `mooddj_db`). Change the password for anything non-local.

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

This brings up `pgvector/pgvector:pg16` on host port **5433**. The schema is created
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

The desktop app registers itself as a Spotify Connect device via the Web Playback SDK, so
music plays in-window. (Browser-only dev: `npm run dev` serves Next.js on :3100, but the
desktop shell is the verified playback path.)

**Windows one-click:** `start.ps1` (or double-click `start.bat`) starts Docker/Postgres,
the backend, and the frontend in separate windows. Note it points at the conda env path
`D:\Anaconda3\envs\llm\python.exe` — edit `$CondaPy` in `start.ps1` to match your env.
🇨🇳 Windows 可用 `start.ps1` 一键起；脚本里 `$CondaPy` 改成你自己的 Python 路径。

---

## 11. (Optional) Backend in Docker / 后端容器部署

For a packaged/demo backend (GPU passthrough, CLAP in-container):

```bash
docker compose up -d backend
```

It connects to Postgres via `host.docker.internal:5433` and mounts `./clap_ckpt` + `./data`
read-from-host. Needs `nvidia-container-toolkit` for GPU and WSL2 memory ≥ 8 GB. Day-to-day
development uses local `run.py` instead (the backend service has `restart: "no"`).

---

## 12. Troubleshooting / 常见问题

| Symptom | Fix |
|---|---|
| `INVALID_CLIENT: Invalid redirect URI` | Dashboard Redirect URI ≠ `SPOTIFY_REDIRECT_URI`. Make them identical (`http://localhost:8888/callback`). |
| OAuth returns **403** | Add your Spotify email under the app's **User Management** (dev-mode allowlist). |
| You changed scopes and auth is stale | Delete `data/.spotify_token_cache` and re-run the `auth` step to re-consent. |
| `no_active_device` when playing | Needs Spotify **Premium** + an active device. Open the desktop app (it registers one) or play once on any Spotify client. |
| `libsndfile` / soundfile import error | `pip install --force-reinstall "soundfile>=0.12.1"`. |
| numpy errors from laion-clap | Pin `numpy==1.26.4` (not 2.x). |
| Postgres won't connect | Is the container up (`docker compose up -d postgres`)? Port **5433** free? Do `POSTGRES_*` in `.env` match `docker-compose.yml`? |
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
