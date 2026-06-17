# MoodDJ — an AI DJ that understands *vibe*, not keywords

MoodDJ is a personal, conversational AI DJ for your own Spotify library. You talk to it in
natural language — *"something for a rainy night, a bit melancholic"* — and it reasons about
your mood, searches your ~1,300 liked songs by **how they actually sound** (not by tags or
titles), and plays them with a reason. It also draws your whole library as an explorable
2D **map of sound**.

> Built as a self-use product **and** a portfolio project for LLM-application / agent
> engineering roles. The emphasis is on the conversational experience, an agentic tool-using
> core, and one hard technical centerpiece: **cross-modal audio retrieval with CLAP**.

<!-- TODO: add a hero GIF here — docs/screenshots/demo.gif (chat → recommend → play) -->
<!-- TODO: add docs/screenshots/map.png (the library map) -->

> **▶ Getting started:** MoodDJ is self-hosted — it runs on your machine with your own Spotify
> library and API keys. The full clone-to-run walkthrough (EN / 中文) is in
> **[docs/SETUP.md](docs/SETUP.md)**.

---

## Why this exists (and why it's harder than it looks)

In **November 2024 Spotify deprecated the endpoints** that every "smart playlist" toy was
built on: `audio-features` (danceability/energy/valence/tempo…), 30-second `preview_url`,
and the `recommendations` API. Overnight, the easy path to "understand a song" was gone.

So MoodDJ rebuilds that intelligence layer from scratch:

- **No `audio-features`?** → Generate **CLAP** audio embeddings from previews and derive my own
  interpretable "perception axes" (warmth / density / tension / brightness).
- **No `preview_url`?** → Recover 30-second previews via the **iTunes Search API** (~97% hit
  rate) to feed CLAP.
- **No `recommendations` API?** → Recommend with an **LLM + CLAP rerank** pipeline instead.

The result is a system that genuinely *listens* to the music rather than reading its metadata.

---

## What it can do

- 🎙️ **Talk to it instead of curating** — built for people who *never* make playlists. Say
  *"some songs for working out"* or *"quiet rainy-night indie"* and it infers the mood and
  context, picks tracks, narrates *why* it chose each one, and streams its reply token-by-token.
- 🔎 **Two engines surface your own library** — your liked songs are reachable by **CLAP**
  (cross-modal audio retrieval: a natural-language vibe → cosine search over audio embeddings,
  cross-language and tag-free) *and* steered by an **LLM** that reads your mood plus an objective
  per-track audio profile. No manual playlists, no genre tags.
- 🧭 **See your taste as a map** — every track projected to 2D (UMAP) and grouped into
  auto-named clusters (*月光旧歌*, *电光疾行*, *失控引擎*…). The cluster count adapts to your
  library (chosen by silhouette score, not fixed). Hover, click to play, and watch each
  song's **CLAP nearest neighbors** light up. New likes auto-join the map — no rebuild.
- 🌐 **Strong out-of-library discovery, two ways** — an **LLM-direct** path
  (`recommend_like` / `recommend_for_me` / `discover_by_vibe`) *and* a **last.fm
  collaborative-filtering** "deep discover" (real-listener co-occurrence recall → ranking) that
  surfaces songs the LLM alone would never name.
- 🎛️ **You control the source** — an explicit toggle scopes every request to *your library* or
  *new discovery* (no silent route drift), and a radio mode auto-refills the queue when it runs dry.
- ▶️ **Full in-window playback** — plays via the Spotify Web Playback SDK (the app registers
  itself as a Spotify Connect device) and can hand off to your phone / speakers.

### Capabilities at a glance

```mermaid
flowchart LR
    DJ([Conversational DJ<br/>mood + context])
    subgraph YOUR["Your liked library"]
      V1[Vibe search · CLAP]
      V2[Taste map · UMAP + clusters]
      V3[Play by name / artist · surprise-me]
    end
    subgraph OUT["Out-of-library discovery"]
      D1[LLM-direct<br/>recommend_like / _for_me / by_vibe]
      D2[last.fm CF<br/>deep_discover]
    end
    subgraph CTRL["Controls & feedback"]
      C1[Source toggle: library / discover]
      C2[Radio auto-continue]
      C3[like · dislike · remove]
    end
    DJ --> YOUR
    DJ --> OUT
    DJ --> CTRL
```

---

## Architecture

```mermaid
flowchart TD
    U[User] -->|chat / SSE| API[FastAPI backend]
    subgraph Agent["LangGraph stateful agent"]
      IR[intent_router] --> CE[context_enricher] --> PL[planner]
      PL --> EX[executor · 14 tools] --> RF[reflector]
      RF -->|retry| PL
      RF --> RS[responder · DJ persona]
    end
    API --> Agent
    TG[/recommend-source toggle<br/>library · discover/] -. scopes tools .-> PL
    EX -->|CLAP text→vec| PG[(PostgreSQL + pgvector)]
    EX -->|playback / library| SP[Spotify Web API]
    EX -->|CF recall| LF[last.fm API]
    EX -->|preview recovery| IT[iTunes Search API]
    Agent -.checkpointer.-> PG
    FE[Next.js + Tauri desktop] -->|Web Playback SDK| SP
    FE -->|SSE / REST| API
    FE -->|D3 map| MAP[Library map] --> PG
```

The agent is a **custom LangGraph `StateGraph`** (not the prebuilt ReAct agent): a router
short-circuits chit-chat, a planner picks tools, a **reflector** self-checks retrieval quality
and can loop back with a revised query, and a separate **responder** owns the DJ persona.
Destructive tools (e.g. removing a song) pause via a **human-in-the-loop interrupt**, and the
whole conversation is persisted with a **Postgres checkpointer** keyed by thread.

---

## Technical highlights

### 1. CLAP cross-modal retrieval (the centerpiece)
[LAION-CLAP](https://github.com/LAION-AI/CLAP) (HTSAT-base, `music_audioset_epoch_15`) maps
audio **and** text into the same 512-d space. Every track's 30s preview is encoded to a vector
(stored in `pgvector` with an HNSW index); a natural-language query is encoded by the same
model's text tower and matched by cosine similarity. This is what lets *"quiet rainy-night
indie"* find the right songs without any genre tags.

### 2. Interpretable perception axes (replacing the dead `audio-features`)
Instead of a black-box projection, each of 4 axes is defined by **semantically opposed anchor
phrases** (e.g. *"warm acoustic intimate"* vs *"cold metallic synthetic"*). Each track is
projected onto these axis directions and min-max normalized to `[0,1]` → **warmth / density /
tension / brightness**. These power the UI gauges and feed the LLM as objective audio cues so
it doesn't guess a song's mood from its title.

### 3. Library map: UMAP + KMeans + cross-cluster LLM naming
- 512-d CLAP embeddings → **UMAP** to 2D (clustering happens *on* the 2D coords so a cluster
  is literally a connected region on the map).
- **KMeans** with silhouette-selected *k* (=16).
- **Cross-cluster naming**: naming clusters one-by-one collapsed into near-duplicates ("深夜情
  歌 / 月光私语 / 深夜回忆"…) because a heavily warm-ballad library makes every cluster look
  the same in isolation. Feeding **all 16 clusters at once** and asking the LLM to *differentiate*
  them produced 16 distinct, evocative names.
- Rendered as **SVG + d3-zoom** (d3 is the gesture source only; React owns the DOM). The 1,248
  base points are memoized so pan/zoom only mutates one `<g transform>`.

### 4. Recommendation: the right signal for each job
Out-of-library discovery runs on **two engines**, chosen deliberately after offline validation:
- **LLM-direct** (`recommend_like`, `recommend_for_me`, `discover_by_vibe`): a recent-listening
  profile (top artists, completion rates, cluster distribution, time-of-day) is injected into the
  prompt, which reliably yields on-taste candidates.
- **last.fm collaborative filtering** (`deep_discover`): seeds → real-listener co-occurrence
  recall → co-occurrence-weighted ranking with per-artist diversity caps. This captures the
  "taste" dimension audio similarity simply can't see.

Two honest findings shaped this. A leave-one-out test showed **CLAP audio similarity is useless
as a taste gate** (AUC ≈ 0.5 — the LLM's picks already sit in the library's timbral neighborhood),
and **re-ranking by an averaged taste centroid washes out** on a diverse library. So CLAP is kept
only where it provably earns its place — in-library vibe search, the map, and reference-based
rerank (`recommend_like`) — never as a taste filter.

### 5. Explicit control over implicit routing
A **recommend-source toggle** (library vs. discover) physically swaps which tool set the planner
can see, instead of hoping the LLM routes correctly — *explicit control > implicit guessing*. The
"deep discover" button likewise **force-calls** its tool rather than leaving it to the planner,
and radio mode reuses the same source setting to auto-refill the queue when it empties.

### 6. Engineering around platform reality
- iTunes preview recovery + on-device CLAP encode pipeline (idempotent, with a `no_preview`
  failure cache) so newly-liked songs auto-acquire embeddings in the background.
- Library membership is the source of truth via `in_liked_songs`, kept in sync with Spotify's
  full liked-set rather than brittle diffs.

---

## Tech stack

| Layer | Tech |
|---|---|
| Backend | FastAPI, Python 3.10/3.11, SSE streaming |
| Agent | LangGraph (custom `StateGraph`), provider-agnostic LLM factory (Google / OpenAI / Anthropic) |
| ML | LAION-CLAP + PyTorch; UMAP + scikit-learn (KMeans) |
| Data | PostgreSQL + pgvector (HNSW) |
| Frontend | Next.js 16, React 19, Tailwind v4, d3-zoom |
| Desktop | Tauri 2 (Rust shell + WebView2) |
| Music & discovery | Spotify Web API + Web Playback SDK; last.fm API (CF recall); iTunes Search API (preview recovery) |

---

## The agent's 14 tools

Recommendation tools are **physically split by source mode** so the planner can't drift between
"search my library" and "discover new music"; the rest are mode-independent and always available.

| Mode | Tool | Purpose |
|---|---|---|
| **Library** | `search_by_vibe` | CLAP text→vector search over your liked songs |
| **Library** | `pick_random_from_library` | Surprise-me from the library |
| **Discover** | `discover_by_vibe` | LLM generates vibe-matched songs outside the library |
| **Discover** | `recommend_like` | "More like *X*" — LLM candidates + CLAP rerank |
| **Discover** | `recommend_for_me` | Profile-driven personalized discovery |
| **Discover** | `deep_discover` | last.fm CF recall + ranking (button-triggered, force-called) |
| Any | `play_track_by_name` | Resolve & play a specific song / artist (Spotify search) |
| Any | `list_by_artist` | An artist's tracks via LLM recall + Spotify verification |
| Any | `play_song` / `pause` / `skip` / `now_playing` | Playback control (+ play-history capture) |
| Any | `dislike_recommendation` | Soft negative feedback (exclude from future) |
| Any | `remove_from_library` | Delete from Spotify Liked Songs (HITL-confirmed) |

---

## Project layout

```
src/
  agent/         # LangGraph graph, nodes, tools, DJ persona, playback state
  services/
    clap/        # CLAP encoder
    recommendation/  # LLM candidates, rerank, user profile, last.fm CF (deep_discover)
    memory/      # recent summary, taste vector, cooldown/exclusion views
    clustering/  # incremental map placement
    spotify/     # OAuth, playback
  api/           # FastAPI app, SSE, routes (chat, library, playback, clusters, …)
  db/            # schema.sql, connection
  frontend/      # Next.js + Tauri (components, hooks, lib, contexts)
scripts/         # data prep, CLAP embeddings, tagging, clustering, naming, smoke tests
docs/            # SETUP.md (setup guide)
```

---

## Running it locally

MoodDJ is **single-user and self-hosted** — it indexes *your own* Spotify Liked Songs on
*your* machine. The full, copy-pasteable walkthrough (bilingual EN/中文) is in
**[`docs/SETUP.md`](docs/SETUP.md)**. The short version:

**Prerequisites:** Python 3.10/3.11, Node 20+, Rust + [Tauri prereqs](https://tauri.app/start/prerequisites/),
Docker, a Spotify **Premium** account + a registered
[Spotify app](https://developer.spotify.com/dashboard), an LLM provider key, and the CLAP
weights (`music_audioset_epoch_15_esc_90.14.pt`, ~2.4 GB).

```bash
# 1. Configure
cp .env.example .env                              # Spotify id/secret + an LLM key
cp src/frontend/.env.local.example src/frontend/.env.local

# 2. Deps + CLAP weights + database
pip install -e ".[ml]"                            # or: pip install -r requirements.txt (exact pins)
mkdir -p clap_ckpt && curl -L -o clap_ckpt/music_audioset_epoch_15_esc_90.14.pt \
  https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt
docker compose up -d postgres

# 3. Check the environment, then run the whole data pipeline (idempotent / resumable)
python scripts/preflight.py        # checks deps, keys, GPU, weights, DB — with fix hints
python scripts/setup_pipeline.py   # OAuth → fetch library → previews → CLAP → DB → tags → map

# 4. Run it
python run.py                                     # backend (must use run.py on Windows)
cd src/frontend && npm install && npm run tauri dev   # desktop app
```

> ⚠️ On Windows, start the backend with `python run.py`, **not** bare `uvicorn` — the async
> Postgres checkpointer requires the Selector event loop policy, set in `run.py` before import.
> Windows users can also one-click `start.ps1` / `start.bat`.

`setup_pipeline.py` orchestrates the 11 data-prep scripts in order (run `--list` to see them,
`--from <step>` to resume).

---

## Status

| Phase | State |
|---|---|
| Data + Spotify ingestion | ✅ |
| CLAP semantic index | ✅ |
| LLM library organization (tag / cluster / map) | ✅ |
| DJ agent core (LangGraph, HITL, streaming) | ✅ |
| Recommendation + feedback loop | ✅ in-library + LLM-direct + last.fm CF; diversity controls in progress |
| Frontend (chat, player, map) | ✅ |
| Packaging (backend Docker ✅ GPU/CLAP; demo) | 🚧 in progress |

---

## Notable decisions & lessons

- **Don't over-engineer for 1,300 songs.** SVG (not Canvas) for the map; KMeans (not HDBSCAN);
  no learned recommender — an LLM with a good prompt beats a fragile model at this scale.
- **Verify the centerpiece, then be honest about it.** End-to-end testing revealed the taste
  centroid was orthogonal noise; the fix was to *stop* using CLAP rerank where it didn't help.
- **Use the signal that works.** A leave-one-out test proved CLAP audio similarity is a poor
  taste gate (AUC ≈ 0.5), so out-of-library discovery leans on last.fm collaborative filtering
  while CLAP stays on the jobs it's measurably good at.
- **Cross-cluster naming > per-cluster naming** when your data is lopsided.
- **The DB is the progress state.** Long LLM batch jobs (tagging) resume by querying what's
  already done — no separate checkpoint files.

🤖 Parts of this project were built with [Claude Code](https://claude.com/claude-code).
