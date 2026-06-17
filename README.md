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

- 🎙️ **Conversational DJ** — multi-turn chat that infers mood and context, narrates *why* it
  picks each track, and streams its responses token-by-token.
- 🔎 **Search your library by vibe** — `"like a song you'd hear in a rainy café"` → CLAP text
  encoder → cosine search over your audio embeddings. Cross-language, description-based.
- 🧭 **Library map** — all your tracks projected to 2D (UMAP) and grouped into 16
  auto-named clusters (e.g. *月光旧歌*, *电光疾行*, *失控引擎*). Hover, click to play, and see
  each song's **CLAP nearest neighbors** live.
- 🆕 **New likes auto-join the map** — like a song (here or on any Spotify device) and it gets
  a CLAP embedding + a map position automatically, no rebuild.
- 🤝 **Personalized recommendations** — `recommend_for_me` builds a taste profile from your
  recent listening (top artists, completion rates, cluster distribution, time-of-day) and
  finds new songs *outside* your library.
- ▶️ **Full playback** — plays in-window via the Spotify Web Playback SDK (the app registers
  itself as a Spotify Connect device) and can hand off to your phone / speakers.

---

## Architecture

```mermaid
flowchart TD
    U[User] -->|chat / SSE| API[FastAPI backend]
    subgraph Agent["LangGraph stateful agent"]
      IR[intent_router] --> CE[context_enricher] --> PL[planner]
      PL --> EX[executor / tools] --> RF[reflector]
      RF -->|retry| PL
      RF --> RS[responder]
    end
    API --> Agent
    EX -->|CLAP text→vec| PG[(PostgreSQL + pgvector)]
    EX -->|playback / library| SP[Spotify Web API]
    Agent -.checkpointer.-> PG
    FE[Next.js + Tauri desktop] -->|Web Playback SDK| SP
    FE -->|SSE / REST| API
    FE -->|D3 scatter| MAP[Library map]
    MAP --> PG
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

### 4. Personalization without over-fitting
A view-based **memory layer** computes a recent-listening summary and a taste centroid (with
fatigue weighting + recency decay). A key honest finding: **CLAP re-ranking by the taste
centroid was near-useless** — averaging a diverse library produces a washed-out vector with no
discrimination. So `recommend_for_me` relies on injecting the profile into the LLM prompt
(which *does* produce on-taste candidates) and skips the centroid rerank. CLAP rerank stays
where it earns its keep: reference-based (`recommend_like`) and vibe search.

### 5. Engineering around platform reality
- iTunes preview recovery + on-device CLAP encode pipeline (idempotent, with a `no_preview`
  failure cache) so newly-liked songs auto-acquire embeddings in the background.
- Library membership is the source of truth via `in_liked_songs`, kept in sync with Spotify's
  full liked-set rather than brittle diffs.

---

## Tech stack

| Layer | Tech |
|---|---|
| Backend | FastAPI, Python 3.11+, SSE streaming |
| Agent | LangGraph (custom `StateGraph`), provider-agnostic LLM factory (OpenAI / Anthropic / Google) |
| ML | LAION-CLAP + PyTorch; UMAP + scikit-learn (KMeans) |
| Data | PostgreSQL + pgvector (HNSW) |
| Frontend | Next.js 16, React 19, Tailwind v4, d3-zoom |
| Desktop | Tauri 2 (Rust shell + WebView2) |
| Music | Spotify Web API + Web Playback SDK; iTunes Search API (preview recovery) |

---

## The agent's tools (10)

| Tool | Purpose |
|---|---|
| `search_by_vibe` | CLAP text→vector search over the liked library |
| `play_track_by_name` | Resolve & play a specific song / artist (Spotify search) |
| `list_by_artist` | Browse an artist's tracks |
| `recommend_like` | "More like *X*" — LLM candidates + CLAP rerank, out-of-library |
| `recommend_for_me` | Profile-driven personalized discovery |
| `play_song` / `pause` / `skip` | Playback control (+ play-history capture) |
| `dislike_recommendation` | Soft negative feedback (exclude from future) |
| `remove_from_library` | Delete from Spotify Liked Songs (HITL-confirmed) |

---

## Project layout

```
src/
  agent/         # LangGraph graph, nodes, tools, DJ persona, playback state
  services/
    clap/        # CLAP encoder
    recommendation/  # reference resolver, LLM candidates, rerank, user profile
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
pip install -e ".[ml]"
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
| Recommendation + feedback loop | ✅ core; diversity controls in progress |
| Frontend (chat, player, map) | ✅ |
| Packaging (backend Docker ✅ GPU/CLAP; demo) | 🚧 in progress |

---

## Notable decisions & lessons

- **Don't over-engineer for 1,300 songs.** SVG (not Canvas) for the map; KMeans (not HDBSCAN);
  no learned recommender — an LLM with a good prompt beats a fragile model at this scale.
- **Verify the centerpiece, then be honest about it.** End-to-end testing revealed the taste
  centroid was orthogonal noise; the fix was to *stop* using CLAP rerank where it didn't help.
- **Cross-cluster naming > per-cluster naming** when your data is lopsided.
- **The DB is the progress state.** Long LLM batch jobs (tagging) resume by querying what's
  already done — no separate checkpoint files.

🤖 Parts of this project were built with [Claude Code](https://claude.com/claude-code).
