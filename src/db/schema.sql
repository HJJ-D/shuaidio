-- MoodDJ 数据库 Schema
-- 使用 pgvector 扩展支持 embedding 存储
--
-- 设计原则（2026-05-14 决策）：
--   1. 单用户项目，无 users 表
--   2. 单歌单语义（Spotify Liked Songs），无 playlists 表
--   3. Spotify audio_features 端点 2024.11 已废弃，由 CLAP embedding 替代
--   4. 删除收藏走"屏蔽列表"模式：tracks.excluded 布尔列，本地数据保留

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- tracks：歌曲基础信息
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tracks (
    track_id            VARCHAR(64) PRIMARY KEY,            -- Spotify track ID
    name                TEXT NOT NULL,
    artists             TEXT[] NOT NULL,                    -- 艺术家名字
    artist_ids          TEXT[],                             -- Spotify 艺术家 ID
    album               TEXT,
    album_id            VARCHAR(64),
    duration_ms         INTEGER,
    popularity          INTEGER,
    uri                 TEXT,                               -- spotify:track:xxx
    external_url        TEXT,
    is_local            BOOLEAN DEFAULT FALSE,

    -- iTunes 反查（Spotify preview_url 已废，用 iTunes 兜底）
    itunes_preview_url  TEXT,
    itunes_track_id     BIGINT,
    preview_local_path  TEXT,                               -- data/previews/{id}.m4a
    itunes_no_preview   BOOLEAN NOT NULL DEFAULT FALSE,     -- iTunes 反查失败缓存（避免重复请求）

    -- 来源 & 时间
    source              TEXT NOT NULL DEFAULT 'spotify_liked',
                        -- 'spotify_liked' | 'llm_recommended_accepted' | ...
    added_at            TIMESTAMPTZ,                        -- 加入 Liked Songs 的时间（nullable，旧数据无）

    -- 屏蔽列表（删除收藏的本地标记）
    excluded            BOOLEAN NOT NULL DEFAULT FALSE,
    excluded_at         TIMESTAMPTZ,

    -- Liked Songs 成员状态（refresh 时若某歌已从 Liked Songs 移除则置 FALSE，数据保留）
    --   in_liked_songs=FALSE 与 excluded=TRUE 语义不同：前者是"用户在 Spotify 取消了收藏"，
    --   后者是"用户在 MoodDJ 里 dislike / 删除"。画像构建器可据此降权但不强制屏蔽。
    in_liked_songs      BOOLEAN NOT NULL DEFAULT TRUE,
    liked_removed_at    TIMESTAMPTZ,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 检索时只扫未屏蔽的歌
CREATE INDEX IF NOT EXISTS idx_tracks_active
    ON tracks (track_id) WHERE excluded = FALSE;

-- 兼容已存在的库：补列（PG 9.6+ 支持 ADD COLUMN IF NOT EXISTS，幂等）
ALTER TABLE tracks ADD COLUMN IF NOT EXISTS in_liked_songs   BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE tracks ADD COLUMN IF NOT EXISTS liked_removed_at TIMESTAMPTZ;

-- ---------------------------------------------------------------------------
-- track_embeddings：CLAP audio embedding
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS track_embeddings (
    track_id        VARCHAR(64) PRIMARY KEY REFERENCES tracks(track_id) ON DELETE CASCADE,
    embedding       vector(512) NOT NULL,
    model_version   VARCHAR(64) NOT NULL DEFAULT 'music_audioset_epoch_15',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW 近似最近邻索引（pgvector >= 0.5.0）
CREATE INDEX IF NOT EXISTS idx_track_embeddings_hnsw
    ON track_embeddings USING hnsw (embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- track_perception：CLAP 派生的可解释感知轴（替代被砍的 Spotify audio_features）
--
-- 4 个轴由"语义对立锚词"定义：
--   warmth     = audio · (warm_anchor - cold_anchor) 归一化到 [0,1]
--   density    = audio · (dense_anchor - sparse_anchor) 归一化到 [0,1]
--   tension    = audio · (tense_anchor - relaxed_anchor) 归一化到 [0,1]
--   brightness = audio · (bright_anchor - dark_anchor) 归一化到 [0,1]
--
-- 详见 scripts/compute_perception_axes.py。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS track_perception (
    track_id        VARCHAR(64) PRIMARY KEY REFERENCES tracks(track_id) ON DELETE CASCADE,
    warmth          REAL NOT NULL,                           -- [0, 1]
    density         REAL NOT NULL,
    tension         REAL NOT NULL,
    brightness      REAL NOT NULL,
    axes_version    VARCHAR(32) NOT NULL DEFAULT 'v1',       -- 改锚词后递增，便于回滚比较
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- track_tags：LLM 打的标签（Phase 3 使用，预先建表）
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS track_tags (
    track_id       VARCHAR(64) REFERENCES tracks(track_id) ON DELETE CASCADE,
    tag_type       VARCHAR(32),                             -- 'mood' | 'scene' | 'genre'
    tag_value      TEXT,
    confidence     REAL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (track_id, tag_type, tag_value)
);

-- ---------------------------------------------------------------------------
-- user_events：用户语义事件流水（dislike / like / exclude / recommend_*）
--
-- 注意：Phase 4.2c Step 4a 起，**播放数据不再写这张表**，迁到 play_history（强类型字段，
-- 聚合查询快得多）。本表只剩"语义事件"语义。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS user_events (
    id          BIGSERIAL PRIMARY KEY,
    track_id    VARCHAR(64) NOT NULL REFERENCES tracks(track_id),
    action      TEXT NOT NULL,
                -- 'like' | 'unlike' | 'exclude' | 'dislike' | 'recommend_shown' | 'recommend_accepted'
                -- ('play' / 'skip' 历史值已不再使用，迁到 play_history)
    context     JSONB,                                       -- {"query": "...", "session_id": "...", ...}
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_events_track ON user_events (track_id);
CREATE INDEX IF NOT EXISTS idx_user_events_action_time ON user_events (action, created_at DESC);

-- ---------------------------------------------------------------------------
-- play_history：用户播放流水（Phase 4.2c Step 4a）
--
-- 与 user_events 分离的原因：
--   1. 写入频率高 — 每首歌一次，循环播放会有多条记录（这本身就是偏好信号）
--   2. 强类型字段（INTEGER）便于聚合查询，比 user_events.context JSONB 快得多
--   3. 职责清晰：play_history 只记播放，user_events 只记语义事件
--
-- 设计要点：
--   - completion_ratio 是 generated column（PG 12+），由 played_ms / duration_ms 算出
--     —— 阈值（0.8 完成 / 0.2 跳过）由画像构建器在查询时决定，不写死在 schema
--   - source 区分播放来源，便于评估"推荐歌的接受率 vs Liked Songs 的完成率"
--   - vibe_query 关联推荐 query，便于评估某条 query 推出来的歌的实际接受情况
--   - started_at 由**前端给**（用户实际开始播放的时间）；created_at 是 DB 写入时间
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS play_history (
    id                BIGSERIAL PRIMARY KEY,
    track_id          VARCHAR(64) NOT NULL REFERENCES tracks(track_id),
    started_at        TIMESTAMPTZ NOT NULL,
    played_ms         INTEGER NOT NULL CHECK (played_ms >= 0),
    duration_ms       INTEGER CHECK (duration_ms IS NULL OR duration_ms > 0),
    completion_ratio  REAL GENERATED ALWAYS AS (
        CASE
            WHEN duration_ms IS NULL OR duration_ms <= 0 THEN NULL
            ELSE LEAST(played_ms::real / duration_ms, 1.0)
        END
    ) STORED,
    source            TEXT,                                  -- 'recommendation' | 'liked_songs' | 'on_demand' | 'queue'
    vibe_query        TEXT,                                  -- 推荐场景下的引出 query（可空）
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_play_history_started_desc
    ON play_history (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_play_history_track_started
    ON play_history (track_id, started_at DESC);

-- ---------------------------------------------------------------------------
-- long_term_memories: 可解释、可回溯的长期偏好
--
-- 与 play_history / user_events（原始事实）分层：这张表只存每日归纳后仍然
-- 成立的结论，供 Agent 自然地“记得”。memory_key 保证重复运行任务不会制造
-- 重复记忆；evidence 保留计数和阈值，方便调参与排查。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS long_term_memories (
    id                BIGSERIAL PRIMARY KEY,
    memory_key        TEXT NOT NULL UNIQUE,
    memory_type       VARCHAR(64) NOT NULL,
                        -- artist_affinity | genre_affinity | avoid_track |
                        -- mood_genre_affinity | explicit_preference
    subject           TEXT NOT NULL,
    memory_text       TEXT NOT NULL,
    polarity          SMALLINT NOT NULL DEFAULT 1 CHECK (polarity IN (-1, 1)),
    confidence        REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    source            VARCHAR(32) NOT NULL,
                        -- behavioral_digest | explicit_statement
    evidence          JSONB NOT NULL DEFAULT '{}'::jsonb,
    first_observed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_observed_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    active            BOOLEAN NOT NULL DEFAULT TRUE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_long_term_memories_active
    ON long_term_memories (active, polarity DESC, confidence DESC, updated_at DESC);

-- 每日任务的幂等 / 失败重试记录。单用户项目仍保留此表，避免多进程部署时重复归纳。
CREATE TABLE IF NOT EXISTS long_term_memory_runs (
    run_date          DATE PRIMARY KEY,
    status            VARCHAR(16) NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    started_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at      TIMESTAMPTZ,
    candidate_count   INTEGER NOT NULL DEFAULT 0,
    error             TEXT
);

-- ---------------------------------------------------------------------------
-- artists：艺人 + Spotify genres（Phase 4.3 Step 0）
--
-- 用途：
--   - 中期画像 top_genres 聚合（src/services/memory/recent_summary.py）
--   - 未来 Phase 3 LLM 打标 / 聚类的输入特征之一
--
-- 数据来源：Spotify GET /v1/artists?ids=...（批量 50/次）。
-- 初始填充由 scripts/fetch_artist_genres.py 一次性跑完存量 ~800 个 artist。
-- 未来新增 artist（recommend_like 引入新歌时）走 lazy fetch 或 cron 补漏。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS artists (
    artist_id   VARCHAR(64) PRIMARY KEY,
    name        TEXT NOT NULL,
    genres      TEXT[] NOT NULL DEFAULT '{}',
    popularity  INTEGER,
    fetched_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 给 top_genres 聚合用：GIN 索引让 unnest(genres) GROUP BY 不全表扫
CREATE INDEX IF NOT EXISTS idx_artists_genres_gin
    ON artists USING GIN (genres);

-- ---------------------------------------------------------------------------
-- track_clusters：每首歌的聚类归属 + UMAP 2D 坐标（Phase 3）
--
-- 设计要点（详见 docs/phase3_workflow.md）：
--   - 聚类对象 = 曲库内（in_liked_songs=TRUE）且有 CLAP embedding 的歌
--   - umap_x/y 是单次 UMAP 512→2D 的坐标，聚类直接在该 2D 上做 KMeans
--     —— 簇 = 地图上的连通色块，可视化与聚类一致
--   - clustering_version 让重跑（换参数/锚词）不覆盖旧结果，前端查最新版本
--     主键含 version → 同一首歌可并存多版本结果，便于回滚对比
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS track_clusters (
    track_id           VARCHAR(64) NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    cluster_id         INTEGER NOT NULL,
    umap_x             REAL NOT NULL,
    umap_y             REAL NOT NULL,
    clustering_version VARCHAR(32) NOT NULL DEFAULT 'v1',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (track_id, clustering_version)
);

-- 按簇查（地图渲染 / cluster_distribution 聚合）
CREATE INDEX IF NOT EXISTS idx_track_clusters_cluster
    ON track_clusters (clustering_version, cluster_id);

-- ---------------------------------------------------------------------------
-- clusters：簇元数据（LLM 命名 + 大小 + 簇心坐标）
--
--   - name / description 由 name_clusters.py 用 LLM 回填（建簇时先留空）
--   - centroid_x/y 是簇内成员 umap 坐标均值，给地图标注簇名定位用
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id         INTEGER NOT NULL,
    clustering_version VARCHAR(32) NOT NULL DEFAULT 'v1',
    name               TEXT,                                  -- LLM 中文簇名（回填）
    description        TEXT,                                  -- 一句话描述（回填）
    size               INTEGER NOT NULL,
    centroid_x         REAL NOT NULL,
    centroid_y         REAL NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (cluster_id, clustering_version)
);

-- ---------------------------------------------------------------------------
-- lastfm_similar_cache：last.fm 协同过滤(CF)相似查询结果缓存（deep_discover 用）
--
-- 设计要点（详见 docs/external_rec_cf.md §5）：
--   - last.fm 的 track.getsimilar / artist.getsimilar / artist.gettoptracks 结果稳定，
--     缓存可让重复触发秒级返回、省 API 配额（官方 ~5 req/s）。
--   - 主键用归一化后的查询键（method + 归一化 artist + 归一化 title），大小写/feat 等
--     差异命中同一行。artist 方法的 q_title 存 ''（空串，非 NULL，保证主键可比）。
--   - payload 存结果数组（[{artist,title,match}] 或 [{name,match}]）的 JSONB。
--   - 读取时按 fetched_at 做 TTL 过滤（默认 30 天，见 lastfm.py CACHE_TTL_DAYS）。
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS lastfm_similar_cache (
    method      VARCHAR(32) NOT NULL,   -- 'track.getsimilar' | 'artist.getsimilar' | 'artist.gettoptracks'
    q_artist    TEXT NOT NULL,          -- 归一化后的查询 artist
    q_title     TEXT NOT NULL DEFAULT '',  -- 归一化后的查询 title（artist 方法为 ''）
    payload     JSONB NOT NULL,         -- 结果数组
    fetched_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (method, q_artist, q_title)
);
