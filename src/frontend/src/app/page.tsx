"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { PaperBackground } from "@/components/PaperBackground";
import { DashedDivider } from "@/components/DashedDivider";
import { ClockPanel } from "@/components/clock-panel";
import { PerceptionGauges, type Gauge } from "@/components/perception-gauges";
import { AgentTraceStrip } from "@/components/agent-trace-strip";
import { Player } from "@/components/player";
import { ConversationHistory } from "@/components/conversation-history";
import { Console, type ReasoningStep } from "@/components/console";
import { RecommendSourceToggle } from "@/components/recommend-source-toggle";
import { ContinuousPlayToggle } from "@/components/continuous-play-toggle";
import { ConfirmDialog } from "@/components/confirm-dialog";
import { TickerTape } from "@/components/ticker-tape";
import { Queue, DEMO_QUEUE, type QueueTrack } from "@/components/queue";
import { Titlebar } from "@/components/titlebar";
import { Footer } from "@/components/footer";
import { ActivityDrawer } from "@/components/activity-drawer";
import { MapOverlay } from "@/components/map-overlay";
import { MiniPlayer } from "@/components/mini-player";
import { DrawerProvider } from "@/contexts/drawer-context";
import { MapViewProvider } from "@/contexts/map-context";
import { MiniModeProvider, useMiniMode } from "@/contexts/mini-mode-context";
import { useDjChat } from "@/hooks/useDjChat";
import type { CandidateProvenance } from "@/hooks/useDjChat";
import { useSpotifyPlayer } from "@/hooks/useSpotifyPlayer";
import { useAutoContinue } from "@/hooks/useAutoContinue";
import { isTauriWindow, type Candidate, type PerceptionAxes } from "@/lib/api";
import { playTrack, playAll } from "@/lib/playback-client";
import { fetchIsLiked, likeTrack, unlikeTrack } from "@/lib/library-client";

// 频道/信号是电台隐喻的装饰元素，保留常量；时间/日期走真实本地时钟。
const RADIO_META = {
  channel: "88.3",
  signal: 100,
};

// CLAP 派生的 4 个感知轴 — 替换被砍的 Spotify audio_features。
// 数值由 CLAP text encoder 把 query 投影到锚词定义的轴上得到，0-1 归一化。
// Phase 6.3 接 SSE 后会从 /api/perception/query 拿真实数据。
const FAKE_GAUGES: Gauge[] = [
  { name: "WARMTH",     valueLabel: "0.91", fillPercent: 91 },
  { name: "DENSITY",    valueLabel: "0.35", fillPercent: 35 },
  { name: "TENSION",    valueLabel: "0.31", fillPercent: 31 },
  { name: "BRIGHTNESS", valueLabel: "0.19", fillPercent: 19 },
];

const FAKE_REASONING: ReasoningStep[] = [
  { key: "user_signal",  value: '"how\'s tonight?" + idle 14m',    tag: "INPUT" },
  { key: "mood_infer",   value: "melancholy (0.91) · low valence", tag: "LLM"   },
  { key: "vector_query", value: "pgvector · k=847 · cos≥0.74",     tag: "RAG"   },
  { key: "policy",       value: "hold BPM 85–92 · descend valence", tag: "PLAN" },
];

export default function Page() {
  return (
    <MiniModeProvider>
      <MapViewProvider>
        <DrawerProvider>
          <AppShell />
        </DrawerProvider>
      </MapViewProvider>
    </MiniModeProvider>
  );
}

function AppShell() {
  // 全部 6.3.2/3/4 接线点。
  const chat = useDjChat();
  const clock = useLocalClock();
  // 连续播放（电台模式）开关：常驻 + 持久，默认开。见 docs/autocontinue_playback.md。
  const [continuousPlay, setContinuousPlay] = useContinuousPlay();
  // 自动续播产出的当前批次（替换 chat.candidates 接管 Queue 显示；null = 没在续播）。
  const [latestAutoBatch, setAutoBatch] = useState<{
    candidates: Candidate[];
    source: "library" | "discover";
    previousChatCandidates: Candidate[];
  } | null>(null);
  const autoBatch = latestAutoBatch?.previousChatCandidates === chat.candidates
    ? latestAutoBatch
    : null;

  // 自动续播：放完一批 → 按 recommend_source 续上一批。source 跟随推荐来源档位。
  const auto = useAutoContinue({
    enabled: continuousPlay,
    source: chat.recommendSource,
    onBatchReady: (candidates) => setAutoBatch({
      candidates,
      source: chat.recommendSource,
      previousChatCandidates: chat.candidates,
    }),
  });
  // Phase 6.4 Round 1: Spotify Web Playback SDK 接入。负责把 MoodDJ 注册为
  // Spotify Connect device + 提供 Player UI 的实时状态 + 按钮 handler。
  // 续播回调：最后一首播放时预取下一批，放完时接续播放。
  const player = useSpotifyPlayer({
    onLastTrack: auto.prefetch,
    onQueueEnd: auto.playNext,
  });
  const like = useTrackLike(player.trackId, player.playInstanceId, player.playStartedAt);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const isStreaming = chat.status === "streaming";
  const elapsedLabel = useElapsedTime(isStreaming);

  // 推荐请求产出新候选后自动起播（替代手点 PLAY ALL）。任何产候选的工具
  // （search_by_vibe / discover_by_vibe / recommend_* / list_by_artist / pick_random）
  // 都会更新 chat.candidates → 自动 play-all。用 track_id 签名去重，每批只起播一次。
  // 续播（autoBatch）由 useAutoContinue 自己起播，这里只管 chat 候选。
  const autoPlayedSigRef = useRef<string | null>(null);
  useEffect(() => {
    if (autoBatch) return;
    // MoodDJ 成为 active 设备（transfer 成功）前别起播——否则会打到非 active 设备
    // no_active_device 失败。isActive 变 true 后此 effect 会再跑一次，那时再起播。
    if (!player.isActive) return;
    const cands = chat.candidates;
    if (cands.length === 0) return;
    const prov = chat.candidateProvenance;
    const sig = candidateSignature(cands, prov);
    if (sig === autoPlayedSigRef.current) return;
    autoPlayedSigRef.current = sig;
    void playAll({
      trackIds: cands.map((c) => c.track_id),
      deviceId: player.deviceId ?? undefined,
      source: prov ? PROVENANCE_SOURCE[prov.toolName] : "queue",
      vibeQuery: prov?.vibeQuery ?? null,
      contextId: prov?.contextId,
    }).catch((e) => {
      setPlaybackError(e instanceof Error ? e.message : "Could not start the Spotify queue.");
    });
  }, [chat.candidates, chat.candidateProvenance, autoBatch, player.isActive, player.deviceId]);

  async function playOnThisDevice(play: (deviceId?: string) => Promise<unknown>) {
    setPlaybackError(null);
    let deviceId: string | undefined;
    if (!isTauriWindow()) {
      if (!player.isReady || !player.deviceId) {
        setPlaybackError("Connect Spotify in the player before choosing a track.");
        return;
      }
      if (!player.isActive && chat.candidates.length > 0) {
        autoPlayedSigRef.current = candidateSignature(chat.candidates, chat.candidateProvenance);
      }
      if (!(await player.activateHere())) return;
      deviceId = player.deviceId;
    }
    try {
      await play(deviceId);
    } catch (error) {
      setPlaybackError(error instanceof Error ? error.message : "Spotify could not start playback.");
    }
  }

  const playerAction = player.authorizationUrl ? (
    <a className="player-action" href={player.authorizationUrl}>Connect Spotify</a>
  ) : player.isReady && (!player.isActive || player.needsGesture) ? (
    <button type="button" className="player-action" disabled={player.isActivating} onClick={() => {
      setPlaybackError(null);
      void player.activateHere();
    }}>
      {player.isActivating ? "Connecting…" : player.needsGesture ? "Resume audio" : "Play on this device"}
    </button>
  ) : !player.isReady && player.lastError && !player.authorizationRequired ? (
    <button type="button" className="player-action" onClick={player.retry}>Retry Spotify</button>
  ) : undefined;
  const playerStatus = player.lastError ?? playbackError ?? (
    player.authorizationRequired && !player.authorizationUrl
      ? "Authorize Spotify on the host, then reload this page."
      : player.isActive && !player.trackId ? "Ask DJ for a track or pick one from the queue."
        : undefined
  );

  const consoleSpeech = deriveConsoleSpeech(chat);
  const consoleStatus: "idle" | "thinking" | "active" = isStreaming
    ? chat.currentSpeech
      ? "active"
      : "thinking"
    : "idle";
  const threadHandle = chat.threadId ? chat.threadId.slice(-4) : "----";

  // 6.3.4: 真实候选 → QueueTrack[]，没候选 fallback DEMO_QUEUE。
  // 自动续播批次（autoBatch）优先于 chat.candidates 接管 Queue。
  const activeCandidates = autoBatch ? autoBatch.candidates : chat.candidates;
  const queueTracks: QueueTrack[] =
    activeCandidates.length > 0
      ? activeCandidates.map(candidateToQueueTrack)
      : DEMO_QUEUE;

  // 6.3.4: PerceptionGauges 接 currentVibe；没数据 fallback fake
  const gauges = chat.currentVibe ? vibeToGauges(chat.currentVibe) : FAKE_GAUGES;
  const vibeMood = chat.currentVibe
    ? deriveVibeLabel(chat.currentVibe)
    : "WARM · SPARSE · MELANCHOLIC";
  // confidence 用 top-1 候选的余弦相似度（如果有），否则 fallback
  const vibeConfidence =
    chat.candidates.length > 0 ? chat.candidates[0].similarity : 0.74;

  const vibeLabelForQueue = chat.currentVibe
    ? deriveVibeLabel(chat.currentVibe).toLowerCase()
    : "late-night warm sparse";

  // Phase 6.6 迷你播放器：单窗口变形（见 contexts/mini-mode-context.tsx）。
  // active 时主窗口缩成置顶迷你窗，只渲染 MiniPlayer —— 与主面板共享同一份
  // player/chat/like 状态，无需跨窗口同步。
  const mini = useMiniMode();
  if (mini.active) {
    const miniArtist = player.album
      ? `${player.artistName} · ${player.album}`
      : player.artistName || (player.isReady ? "no track" : "");
    return (
      <main className="min-h-screen">
        <MiniPlayer
          trackTitle={
            player.trackName || (player.isReady ? "—" : "Waiting for SDK…")
          }
          artist={miniArtist}
          coverArt={player.coverArtUrl || undefined}
          positionMs={player.positionMs}
          durationMs={player.durationMs}
          isPlaying={!player.paused}
          isLiked={like.isLiked}
          onToggle={player.togglePlay}
          onNext={player.nextTrack}
          onLike={like.toggle}
          onSendDj={(text) => void chat.sendMessage(text, activeCandidates)}
          onExpand={mini.exit}
        />
      </main>
    );
  }

  return (
    <main className="min-h-screen">
      <PaperBackground className="flex min-h-screen w-full flex-col">
        <Titlebar isOnAir />
        <>
      <div className="main">
        <AgentTraceStrip steps={chat.agentTrace} elapsed={elapsedLabel} />

        <div className="radio-panel relative grid grid-cols-[1.4fr_1fr] border border-rule bg-[rgba(42,31,21,0.04)]">
          <ClockPanel
            time={clock.time}
            date={clock.date}
            channel={RADIO_META.channel}
            signal={RADIO_META.signal}
          />
          <PerceptionGauges
            gauges={gauges}
            mood={vibeMood}
            confidence={vibeConfidence}
          />
          <DashedDivider
            orientation="vertical"
            className="radio-divider pointer-events-none absolute top-0 bottom-0 left-[58%]"
          />
        </div>

        <Player
          trackTitle={player.trackName || "Spotify"}
          artist={player.artistName || (!player.isReady && !player.lastError && !player.authorizationRequired ? "Connecting…" : "")}
          album={player.album || undefined}
          coverArt={player.coverArtUrl || undefined}
          currentTime={Math.floor(player.positionMs / 1000)}
          duration={Math.floor(player.durationMs / 1000)}
          isPlaying={!player.paused}
          isLiked={like.isLiked}
          status={playerStatus}
          action={playerAction}
          onPrevious={player.isActive && player.trackId ? player.previousTrack : undefined}
          onPlayPause={player.isActive && player.trackId ? player.togglePlay : undefined}
          onNext={player.isActive && player.trackId ? player.nextTrack : undefined}
          onLike={player.trackId ? like.toggle : undefined}
        />

        <ConversationHistory messages={chat.messages} />

        <Console
          threadHandle={threadHandle}
          stack={["GPT-5.4-mini", "LangGraph", "CLAP-music"]}
          speech={consoleSpeech}
          reasoning={FAKE_REASONING}
          status={consoleStatus}
          disabled={isStreaming}
          onSubmit={(text) => void chat.sendMessage(text, activeCandidates)}
          onDeepDiscover={(vibe) => {
            // 深度推荐（杀手锏）：输入框内容当 vibe（可空→随机）。同样清续播批次让位。
            setAutoBatch(null);
            void chat.deepDiscover({ vibe: vibe || undefined });
          }}
          actions={
            <div className="dj-modes flex shrink-0 items-stretch gap-1.5">
              <RecommendSourceToggle
                value={chat.recommendSource}
                onChange={chat.setRecommendSource}
                disabled={isStreaming}
              />
              <ContinuousPlayToggle
                value={continuousPlay}
                onChange={setContinuousPlay}
              />
            </div>
          }
        />

        <Footer
          version="MOODJ v0.4"
          runtime="LANGGRAPH RUNTIME"
          storage="pgvector@5432"
          seal="◆ EST. 2026 · UPPSALA"
        />
      </div>

      <ActivityDrawer>
        {/* Queue 框优先（用户每天看的），Agent feed 折叠在下方 */}
        <Queue
          tracks={queueTracks}
          vibeLabel={vibeLabelForQueue}
          nowPlayingId={player.trackId}
          onTrackClick={(t) => {
            // 把候选来源传给后端用于 play_history 归因。autoBatch 在播时归因到续播来源；
            // 否则用 useDjChat 的 candidateProvenance（DEMO_QUEUE 时退化为 'queue'）。
            const prov = chat.candidateProvenance;
            void playOnThisDevice((deviceId) => playTrack({
              trackId: t.id,
              deviceId,
              source: autoBatch
                ? AUTO_PROVENANCE[autoBatch.source]
                : prov
                  ? PROVENANCE_SOURCE[prov.toolName]
                  : "queue",
              vibeQuery: autoBatch ? "auto-continue" : prov?.vibeQuery ?? null,
              contextId: autoBatch ? undefined : prov?.contextId,
            }));
          }}
          onPlayAll={() => {
            // 整条 queue 排上播放。归因沿用当前候选来源（同 onTrackClick）。
            const prov = chat.candidateProvenance;
            void playOnThisDevice((deviceId) => playAll({
              trackIds: queueTracks.map((t) => t.id),
              deviceId,
              source: autoBatch
                ? AUTO_PROVENANCE[autoBatch.source]
                : prov
                  ? PROVENANCE_SOURCE[prov.toolName]
                  : "queue",
              vibeQuery: autoBatch ? "auto-continue" : prov?.vibeQuery ?? null,
              contextId: autoBatch ? undefined : prov?.contextId,
            }));
          }}
        />
        <TickerTape events={chat.ticker} isLive={isStreaming} />
      </ActivityDrawer>

      <ConfirmDialog
        open={chat.pendingInterrupt !== null}
        summary={chat.pendingInterrupt?.summary ?? ""}
        confirmLabel="确认删除"
        cancelLabel="取消"
        onConfirm={() => void chat.resume(true)}
        onCancel={() => void chat.resume(false, "用户取消")}
      />

      {/* Phase 6.5 歌单地图全窗视图（titlebar ◴ MAP 切换）。
          nowPlayingId 接 SDK 当前播放歌 → 地图上 ember 高亮。
          onDeepDiscover：地图"选种子"篮子 → 深度推荐曲库外相似歌。 */}
      <MapOverlay
        nowPlayingId={player.trackId}
        onPlayTrack={(trackId) => void playOnThisDevice((deviceId) => playTrack({ trackId, deviceId, source: "on_demand" }))}
        onDeepDiscover={(seedTrackIds) => {
          setAutoBatch(null);
          void chat.deepDiscover({ seedTrackIds });
        }}
      />
        </>
      </PaperBackground>
    </main>
  );
}

function candidateSignature(candidates: Candidate[], provenance: CandidateProvenance | null) {
  return `${provenance?.contextId ?? ""}:${candidates.map((candidate) => candidate.track_id).join(",")}`;
}

// 自动续播来源 → play_history.source。库内随机 = liked_songs，画像推荐 = recommendation。
const AUTO_PROVENANCE: Record<
  "library" | "discover",
  "liked_songs" | "recommendation"
> = {
  library: "liked_songs",
  discover: "recommendation",
};

// 候选来源工具 → play_history.source。点 Queue 时按当前候选是哪个工具产出的归因。
const PROVENANCE_SOURCE: Record<
  CandidateProvenance["toolName"],
  "recommendation" | "liked_songs" | "on_demand"
> = {
  recommend_like: "recommendation", // 曲库外推荐的新歌
  recommend_for_me: "recommendation", // 基于画像的个性化新歌（同样是曲库外推荐）
  discover_by_vibe: "recommendation", // vibe 主导的曲库外发现
  deep_discover: "recommendation", // CF 召回的曲库外新歌（杀手锏）
  search_by_vibe: "liked_songs", // CLAP 从用户老歌检索
  pick_random_from_library: "liked_songs", // 库内随机挑
  list_by_artist: "on_demand", // 用户点名某艺人，主动想听
};

// 候选 → QueueTrack。reason 统一标 "similarity" + cos 相似度（list_by_artist 候选
// 的 similarity 为 -1 → 见 candidateToQueueTrack 兜底）。
function candidateToQueueTrack(c: Candidate): QueueTrack {
  const durSec = c.duration_ms ? Math.round(c.duration_ms / 1000) : 0;
  return {
    id: c.track_id,
    title: c.name,
    artist: c.artist,
    durationSeconds: durSec,
    // similarity < 0 表示无相似度（list_by_artist 的艺人热门曲），标 same_artist
    reason:
      c.similarity >= 0
        ? { type: "similarity", label: `cos ${c.similarity.toFixed(2)}` }
        : { type: "same_artist", label: "top track" },
  };
}

// 4 轴投影 → Gauge[]。fillPercent 直接用 axis*100（轴已经是 0-1 归一化）。
function vibeToGauges(v: PerceptionAxes): Gauge[] {
  return [
    { name: "WARMTH",     valueLabel: v.warmth.toFixed(2),     fillPercent: clampPct(v.warmth) },
    { name: "DENSITY",    valueLabel: v.density.toFixed(2),    fillPercent: clampPct(v.density) },
    { name: "TENSION",    valueLabel: v.tension.toFixed(2),    fillPercent: clampPct(v.tension) },
    { name: "BRIGHTNESS", valueLabel: v.brightness.toFixed(2), fillPercent: clampPct(v.brightness) },
  ];
}

function clampPct(x: number): number {
  return Math.max(0, Math.min(100, x * 100));
}

// 从 4 轴值挑 3 个最 extreme 的（离 0.5 最远），合成 "WARM · SPARSE · DARK" 标签。
// 给 CURRENT VIBE 显示。每个轴的 >0.5 端和 <0.5 端分别用不同词。
function deriveVibeLabel(v: PerceptionAxes): string {
  const axes = [
    { pos: "WARM",   neg: "COOL",   value: v.warmth },
    { pos: "DENSE",  neg: "SPARSE", value: v.density },
    { pos: "TENSE",  neg: "CALM",   value: v.tension },
    { pos: "BRIGHT", neg: "DARK",   value: v.brightness },
  ];
  axes.sort((a, b) => Math.abs(b.value - 0.5) - Math.abs(a.value - 0.5));
  return axes
    .slice(0, 3)
    .map((a) => (a.value >= 0.5 ? a.pos : a.neg))
    .join(" · ");
}

// Phase 5: 当前在播 track 的 ❤️ 状态。trackId 变化时拉一次 is-liked；
// 点击时乐观更新 + 失败回滚。后端 5 分钟缓存，多次切回同一首不会重复打 Spotify。
function useTrackLike(
  trackId: string | null,
  playInstanceId: string | null,
  playStartedAt: string | null,
): {
  isLiked: boolean;
  toggle: () => void;
} {
  const [likeState, setLikeState] = useState<{ trackId: string; liked: boolean } | null>(null);
  const isLiked = likeState?.trackId === trackId && likeState?.liked === true;
  const inFlightRef = useRef(false);

  useEffect(() => {
    if (!trackId) return;
    let cancelled = false;
    fetchIsLiked([trackId])
      .then((map) => {
        if (!cancelled) setLikeState({ trackId, liked: !!map[trackId] });
      })
      .catch((e) => {
        console.warn("[useTrackLike] fetchIsLiked 失败", e);
      });
    return () => {
      cancelled = true;
    };
  }, [trackId]);

  const toggle = () => {
    if (!trackId || inFlightRef.current) return;
    const prev = isLiked;
    const next = !prev;
    setLikeState({ trackId, liked: next });
    inFlightRef.current = true;
    const playback = { instanceId: playInstanceId, startedAt: playStartedAt };
    const promise = next ? likeTrack(trackId, playback) : unlikeTrack(trackId, playback);
    promise
      .catch((e) => {
        console.error("[useTrackLike] toggle 失败", e);
        setLikeState((current) => current?.trackId === trackId ? { trackId, liked: prev } : current);
      })
      .finally(() => {
        inFlightRef.current = false;
      });
  };

  return { isLiked, toggle };
}

// 连续播放（电台模式）开关：常驻 + 持久（localStorage），默认开启。
// 用 effect 而非 useState 惰性初始化，避免 SSR/hydration 首帧不一致（同 useDjChat 的
// recommendSource 套路）。
const CONTINUOUS_PLAY_KEY = "mooddj.continuous_play";

function useContinuousPlay(): [boolean, (next: boolean) => void] {
  const [on, setOn] = useState(true);

  useEffect(() => {
    try {
      const saved = localStorage.getItem(CONTINUOUS_PLAY_KEY);
      // eslint-disable-next-line react-hooks/set-state-in-effect -- 客户端持久化读取，SSR 安全模式
      if (saved === "0") setOn(false);
      else if (saved === "1") setOn(true);
    } catch {
      // localStorage 不可用（隐私模式等）→ 用默认值
    }
  }, []);

  const set = useCallback((next: boolean) => {
    setOn(next);
    try {
      localStorage.setItem(CONTINUOUS_PLAY_KEY, next ? "1" : "0");
    } catch {
      // 持久化失败不阻塞切换
    }
  }, []);

  return [on, set];
}

// 本地实时时钟。浏览器跑在用户电脑上，new Date() 即本地时间，无需 MCP/后端。
// 首帧 (SSR + 客户端 hydration) 用 null 占位，挂载后 useEffect 写入真实时间并每秒刷新，
// 避免服务端/客户端首帧时间不一致导致的 hydration mismatch。
function useLocalClock(): { time: string; date: Date } {
  const [now, setNow] = useState<Date | null>(null);

  useEffect(() => {
    setNow(new Date());
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);

  const d = now ?? new Date(2026, 4, 17, 21, 18);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return { time: `${hh}:${mm}`, date: d };
}

// 流式计时：streaming 时按 100ms tick 更新，停下时冻结最后一次值。
// 用 ref 存 startedAt 避免 effect 触发循环。
function useElapsedTime(running: boolean): string {
  const startedAtRef = useRef<number | null>(null);
  const [, setTick] = useState(0);
  const [frozenLabel, setFrozenLabel] = useState("t+0.00s");

  useEffect(() => {
    if (running) {
      startedAtRef.current = Date.now();
      setTick(0);
    } else if (startedAtRef.current !== null) {
      const elapsed = (Date.now() - startedAtRef.current) / 1000;
      setFrozenLabel(`t+${elapsed.toFixed(2)}s`);
      startedAtRef.current = null;
    }
  }, [running]);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setTick((t) => t + 1), 100);
    return () => clearInterval(id);
  }, [running]);

  if (running && startedAtRef.current !== null) {
    const elapsed = (Date.now() - startedAtRef.current) / 1000;
    return `t+${elapsed.toFixed(2)}s`;
  }
  return frozenLabel;
}

// Console.speech 显示优先级：
//   ① error 时显示错误提示
//   ② streaming 中已有 token → 实时打字
//   ③ idle 时显示最后一条 DJ 回复
//   ④ 都没有 → 默认欢迎语
function deriveConsoleSpeech(chat: ReturnType<typeof useDjChat>): string {
  if (chat.status === "error" && chat.error) {
    return `[ERROR] ${chat.error}`;
  }
  if (chat.status === "streaming" && chat.currentSpeech) {
    return chat.currentSpeech;
  }
  // 深度推荐进行中（还没开始吐 DJ 台词）→ 显示分阶段进度
  if (chat.status === "streaming" && chat.deepProgress) {
    return `深度推荐 · ${chat.deepProgress.detail || chat.deepProgress.stage}…`;
  }
  const lastAssistant = [...chat.messages]
    .reverse()
    .find((m) => m.role === "assistant");
  if (lastAssistant) return lastAssistant.content;
  return "Hey. Tell me what you're feeling tonight.";
}
