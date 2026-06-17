"use client";

// Spotify Web Playback SDK 集成 (Phase 6.4 Round 1 + Round 2)。
//
// 职责：
//   1. 等 window.onSpotifyWebPlaybackSDKReady → 构造 Spotify.Player
//   2. token 由 getOAuthToken 回调拉 /api/auth/spotify-token（后端 spotipy 管刷新）
//   3. ready 后自动 transfer playback 到 MoodDJ 这个 device
//   4. 订阅 player_state_changed，把 SDK state 映射到 React state
//   5. 暴露 togglePlay / nextTrack / previousTrack / seek 给 UI 直接调
//   6. **Round 2**：检测 trackId 切换 / 自然结束 → POST /api/events/play
//      作为 play_history 的唯一 writer（详见 docs/recommend_workflow.md §3.5）

import { useEffect, useRef, useState } from "react";

import { API_BASE } from "@/lib/api";
import { postPlayEvent } from "@/lib/events-client";

const SDK_DEVICE_NAME = "MoodDJ";

export type SpotifyPlaybackState = {
  isReady: boolean;
  // MoodDJ 是否已是 Spotify 的 active 设备（transfer 成功后才为 true）。
  // 自动起播（auto play-all）要等这个为 true，否则会打到非 active 设备上失败。
  isActive: boolean;
  deviceId: string | null;
  // 当前播放状态（null = 还没接收过事件 / SDK 刚连上）
  paused: boolean;
  positionMs: number;
  durationMs: number;
  trackId: string | null;
  trackName: string;
  artistName: string;
  album: string;
  coverArtUrl: string | null;
  // 上一次 error（比如 premium_required / device 离线），UI 可用来 toast
  lastError: string | null;
};

const EMPTY_STATE: SpotifyPlaybackState = {
  isReady: false,
  isActive: false,
  deviceId: null,
  paused: true,
  positionMs: 0,
  durationMs: 0,
  trackId: null,
  trackName: "",
  artistName: "",
  album: "",
  coverArtUrl: null,
  lastError: null,
};

export type SpotifyPlayerControls = {
  togglePlay: () => void;
  nextTrack: () => void;
  previousTrack: () => void;
  seek: (ms: number) => void;
};

// 自动续播（电台模式）回调。两个时机都用 Spotify 队列是否还有下一首
// (track_window.next_tracks) 来判断"是不是最后一首"：
//   - onLastTrack：正在播最后一首（队列后面没歌了）→ 驱动后台预取下一批。
//   - onQueueEnd：最后一首自然放完且队列空 → 接续播放预取好的那批。
export type AutoContinueCallbacks = {
  onLastTrack?: () => void;
  onQueueEnd?: () => void;
};

// 当前正在播的歌的播放轨迹（每次 player_state_changed + 250ms ticker 更新）。
// 用 ref 而非 state — 不需要触发 React 重渲染，仅用于 finalize 时算 played_ms。
type PlaybackTrace = {
  trackId: string;
  durationMs: number;
  startedAt: Date;         // 第一次看到这首歌的时间（本地）
  peakPosition: number;    // 本首歌观测到的最远播放位置 (ms)，只增不减
  finalized: boolean;      // 已经 POST 过 play_history 没（防自然结束重复 POST）
};

// 自然结束判定阈值：position 跑到 duration 的 95% 且 paused=true 视为播完
const NATURAL_END_THRESHOLD = 0.95;

// finalize 时把 trace 折算成 played_ms：
//   - 曾听到 ≥95% → 记完整 durationMs（即便 SDK 在末尾把 position 归零，
//     或用户听完后才切歌，都不会被记成 0）
//   - 否则用 peakPosition（观测到的最远进度）
function playedMsForFinalize(trace: PlaybackTrace): number {
  if (
    trace.durationMs > 0 &&
    trace.peakPosition >= trace.durationMs * NATURAL_END_THRESHOLD
  ) {
    return trace.durationMs;
  }
  return Math.max(0, Math.round(trace.peakPosition));
}

export function useSpotifyPlayer(
  auto: AutoContinueCallbacks = {},
): SpotifyPlaybackState & SpotifyPlayerControls {
  const [state, setState] = useState<SpotifyPlaybackState>(EMPTY_STATE);
  const playerRef = useRef<Spotify.Player | null>(null);
  // 当前 track 的播放轨迹 — finalize 时读 peakPosition / durationMs / startedAt
  const traceRef = useRef<PlaybackTrace | null>(null);

  // 续播回调存 ref —— 让主初始化 effect 保持 [] 依赖（listener 闭包读最新回调）。
  // 在 effect 里同步（不能在 render 期间写 ref.current）。
  const onLastTrackRef = useRef(auto.onLastTrack);
  const onQueueEndRef = useRef(auto.onQueueEnd);
  useEffect(() => {
    onLastTrackRef.current = auto.onLastTrack;
    onQueueEndRef.current = auto.onQueueEnd;
  });

  // 续播触发守卫：onLastTrack 每个 trackId 只触发一次；onQueueEnd 每"放完一批"只触发一次。
  const lastTrackFiredForRef = useRef<string | null>(null);
  const queueEndFiredRef = useRef(false);

  // 内部 tick：SDK 的 player_state_changed 只在状态切换时触发，position 在播放时
  // 需要我们自己 +250ms 推进，否则进度条不会动，并且 finalize 时 peakPosition 不准。
  useEffect(() => {
    if (state.paused || !state.isReady) return;
    const id = setInterval(() => {
      setState((s) => {
        if (s.paused) return s;
        const next = Math.min(s.positionMs + 250, s.durationMs);
        // 同步 peakPosition（只增不减），让 finalize 拿到真实最远进度
        if (traceRef.current && traceRef.current.trackId === s.trackId) {
          if (next > traceRef.current.peakPosition) {
            traceRef.current.peakPosition = next;
          }
        }
        return { ...s, positionMs: next };
      });
    }, 250);
    return () => clearInterval(id);
  }, [state.paused, state.isReady]);

  // 主初始化：等 SDK ready → new Spotify.Player → connect → 监听事件
  useEffect(() => {
    let disposed = false;

    const init = () => {
      if (disposed || !window.Spotify) return;

      const player = new window.Spotify.Player({
        name: SDK_DEVICE_NAME,
        getOAuthToken: (cb) => {
          fetchToken()
            .then((tok) => cb(tok))
            .catch((e) => {
              console.error("[SpotifyPlayer] 取 token 失败", e);
              setState((s) => ({ ...s, lastError: String(e) }));
            });
        },
        volume: 0.7,
      });

      // ---- listeners ----
      player.addListener("ready", async ({ device_id }) => {
        if (disposed) return;
        setState((s) => ({ ...s, isReady: true, deviceId: device_id, lastError: null }));
        // 自动 transfer：把当前播放转到 MoodDJ window（带 404 退避重试）。
        // 成功后置 isActive=true，自动起播才放行。
        try {
          await transferPlayback(device_id);
          if (!disposed) setState((s) => ({ ...s, isActive: true }));
        } catch (e) {
          console.warn("[SpotifyPlayer] auto-transfer 失败（用户可手动切）", e);
        }
      });

      player.addListener("not_ready", ({ device_id }) => {
        if (disposed) return;
        setState((s) =>
          s.deviceId === device_id ? { ...s, isReady: false, isActive: false } : s,
        );
      });

      player.addListener("player_state_changed", (st) => {
        if (disposed || !st) return;
        const cur = st.track_window.current_track;
        const newTrackId = cur?.id ?? null;
        const newDuration = st.duration || cur?.duration_ms || 0;
        // Spotify 原生队列里当前歌后面还有没有歌 —— 判"是不是最后一首"。
        const hasNext = (st.track_window.next_tracks?.length ?? 0) > 0;
        // 本次状态变化是否构成"当前歌自然放完"（下方写库分支会置位）。
        let naturalEndDetected = false;

        // ---- Round 2 写库逻辑 ----
        const trace = traceRef.current;
        if (trace) {
          if (newTrackId && newTrackId !== trace.trackId) {
            // A. trackId 变化 → finalize 上一首（用 peakPosition，不受末尾归零影响）
            if (!trace.finalized) {
              void postPlayEvent({
                trackId: trace.trackId,
                startedAt: trace.startedAt,
                playedMs: playedMsForFinalize(trace),
                durationMs: trace.durationMs > 0 ? trace.durationMs : null,
              });
            }
            // 重置 trace 为新歌
            traceRef.current = {
              trackId: newTrackId,
              durationMs: newDuration,
              startedAt: new Date(),
              peakPosition: st.position,
              finalized: false,
            };
          } else if (newTrackId && newTrackId === trace.trackId) {
            // 同 trackId — 更新 peakPosition（只增不减）+ 检测自然结束。
            // 注意：歌放到底且队列为空时，SDK 会发 paused=true 且 position 归零，
            // 所以绝不能用 st.position 覆盖进度，只取更大值。
            if (st.position > trace.peakPosition) trace.peakPosition = st.position;
            trace.durationMs = newDuration || trace.durationMs;
            const isNaturalEnd =
              !trace.finalized &&
              st.paused &&
              trace.durationMs > 0 &&
              trace.peakPosition >= trace.durationMs * NATURAL_END_THRESHOLD;
            if (isNaturalEnd) {
              void postPlayEvent({
                trackId: trace.trackId,
                startedAt: trace.startedAt,
                playedMs: playedMsForFinalize(trace),
                durationMs: trace.durationMs,
              });
              trace.finalized = true;
            }
            naturalEndDetected = isNaturalEnd;
          }
        } else if (newTrackId) {
          // 第一次出现 — 没有 trace，初始化即可
          traceRef.current = {
            trackId: newTrackId,
            durationMs: newDuration,
            startedAt: new Date(),
            peakPosition: st.position,
            finalized: false,
          };
        }

        // ---- 自动续播（电台模式）触发 ----
        if (newTrackId && hasNext) {
          // 队列后面还有歌 → 不是最后一首。重置 onQueueEnd 守卫，让下一批放完能再触发。
          queueEndFiredRef.current = false;
        } else if (newTrackId && !hasNext) {
          // 正在播最后一首 → 提前预取下一批（每个 trackId 只触发一次）。
          if (lastTrackFiredForRef.current !== newTrackId) {
            lastTrackFiredForRef.current = newTrackId;
            onLastTrackRef.current?.();
          }
        }
        // 最后一首自然放完 + 队列空 → 接续播放（每"放完一批"只触发一次）。
        if (naturalEndDetected && !hasNext && !queueEndFiredRef.current) {
          queueEndFiredRef.current = true;
          onQueueEndRef.current?.();
        }

        // ---- UI state（保持现状）----
        setState((s) => ({
          ...s,
          paused: st.paused,
          positionMs: st.position,
          durationMs: newDuration,
          trackId: newTrackId,
          trackName: cur?.name ?? "",
          artistName: cur?.artists?.map((a) => a.name).join(", ") ?? "",
          album: cur?.album?.name ?? "",
          coverArtUrl: cur?.album?.images?.[0]?.url ?? null,
        }));
      });

      // Errors — log + 写 lastError
      (
        [
          "initialization_error",
          "authentication_error",
          "account_error",
          "playback_error",
        ] as const
      ).forEach((kind) => {
        player.addListener(kind, ({ message }) => {
          console.error(`[SpotifyPlayer:${kind}]`, message);
          if (!disposed) setState((s) => ({ ...s, lastError: `${kind}: ${message}` }));
        });
      });

      void player.connect();
      playerRef.current = player;
    };

    if (window.Spotify) {
      init();
    } else {
      window.onSpotifyWebPlaybackSDKReady = () => init();
    }

    return () => {
      disposed = true;
      // 关闭 / hot-reload 前 finalize 当前在播的歌（用 beacon 即使页面正在卸载也能发出）
      const trace = traceRef.current;
      if (trace && !trace.finalized) {
        try {
          const payload = JSON.stringify({
            track_id: trace.trackId,
            started_at: trace.startedAt.toISOString(),
            played_ms: playedMsForFinalize(trace),
            duration_ms: trace.durationMs > 0 ? trace.durationMs : null,
          });
          // sendBeacon 不阻塞 unload，failover fetch keepalive
          const blob = new Blob([payload], { type: "application/json" });
          if (!navigator.sendBeacon(`${API_BASE}/api/events/play`, blob)) {
            void fetch(`${API_BASE}/api/events/play`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: payload,
              keepalive: true,
            });
          }
        } catch {
          // 卸载场景，吞掉错误
        }
      }
      traceRef.current = null;
      const p = playerRef.current;
      if (p) {
        p.disconnect();
        playerRef.current = null;
      }
    };
  }, []);

  return {
    ...state,
    togglePlay: () => {
      void playerRef.current?.togglePlay();
    },
    nextTrack: () => {
      void playerRef.current?.nextTrack();
    },
    previousTrack: () => {
      void playerRef.current?.previousTrack();
    },
    seek: (ms) => {
      void playerRef.current?.seek(ms);
    },
  };
}

// ---------------------------------------------------------------------------
// Backend helpers
// ---------------------------------------------------------------------------
async function fetchToken(): Promise<string> {
  const r = await fetch(`${API_BASE}/api/auth/spotify-token`);
  if (!r.ok) throw new Error(`/api/auth/spotify-token ${r.status}`);
  const data = (await r.json()) as { access_token: string };
  return data.access_token;
}

async function transferPlayback(deviceId: string, attempts = 5): Promise<void> {
  // Spotify 的 transfer playback 是直接打 Spotify Web API，需要用同一个 token
  const token = await fetchToken();
  // SDK 刚发 ready 时，device_id 往往还没在 Spotify 后端注册好 → 立刻 transfer 会 404
  // （"Device not found"）。这是已知时序竞态，退避重试几次直到设备可见即可。
  for (let i = 0; i < attempts; i++) {
    const resp = await fetch("https://api.spotify.com/v1/me/player", {
      method: "PUT",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      // play: false → 仅转移设备所有权，不强制开始播放
      body: JSON.stringify({ device_ids: [deviceId], play: false }),
    });
    if (resp.ok || resp.status === 204) return;
    // 404 = 设备还没注册好 → 等一下重试；其他错误直接抛。
    if (resp.status === 404 && i < attempts - 1) {
      await new Promise((r) => setTimeout(r, 600));
      continue;
    }
    throw new Error(`transfer playback ${resp.status}`);
  }
}
