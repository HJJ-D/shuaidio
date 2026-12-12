"use client";

// Spotify Web Playback SDK 集成 (Phase 6.4 Round 1 + Round 2)。
//
// 职责：
//   1. 等 window.onSpotifyWebPlaybackSDKReady → 构造 Spotify.Player
//   2. token 由 getOAuthToken 回调拉 /api/auth/spotify-token（后端 spotipy 管刷新）
//   3. Tauri ready 后自动 transfer；浏览器在用户点按后选中播放设备
//   4. 订阅 player_state_changed，把 SDK state 映射到 React state
//   5. 暴露 togglePlay / nextTrack / previousTrack / seek 给 UI 直接调
//   6. **Round 2**：检测 trackId 切换 / 自然结束 → POST /api/events/play
//      作为 play_history 的唯一 writer（详见 docs/recommend_workflow.md §3.5）

import { useEffect, useRef, useState } from "react";

import { API_BASE, isTauriWindow } from "@/lib/api";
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
  playInstanceId: string | null;
  playStartedAt: string | null;
  trackName: string;
  artistName: string;
  album: string;
  coverArtUrl: string | null;
  // 上一次 error（比如 premium_required / device 离线），UI 可用来 toast
  lastError: string | null;
  authorizationRequired: boolean;
  authorizationUrl: string | null;
  needsGesture: boolean;
  isActivating: boolean;
};

const EMPTY_STATE: SpotifyPlaybackState = {
  isReady: false,
  isActive: false,
  deviceId: null,
  paused: true,
  positionMs: 0,
  durationMs: 0,
  trackId: null,
  playInstanceId: null,
  playStartedAt: null,
  trackName: "",
  artistName: "",
  album: "",
  coverArtUrl: null,
  lastError: null,
  authorizationRequired: false,
  authorizationUrl: null,
  needsGesture: false,
  isActivating: false,
};

export type SpotifyPlayerControls = {
  togglePlay: () => void;
  nextTrack: () => void;
  previousTrack: () => void;
  seek: (ms: number) => void;
  activateHere: () => Promise<boolean>;
  retry: () => void;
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
  playInstanceId: string;
  skipRequestedAt?: number;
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
  const [connection, setConnection] = useState(0);
  const playerRef = useRef<Spotify.Player | null>(null);
  const activationRef = useRef<Promise<boolean> | null>(null);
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
    const desktop = isTauriWindow();
    const controller = new AbortController();

    if (!desktop && !window.isSecureContext) {
      const id = window.setTimeout(() => {
        setState((s) => ({ ...s, lastError: "Open the Tailscale HTTPS address to use Spotify playback." }));
      }, 0);
      return () => clearTimeout(id);
    }

    const timeout = window.setTimeout(() => {
      setState((s) => s.isReady || s.lastError || s.authorizationRequired
        ? s
        : { ...s, lastError: "Spotify player did not connect. Check your network and retry." });
    }, 15000);

    const reportTokenError = (error: unknown) => {
      if (disposed) return;
      if (error instanceof SpotifyAuthorizationRequired) {
        setState((s) => ({
          ...s,
          isReady: false,
          isActive: false,
          paused: true,
          authorizationRequired: true,
          authorizationUrl: error.connectUrl,
          lastError: new URLSearchParams(window.location.search).get("spotify") === "failed"
            ? "Spotify authorization failed. Check the registered callback URL and try again."
            : null,
        }));
      } else {
        setState((s) => ({ ...s, lastError: "Could not reach Spotify authorization. Check the server and retry." }));
      }
    };

    const init = () => {
      if (disposed || playerRef.current || !window.Spotify) return;

      const player = new window.Spotify.Player({
        name: desktop ? SDK_DEVICE_NAME : "MoodDJ Web",
        getOAuthToken: (cb) => {
          fetchToken(controller.signal)
            .then((token) => { if (!disposed) cb(token); })
            .catch(reportTokenError);
        },
        volume: 0.7,
      });

      // ---- listeners ----
      player.addListener("ready", async ({ device_id }) => {
        if (disposed) return;
        clearTimeout(timeout);
        setState((s) => ({ ...s, isReady: true, deviceId: device_id, lastError: null }));
        if (!desktop) return;
        // Browser sessions wait for a tap before selecting their Connect device.
        try {
          await transferPlayback(device_id, controller.signal);
          if (!disposed) setState((s) => s.deviceId === device_id && s.isReady ? { ...s, isActive: true } : s);
        } catch {
          if (!disposed) setState((s) => ({ ...s, lastError: "Could not select the Spotify player. Try again." }));
        }
      });

      player.addListener("not_ready", ({ device_id }) => {
        if (disposed) return;
        setState((s) =>
          s.deviceId === device_id ? {
            ...EMPTY_STATE,
            lastError: "Spotify player went offline. Reconnect to continue.",
          } : s,
        );
      });

      player.addListener("autoplay_failed", () => {
        if (!disposed) setState((s) => ({ ...s, needsGesture: true }));
      });

      player.addListener("player_state_changed", (st) => {
        if (disposed) return;
        if (!st) {
          setState((s) => s.trackId ? { ...EMPTY_STATE, isReady: s.isReady, deviceId: s.deviceId } : s);
          return;
        }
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
          if (newTrackId && (newTrackId !== trace.trackId || (trace.finalized && !st.paused))) {
            // A. trackId 变化 → finalize 上一首（用 peakPosition，不受末尾归零影响）
            if (!trace.finalized) {
              void postPlayEvent({
                trackId: trace.trackId,
                startedAt: trace.startedAt,
                playedMs: playedMsForFinalize(trace),
                durationMs: trace.durationMs > 0 ? trace.durationMs : null,
                playInstanceId: trace.playInstanceId,
                endReason: trace.skipRequestedAt && Date.now() - trace.skipRequestedAt < 5000
                  ? "skip"
                  : "track_changed",
              });
            }
            // 重置 trace 为新歌
            traceRef.current = {
              trackId: newTrackId,
              playInstanceId: crypto.randomUUID(),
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
                playInstanceId: trace.playInstanceId,
                endReason: "ended",
              });
              trace.finalized = true;
            }
            naturalEndDetected = isNaturalEnd;
          }
        } else if (newTrackId) {
          // 第一次出现 — 没有 trace，初始化即可
          traceRef.current = {
            trackId: newTrackId,
            playInstanceId: crypto.randomUUID(),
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

        const playback = newTrackId ? traceRef.current : null;
        // ---- UI state ----
        setState((s) => ({
          ...s,
          isActive: true,
          paused: st.paused,
          positionMs: st.position,
          durationMs: newDuration,
          trackId: newTrackId,
          playInstanceId: playback?.playInstanceId ?? null,
          playStartedAt: playback?.startedAt.toISOString() ?? null,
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
          if (!disposed) setState((s) => ({
            ...s,
            lastError: s.authorizationRequired ? s.lastError : message,
          }));
        });
      });

      playerRef.current = player;
      void player.connect().catch(() => {
        if (!disposed) setState((s) => s.authorizationRequired
          ? s
          : { ...s, lastError: s.lastError ?? "Spotify connection failed." });
      });
    };

    if (window.Spotify) {
      init();
    } else {
      window.onSpotifyWebPlaybackSDKReady = init;
    }

    return () => {
      disposed = true;
      controller.abort();
      clearTimeout(timeout);
      if (window.onSpotifyWebPlaybackSDKReady === init) {
        delete window.onSpotifyWebPlaybackSDKReady;
      }
      // 关闭 / hot-reload 前 finalize 当前在播的歌（用 beacon 即使页面正在卸载也能发出）
      const trace = traceRef.current;
      if (trace && !trace.finalized) {
        try {
          const payload = JSON.stringify({
            track_id: trace.trackId,
            started_at: trace.startedAt.toISOString(),
            played_ms: playedMsForFinalize(trace),
            duration_ms: trace.durationMs > 0 ? trace.durationMs : null,
            play_instance_id: trace.playInstanceId,
            end_reason: "closed",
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
  }, [connection]);

  const activateHere = async (): Promise<boolean> => {
    const player = playerRef.current;
    const { deviceId, isReady, isActive, needsGesture } = state;
    if (!player || !deviceId || !isReady) return false;
    if (activationRef.current) return activationRef.current;
    if (isActive && !needsGesture) return true;

    // Safari requires activateElement to run on the original click stack.
    setState((s) => ({ ...s, isActivating: true, needsGesture: false, lastError: null }));
    const pending = (async () => {
      try {
        await player.activateElement();
        if (playerRef.current !== player) return false;
        if (!isActive) await transferPlayback(deviceId);
        else if (needsGesture) await player.resume();
        if (playerRef.current !== player) return false;
        setState((s) => s.deviceId === deviceId && s.isReady ? { ...s, isActive: true } : s);
        return true;
      } catch {
        if (playerRef.current === player) setState((s) => ({
          ...s,
          needsGesture,
          lastError: "Could not start Spotify on this device. Tap to retry.",
        }));
        return false;
      }
    })().finally(() => {
      if (activationRef.current === pending) activationRef.current = null;
      if (playerRef.current === player) setState((s) => ({ ...s, isActivating: false }));
    });
    activationRef.current = pending;
    return pending;
  };

  return {
    ...state,
    activateHere,
    retry: () => {
      setState(EMPTY_STATE);
      setConnection((value) => value + 1);
    },
    togglePlay: () => {
      if (!state.isActive || state.needsGesture) {
        void activateHere();
      } else {
        const player = playerRef.current;
        if (!player) return;
        const action = state.paused ? player.activateElement().then(() => player.resume()) : player.pause();
        void action.catch(() => setState((s) => ({ ...s, lastError: "Spotify could not change playback. Try again." })));
      }
    },
    nextTrack: () => {
      const trace = traceRef.current;
      const player = playerRef.current;
      if (!player) return;
      if (trace) trace.skipRequestedAt = Date.now();
      void player.nextTrack().catch(() => {
        if (trace) trace.skipRequestedAt = undefined;
      });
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
class SpotifyAuthorizationRequired extends Error {
  constructor(readonly connectUrl: string | null) {
    super("Spotify authorization required");
  }
}

async function fetchToken(signal?: AbortSignal): Promise<string> {
  const r = await fetch(`${API_BASE}/api/auth/spotify-token`, { signal, cache: "no-store" });
  if (r.status === 401) {
    const { detail } = await r.json() as { detail?: { connect_url?: string } };
    throw new SpotifyAuthorizationRequired(detail?.connect_url ?? null);
  }
  if (!r.ok) throw new Error(`/api/auth/spotify-token ${r.status}`);
  const data = (await r.json()) as { access_token: string };
  return data.access_token;
}

async function transferPlayback(deviceId: string, signal?: AbortSignal): Promise<void> {
  // Spotify 的 transfer playback 是直接打 Spotify Web API，需要用同一个 token
  const token = await fetchToken(signal);
  const attempts = 5;
  // SDK 刚发 ready 时，device_id 往往还没在 Spotify 后端注册好 → 立刻 transfer 会 404
  // （"Device not found"）。这是已知时序竞态，退避重试几次直到设备可见即可。
  for (let i = 0; i < attempts; i++) {
    const resp = await fetch("https://api.spotify.com/v1/me/player", {
      method: "PUT",
      signal,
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
