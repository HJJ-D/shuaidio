// 前端 UI 直触播放（不走 agent）— 用于 Queue 点击、Player 按钮等。
//
// 调后端 /api/playback/* 端点，让后端写 play_history 并维护 _now_playing meta。
// Player 的 ▶⏸⏭ 按钮可以选择直接调 SDK（更快）还是走后端（确保写历史）。

import { API_BASE, type Candidate } from "./api";

export type PlayTrackOpts = {
  trackId: string;
  deviceId?: string;
  /** 'recommendation' | 'liked_songs' | 'on_demand' | 'queue' | 'unknown' */
  source?: "recommendation" | "liked_songs" | "on_demand" | "queue" | "unknown";
  /** 关联引出该曲的 query，写到 play_history.vibe_query。 */
  vibeQuery?: string | null;
  contextId?: string;
};

export async function playTrack(opts: PlayTrackOpts): Promise<void> {
  const r = await fetch(`${API_BASE}/api/playback/play`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      track_id: opts.trackId,
      device_id: opts.deviceId,
      source: opts.source ?? "queue",
      vibe_query: opts.vibeQuery ?? null,
      context_id: opts.contextId,
    }),
  });
  await throwIfNotOk(r);
}

export type PlayAllOpts = {
  trackIds: string[];
  deviceId?: string;
  source?: PlayTrackOpts["source"];
  vibeQuery?: string | null;
  contextId?: string;
};

// 整条 queue 一次排上：第一首起播，其余进 Spotify 原生队列，⏭ 逐首推进。
export async function playAll(opts: PlayAllOpts): Promise<void> {
  const r = await fetch(`${API_BASE}/api/playback/play-all`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      track_ids: opts.trackIds,
      device_id: opts.deviceId,
      source: opts.source ?? "queue",
      vibe_query: opts.vibeQuery ?? null,
      context_id: opts.contextId,
    }),
  });
  await throwIfNotOk(r);
}

// 自动续播：歌单放完后按 source 拉一批新候选（不起播，调用方拿到后自己 playAll）。
// source 直接复用 recommend_source 档位：library = 随机收藏；discover = 画像推荐。
export async function fetchAutoContinue(
  source: "library" | "discover",
  signal?: AbortSignal,
): Promise<Candidate[]> {
  const r = await fetch(`${API_BASE}/api/playback/autocontinue`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source }),
    signal,
  });
  await throwIfNotOk(r);
  const data = (await r.json()) as { candidates: Candidate[] };
  return data.candidates ?? [];
}

async function throwIfNotOk(r: Response): Promise<void> {
  if (r.ok) return;
  let detail = `HTTP ${r.status}`;
  try {
    const body = await r.json();
    detail = body.detail ?? detail;
  } catch {
    // ignore parse error
  }
  throw new Error(detail);
}
