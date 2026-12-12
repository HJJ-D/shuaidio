// Phase 5 Library 客户端 —— Spotify Liked Songs 操作。
//
// 后端文档：src/api/routes/library.py
//   POST /api/library/like      → 加入 Liked Songs + 同步本地 tracks + 写 user_events
//   POST /api/library/unlike    → 从 Liked Songs 移除 + 写 user_events 'unlike'
//   GET  /api/library/is-liked  → 批量查询是否已 liked（5min 内存缓存 + Spotify contains 真相源）

import { API_BASE } from "./api";

export type LikeResult = {
  ok: boolean;
  trackId: string;
  liked: boolean;
};

type PlaybackReference = {
  instanceId: string | null;
  startedAt: string | null;
};

async function postLikeAction(
  endpoint: "like" | "unlike",
  trackId: string,
  playback?: PlaybackReference,
): Promise<LikeResult> {
  const r = await fetch(`${API_BASE}/api/library/${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      track_id: trackId,
      play_instance_id: playback?.instanceId,
      play_started_at: playback?.startedAt,
    }),
  });
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try {
      const body = await r.json();
      detail = body.detail ?? detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  const body = (await r.json()) as { ok: boolean; track_id: string; liked: boolean };
  return { ok: body.ok, trackId: body.track_id, liked: body.liked };
}

export function likeTrack(trackId: string, playback?: PlaybackReference): Promise<LikeResult> {
  return postLikeAction("like", trackId, playback);
}

export function unlikeTrack(trackId: string, playback?: PlaybackReference): Promise<LikeResult> {
  return postLikeAction("unlike", trackId, playback);
}

/**
 * 批量查询某些 track_id 是否已经在 Spotify Liked Songs 里。
 * 一次最多 200 个；后端有 5 分钟内存缓存。
 */
export async function fetchIsLiked(
  trackIds: string[],
): Promise<Record<string, boolean>> {
  const ids = trackIds.filter((t) => t && t.trim().length > 0);
  if (ids.length === 0) return {};
  const url = `${API_BASE}/api/library/is-liked?track_ids=${encodeURIComponent(ids.join(","))}`;
  const r = await fetch(url);
  if (!r.ok) {
    throw new Error(`is-liked HTTP ${r.status}`);
  }
  const body = (await r.json()) as { liked: Record<string, boolean> };
  return body.liked;
}
