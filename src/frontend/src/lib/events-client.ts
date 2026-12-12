// POST /api/events/play — 前端 SDK push 播放历史。
// 详见 docs/recommend_workflow.md §3.5（Round 2 起 SDK 是唯一 writer）。

import { API_BASE } from "./api";

export type PlayEventBody = {
  trackId: string;
  startedAt: Date;
  playedMs: number;
  playInstanceId?: string;
  endReason?: "skip" | "ended" | "track_changed" | "closed";
  durationMs?: number | null;
  /** 通常前端不传，让后端从 _now_playing meta 解析 */
  source?: "recommendation" | "liked_songs" | "queue" | "unknown" | null;
  vibeQuery?: string | null;
};

export async function postPlayEvent(body: PlayEventBody): Promise<void> {
  const payload: Record<string, unknown> = {
    track_id: body.trackId,
    started_at: body.startedAt.toISOString(),
    played_ms: Math.max(0, Math.round(body.playedMs)),
    play_instance_id: body.playInstanceId,
    end_reason: body.endReason,
  };
  if (body.durationMs != null) payload.duration_ms = body.durationMs;
  if (body.source != null) payload.source = body.source;
  if (body.vibeQuery != null) payload.vibe_query = body.vibeQuery;

  const r = await fetch(`${API_BASE}/api/events/play`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    // 不抛 — 调用方是 SDK 事件处理，抛了也没人接；log 即可
    console.warn(
      `[postPlayEvent] HTTP ${r.status}`,
      await r.text().catch(() => ""),
    );
  }
}
