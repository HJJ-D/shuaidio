import type { KeyboardEvent } from "react";

export type QueueTrack = {
  id: string;
  title: string;
  artist: string;
  durationSeconds: number;
  reason: {
    // BPM 拿不到（Spotify audio_features 已废，CLAP 也不直接给 BPM），
    // 改用 same-artist / history 等可获取信号。
    type: "seed" | "similarity" | "same_artist" | "history";
    label: string;
  };
  isPlaying?: boolean;
};

export type QueueProps = {
  tracks: QueueTrack[];
  // 当前 session 的 vibe 总结 —— Phase 4.2c 接 LLM 生成（取代旧的
  // policy_name 概念，因为 agent 设计里不存在固化策略）。
  vibeLabel: string;
  // 当前在 Spotify 上正在播的 track_id；这一行会被高亮 + 显示 ▶。
  // 优先于 track.isPlaying。
  nowPlayingId?: string | null;
  // 点击一首歌时触发播放（Phase 6.4 Round 1 后续 — 替代"得跟 DJ 说话"）。
  onTrackClick?: (track: QueueTrack) => void;
  // 一次播放整条 queue（第一首起播，其余进 Spotify 原生队列）。
  onPlayAll?: () => void;
};

export function Queue({
  tracks,
  vibeLabel,
  nowPlayingId,
  onTrackClick,
  onPlayAll,
}: QueueProps) {
  return (
    <div className="queue-wrap">
      <div className="queue-head">
        <span>▤ QUEUE · {vibeLabel}</span>
        <div className="queue-head-right">
          <span>{tracks.length} TRACKS</span>
          {onPlayAll && tracks.length > 0 ? (
            <button
              type="button"
              className="play-all-btn"
              onClick={onPlayAll}
              aria-label="Play all tracks"
            >
              ▶ PLAY ALL
            </button>
          ) : null}
        </div>
      </div>
      <div className="queue-list">
        {tracks.map((track, i) => {
          const isPlaying = nowPlayingId
            ? track.id === nowPlayingId
            : !!track.isPlaying;
          const clickable = !!onTrackClick;
          // role 用 spread 走，避免 lint 拒绝 JSX 表达式作为 role 字面值。
          const clickableProps = clickable
            ? {
                role: "button" as const,
                tabIndex: 0,
                "aria-label": `Play ${track.title}`,
                onClick: () => onTrackClick(track),
                onKeyDown: (e: KeyboardEvent<HTMLDivElement>) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onTrackClick(track);
                  }
                },
              }
            : {};
          const cls =
            "qrow" +
            (isPlaying ? " playing" : "") +
            (clickable ? " clickable" : "");
          return (
            <div key={track.id} className={cls} {...clickableProps}>
              <span className="num">{String(i + 1).padStart(2, "0")}</span>
              <span className="play-ic">{isPlaying ? "▶" : ""}</span>
              <div className="title-cell">
                <span className="t-title">{track.title}</span>
                <span className="t-meta">
                  {track.artist} ·{" "}
                  <span className={chipClass(track.reason.type)}>
                    {track.reason.label}
                  </span>
                </span>
              </div>
              <span className="dur">{formatDuration(track.durationSeconds)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// seed/similarity → default ember-dim; same_artist → tan; history → olive.
function chipClass(type: QueueTrack["reason"]["type"]): string {
  if (type === "same_artist") return "reason-chip artist";
  if (type === "history") return "reason-chip hist";
  return "reason-chip";
}

function formatDuration(seconds: number): string {
  // duration 缺数据（候选还没拿到 tracks.duration_ms）时显示占位
  if (!Number.isFinite(seconds) || seconds <= 0) return "--:--";
  const safe = Math.floor(seconds);
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export const DEMO_QUEUE: QueueTrack[] = [
  {
    id: "q1",
    title: "Aruarian Dance",
    artist: "Nujabes",
    durationSeconds: 258,
    reason: { type: "seed", label: "SEED" },
    isPlaying: true,
  },
  {
    id: "q2",
    title: "Kong",
    artist: "Bonobo",
    durationSeconds: 339,
    reason: { type: "similarity", label: "cos 0.86" },
  },
  {
    id: "q3",
    title: "A Walk",
    artist: "Tycho",
    durationSeconds: 316,
    reason: { type: "same_artist", label: "same vibe" },
  },
  {
    id: "q4",
    title: "Roygbiv",
    artist: "Boards of Canada",
    durationSeconds: 268,
    reason: { type: "similarity", label: "cos 0.81" },
  },
  {
    id: "q5",
    title: "1992",
    artist: "DJ Krush",
    durationSeconds: 226,
    reason: { type: "history", label: "★ history" },
  },
  {
    id: "q6",
    title: "Luv(sic) Part 3",
    artist: "Nujabes",
    durationSeconds: 266,
    reason: { type: "history", label: "★ history" },
  },
];
