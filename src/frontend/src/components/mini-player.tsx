"use client";

// 迷你播放器视图（Phase 6.6）。在迷你形态下取代主面板渲染（单窗口变形，见
// contexts/mini-mode-context.tsx + lib/mini-window.ts）。视觉参照
// docs/design/mini/moodj-mini.html，配色/字体走项目真实 token (globals.css)。
//
// 纯 props 驱动：播放状态与回调直接来自 page.tsx 里的 player/chat/like，
// 与主面板共享同一份状态，无需跨窗口同步。
// DJ 输入是 fire-and-forget：只发不显回复（回复留主面板的 transmission log）。

import { useEffect, useMemo, useRef, useState } from "react";

const WAVE_BARS = 46;
const DJ_PLACEHOLDER = "tell DJ what you're feeling tonight";

export type MiniPlayerProps = {
  trackTitle: string;
  artist: string;
  coverArt?: string;
  positionMs: number;
  durationMs: number;
  isPlaying: boolean;
  isLiked: boolean;
  onToggle: () => void;
  onNext: () => void;
  onLike: () => void;
  onSendDj: (text: string) => void;
  onExpand: () => void;
};

function formatTime(ms: number): string {
  const safe = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

// 确定性条形高度（4–22px），不抖动 —— 进度只由 tint 表达。
function barHeight(i: number): number {
  return 4 + Math.abs(Math.sin(i * 0.6)) * 14 + (Math.abs(Math.sin(i * 12.9898)) % 1) * 4;
}

export function MiniPlayer({
  trackTitle,
  artist,
  coverArt,
  positionMs,
  durationMs,
  isPlaying,
  isLiked,
  onToggle,
  onNext,
  onLike,
  onSendDj,
  onExpand,
}: MiniPlayerProps) {
  const heights = useMemo(
    () => Array.from({ length: WAVE_BARS }, (_, i) => barHeight(i)),
    [],
  );

  const progress = durationMs > 0 ? Math.min(1, positionMs / durationMs) : 0;

  // ---- DJ 输入：fire-and-forget ----
  const [draft, setDraft] = useState("");
  const [placeholder, setPlaceholder] = useState(DJ_PLACEHOLDER);
  const resetTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(
    () => () => {
      if (resetTimer.current) clearTimeout(resetTimer.current);
    },
    [],
  );

  const sendDj = () => {
    const text = draft.trim();
    if (!text) return;
    onSendDj(text);
    setDraft("");
    setPlaceholder("sent · DJ is listening…");
    if (resetTimer.current) clearTimeout(resetTimer.current);
    resetTimer.current = setTimeout(() => setPlaceholder(DJ_PLACEHOLDER), 1800);
  };

  return (
    <div className="mini-root" role="region" aria-label="MoodDJ mini player">
      {/* ---- 状态栏（拖拽区）---- */}
      <div className="mini-statusbar" data-tauri-drag-region>
        <span className="mini-lamp" aria-hidden data-tauri-drag-region />
        <span className="mini-onair" data-tauri-drag-region>
          ON AIR
        </span>
        <span className="mini-meta" data-tauri-drag-region>
          CH 88.3
        </span>
        <span className="mini-grow" data-tauri-drag-region />
        <span className="mini-meta" data-tauri-drag-region>
          SIG 100%
        </span>
        <button
          type="button"
          className="mini-expand"
          aria-label="Expand to full panel"
          title="Expand"
          onClick={onExpand}
        >
          <svg viewBox="0 0 24 24">
            <polyline points="16 4 20 4 20 8" />
            <polyline points="8 20 4 20 4 16" />
            <line x1="20" y1="4" x2="14" y2="10" />
            <line x1="4" y1="20" x2="10" y2="14" />
          </svg>
        </button>
      </div>

      {/* ---- 正在播放 ---- */}
      <div className="mini-np">
        <div
          className={`mini-cover${coverArt ? " has-art" : ""}`}
          style={coverArt ? { backgroundImage: `url(${coverArt})` } : undefined}
          aria-hidden
        >
          {coverArt ? null : "COVER"}
        </div>
        <div className="mini-npinfo">
          <div className="mini-title">{trackTitle}</div>
          <div className="mini-artist">{artist}</div>
        </div>
      </div>

      {/* ---- 波形 + 时间 ---- */}
      <div className="mini-wavewrap">
        <div className="mini-wave" aria-hidden>
          {heights.map((h, i) => (
            <i
              key={i}
              className={i / WAVE_BARS < progress ? "on" : ""}
              style={{ height: `${h.toFixed(1)}px` }}
            />
          ))}
        </div>
        <div className="mini-time">
          <span>{formatTime(positionMs)}</span>
          <span>{formatTime(durationMs)}</span>
        </div>
      </div>

      {/* ---- 走带（仅 播放/暂停 + 下一首）---- */}
      <div className="mini-transport">
        <button
          type="button"
          className="mini-tbtn"
          aria-label={isPlaying ? "Pause" : "Play"}
          onClick={onToggle}
        >
          {isPlaying ? (
            <svg viewBox="0 0 24 24">
              <rect x="6" y="5" width="4" height="14" />
              <rect x="14" y="5" width="4" height="14" />
            </svg>
          ) : (
            <svg viewBox="0 0 24 24">
              <path d="M7 5l12 7-12 7z" />
            </svg>
          )}
        </button>
        <button
          type="button"
          className="mini-tbtn"
          aria-label="Next track"
          onClick={onNext}
        >
          <svg viewBox="0 0 24 24">
            <path d="M6 5l9 7-9 7z" />
            <rect x="16" y="5" width="3" height="14" />
          </svg>
        </button>
        <span className="mini-grow" />
        <button
          type="button"
          className="mini-like"
          aria-label={isLiked ? "Unlike this track" : "Like this track"}
          aria-pressed={isLiked ? "true" : "false"}
          onClick={onLike}
        >
          <svg
            viewBox="0 0 24 24"
            fill={isLiked ? "currentColor" : "none"}
            stroke="currentColor"
            strokeWidth={2}
          >
            <path d="M12 21s-8-5.3-8-11a4.5 4.5 0 0 1 8-2.8A4.5 4.5 0 0 1 20 10c0 5.7-8 11-8 11z" />
          </svg>
        </button>
      </div>

      {/* ---- DJ 输入（fire-and-forget）---- */}
      <div className="mini-djbar">
        <span className="mini-djdot" aria-hidden />
        <input
          className="mini-djinput"
          type="text"
          value={draft}
          placeholder={placeholder}
          aria-label="Tell the DJ what you're feeling"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") sendDj();
          }}
        />
        <button
          type="button"
          className="mini-send"
          aria-label="Send message to DJ"
          onClick={sendDj}
        >
          <svg viewBox="0 0 24 24">
            <path d="M6 5l13 7-13 7z" />
          </svg>
        </button>
      </div>
    </div>
  );
}
