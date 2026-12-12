"use client";

import { useMemo, type ReactNode } from "react";

export type PlayerProps = {
  trackTitle: string;
  artist: string;
  album?: string;
  coverArt?: string;
  currentTime: number;
  duration: number;
  isPlaying: boolean;
  isLiked: boolean;
  status?: string;
  action?: ReactNode;
  onPrevious?: () => void;
  onPlayPause?: () => void;
  onNext?: () => void;
  onLike?: () => void;
};

const TOTAL_BARS = 80;

// Deterministic stand-in for Math.random() so server and client render the
// same heights — using the real Math.random() here would dehydrate the
// waveform on first paint. Visually indistinguishable for 80 bars.
function jitter(i: number): number {
  return Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1;
}

function formatTime(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function Player({
  trackTitle,
  artist,
  album,
  coverArt,
  currentTime,
  duration,
  isPlaying,
  isLiked,
  status,
  action,
  onPrevious,
  onPlayPause,
  onNext,
  onLike,
}: PlayerProps) {
  const heights = useMemo(
    () =>
      Array.from({ length: TOTAL_BARS }, (_, i) =>
        4 + Math.abs(Math.sin(i * 0.6) * 8) + jitter(i) * 6,
      ),
    [],
  );

  const progress = duration > 0 ? currentTime / duration : 0;
  const meta = album
    ? `${artist.toUpperCase()} · ${album.toUpperCase()}`
    : artist.toUpperCase();

  return (
    <section aria-label="Spotify player" className="player-panel grid grid-cols-[92px_minmax(0,1fr)_auto] items-center gap-[18px] border border-rule bg-[rgba(42,31,21,0.04)] px-[18px] py-[14px]">
      <div
        className={`player-cover${coverArt ? " has-art" : ""}`}
        style={coverArt ? { backgroundImage: `url(${coverArt})` } : undefined}
        aria-hidden
      />

      <div className="player-info min-w-0">
        <div className="player-track font-typewriter text-[24px] leading-none tracking-[0.5px] text-ink">
          {trackTitle}
        </div>
        <div className="player-meta mt-0.5 font-mono text-[11px] tracking-[2px] text-ink-faded">
          {meta}
        </div>

        <div className="mt-2 flex h-[22px] items-center gap-[2px]">
          {heights.map((h, i) => (
            <div
              key={i}
              className={i / TOTAL_BARS < progress ? "bg-ember" : "bg-ember-dim"}
              style={{ width: 2, height: `${h.toFixed(1)}px` }}
            />
          ))}
        </div>

        <div className="mt-1 flex justify-between font-pixel text-[14px] tracking-[1px] text-ink-faded">
          <span>{formatTime(currentTime)}</span>
          <span>{formatTime(duration)}</span>
        </div>
      </div>

      <div className="player-transport flex items-center gap-2">
        <TransportButton onClick={onPrevious} ariaLabel="Previous track">
          ⏮
        </TransportButton>
        <TransportButton
          onClick={onPlayPause}
          big
          ariaLabel={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? "⏸" : "▶"}
        </TransportButton>
        <TransportButton onClick={onNext} ariaLabel="Next track">
          ⏭
        </TransportButton>

        <button
          type="button"
          onClick={onLike}
          disabled={!onLike}
          aria-label={isLiked ? "Unlike" : "Like"}
          aria-pressed={isLiked ? "true" : "false"}
          className="player-like ml-3 text-[22px] leading-none text-ember cursor-pointer bg-transparent border-0 p-0 disabled:opacity-40"
        >
          {isLiked ? "♥" : "♡"}
        </button>
      </div>
      {(status || action) && (
        <div className="player-connection">
          {status && <p role="status">{status}</p>}
          {action}
        </div>
      )}
    </section>
  );
}

function TransportButton({
  big = false,
  ariaLabel,
  onClick,
  children,
}: {
  big?: boolean;
  ariaLabel: string;
  onClick?: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={!onClick}
      aria-label={ariaLabel}
      className={
        "player-btn flex items-center justify-center disabled:opacity-40 " +
        (big ? "h-[50px] w-[50px] text-[20px]" : "h-[44px] w-[44px] text-[18px]")
      }
    >
      {children}
    </button>
  );
}
