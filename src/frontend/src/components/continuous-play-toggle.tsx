"use client";

// 连续播放（电台模式）开关 —— 紧凑型单按钮，内联在 Console 的 actions 槽，
// 与推荐来源开关并排。开启时歌单放完自动续上一批（来源跟随 recommend_source 档位）。
// 详见 docs/autocontinue_playback.md。

export type ContinuousPlayToggleProps = {
  value: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
};

export function ContinuousPlayToggle({
  value,
  onChange,
  disabled = false,
}: ContinuousPlayToggleProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={value ? "true" : "false"}
      aria-label="连续播放"
      title={
        value
          ? "连续播放：开 —— 歌单放完自动续上一批"
          : "连续播放：关 —— 歌单放完即停"
      }
      disabled={disabled}
      onClick={() => onChange(!value)}
      className={[
        "flex shrink-0 items-center gap-1 border border-rule px-2.5 py-0.5",
        "font-mono text-[9px] tracking-[1.5px] transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-50",
        value
          ? "bg-ember text-paper"
          : "bg-transparent text-ink-faded hover:text-ember-dim",
      ].join(" ")}
    >
      <span aria-hidden>{value ? "◉" : "○"}</span>
      <span>RADIO</span>
    </button>
  );
}
