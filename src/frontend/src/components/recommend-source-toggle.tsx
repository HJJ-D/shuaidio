"use client";

import type { RecommendSource } from "@/lib/sse-client";

// 推荐来源开关 —— 紧凑型分段控件，内联在 Console 的 DJ 台词右侧。
// 两档互斥：库外发现（默认）/ 库内收藏。决定 planner 暴露哪套推荐工具。
// 详见 docs/recommend_source_toggle.md。

export type RecommendSourceToggleProps = {
  value: RecommendSource;
  onChange: (mode: RecommendSource) => void;
  disabled?: boolean;
};

const OPTIONS: { key: RecommendSource; label: string; hint: string }[] = [
  { key: "discover", label: "DISCOVER", hint: "曲库外发现新歌" },
  { key: "library", label: "LIBRARY", hint: "只在我的收藏里挑" },
];

export function RecommendSourceToggle({
  value,
  onChange,
  disabled = false,
}: RecommendSourceToggleProps) {
  return (
    <div
      role="radiogroup"
      aria-label="推荐来源"
      title="推荐来源：曲库外发现 / 库内收藏"
      className="flex shrink-0 items-stretch border border-rule"
    >
      {OPTIONS.map((opt) => {
        const active = opt.key === value;
        return (
          <button
            key={opt.key}
            type="button"
            role="radio"
            aria-checked={active ? "true" : "false"}
            title={opt.hint}
            disabled={disabled}
            onClick={() => !active && onChange(opt.key)}
            className={[
              "px-2.5 py-0.5 font-mono text-[9px] tracking-[1.5px] transition-colors",
              "disabled:cursor-not-allowed disabled:opacity-50",
              active
                ? "bg-ember text-paper"
                : "bg-transparent text-ink-faded hover:text-ember-dim",
            ].join(" ")}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
