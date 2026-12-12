"use client";

import { useSyncExternalStore } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";

import { useDrawer } from "@/contexts/drawer-context";
import { useMapView } from "@/contexts/map-context";
import { useMiniMode } from "@/contexts/mini-mode-context";
import { isTauriWindow } from "@/lib/api";

export type TitlebarProps = {
  isOnAir: boolean;
};

const subscribeToWindow = () => () => {};
const isServerTauriWindow = () => false;

export function Titlebar({ isOnAir }: TitlebarProps) {
  const { open, toggle } = useDrawer();
  const map = useMapView();
  const mini = useMiniMode();
  const inTauri = useSyncExternalStore(subscribeToWindow, isTauriWindow, isServerTauriWindow);

  const handleMinimize = () => {
    void getCurrentWindow().minimize();
  };
  const handleMaximize = () => {
    void getCurrentWindow().toggleMaximize();
  };
  const handleClose = () => {
    void getCurrentWindow().close();
  };

  return (
    <div
      data-tauri-drag-region
      className="titlebar relative z-[4] flex h-9 items-center justify-between border-b border-dashed border-rule px-[18px] select-none"
    >
      <div data-tauri-drag-region className="titlebar-brand flex items-center gap-[18px]">
        <span data-tauri-drag-region className="font-pixel text-[26px] tracking-[2px] text-ink">
          moodj
        </span>
        <span data-tauri-drag-region className="titlebar-onair flex items-center gap-2 text-[11px] tracking-[3px] text-ember">
          <span className={isOnAir ? "onair-dot" : "onair-dot idle"} />
          ON AIR
        </span>
      </div>

      <div className="titlebar-actions flex items-center gap-[18px] text-[18px] text-ink-faded">
        <button
          type="button"
          onClick={map.toggle}
          aria-label={map.open ? "Close library map" : "Open library map"}
          className={
            "drawer-toggle font-pixel text-[12px] tracking-[2.5px] " +
            (map.open ? "is-open" : "")
          }
        >
          ◴ MAP
        </button>
        <button
          type="button"
          onClick={toggle}
          aria-label={open ? "Close queue drawer" : "Open queue drawer"}
          className={
            "drawer-toggle font-pixel text-[12px] tracking-[2.5px] " +
            (open ? "is-open" : "")
          }
        >
          ▤ QUEUE
        </button>
        {inTauri && <>
        <button
          type="button"
          onClick={mini.enter}
          aria-label="Minimize to mini player"
          title="Mini player"
          className="drawer-toggle flex items-center font-pixel text-[12px] tracking-[2.5px]"
        >
          <svg
            viewBox="0 0 24 24"
            aria-hidden
            className="h-[13px] w-[13px]"
            stroke="currentColor"
            strokeWidth={2}
            fill="none"
          >
            <polyline points="4 14 10 14 10 20" />
            <polyline points="20 10 14 10 14 4" />
            <line x1="14" y1="10" x2="20" y2="4" />
            <line x1="4" y1="20" x2="10" y2="14" />
          </svg>
        </button>
        <WinCtrlButton onClick={handleMinimize} label="Minimize">—</WinCtrlButton>
        <WinCtrlButton onClick={handleMaximize} label="Maximize">▢</WinCtrlButton>
        <WinCtrlButton onClick={handleClose} label="Close">×</WinCtrlButton>
        </>}
      </div>
    </div>
  );
}

function WinCtrlButton({
  onClick,
  label,
  children,
}: {
  onClick?: () => void;
  label: string;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      className="cursor-pointer bg-transparent p-0 leading-none text-inherit transition-colors hover:text-ember"
    >
      {children}
    </button>
  );
}
