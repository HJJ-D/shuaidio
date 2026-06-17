"use client";

import {
  createContext,
  useCallback,
  useContext,
  useState,
  type ReactNode,
} from "react";

import { enterMiniShape, exitMiniShape } from "@/lib/mini-window";

// 迷你播放器形态开关。active=true 时主窗口缩成置顶迷你窗，页面只渲染 MiniPlayer。
// 见 lib/mini-window.ts（窗口变形）。
type MiniModeContextValue = {
  active: boolean;
  enter: () => void;
  exit: () => void;
};

const MiniModeContext = createContext<MiniModeContextValue | null>(null);

export function MiniModeProvider({ children }: { children: ReactNode }) {
  const [active, setActive] = useState(false);

  const enter = useCallback(() => {
    setActive(true);
    enterMiniShape().catch((e) => {
      console.error("[mini] 进入迷你形态失败", e);
    });
  }, []);

  const exit = useCallback(() => {
    setActive(false);
    exitMiniShape().catch((e) => {
      console.error("[mini] 退出迷你形态失败", e);
    });
  }, []);

  return (
    <MiniModeContext.Provider value={{ active, enter, exit }}>
      {children}
    </MiniModeContext.Provider>
  );
}

export function useMiniMode(): MiniModeContextValue {
  const ctx = useContext(MiniModeContext);
  if (!ctx) {
    throw new Error("useMiniMode must be used within <MiniModeProvider>");
  }
  return ctx;
}
