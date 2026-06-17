"use client";

// 歌单地图全窗视图的开关 context（Titlebar 的 MAP 按钮 与 MapOverlay 是兄弟节点，
// 用 context 共享开关）。Esc 关闭。

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";

type MapViewContextValue = {
  open: boolean;
  toggle: () => void;
  close: () => void;
};

const MapViewContext = createContext<MapViewContextValue | null>(null);

export function MapViewProvider({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const toggle = useCallback(() => setOpen((o) => !o), []);
  const close = useCallback(() => setOpen(false), []);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <MapViewContext.Provider value={{ open, toggle, close }}>
      {children}
    </MapViewContext.Provider>
  );
}

export function useMapView(): MapViewContextValue {
  const ctx = useContext(MapViewContext);
  if (!ctx) {
    throw new Error("useMapView must be used within <MapViewProvider>");
  }
  return ctx;
}
