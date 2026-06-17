"use client";

// 迷你播放器：单窗口动态变形（Phase 6.6）。
//
// 不开第二个窗口 —— 直接把当前主窗口缩成 360×252、置顶、禁止缩放；展开时恢复原状。
// 这样状态天然共享（同一 React 树 / 同一 Spotify SDK 实例），也不会出现「两个窗口
// 都不见」的死局。配合 MiniModeContext 在 React 侧切换渲染内容。

import { getCurrentWindow } from "@tauri-apps/api/window";
import { LogicalSize } from "@tauri-apps/api/dpi";

const inTauri = () =>
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

// 主窗口默认尺寸 / 约束（与 tauri.conf.json 的 main 窗口保持一致）。
const MAIN_SIZE = { w: 720, h: 820 };
const MAIN_MIN = { w: 560, h: 600 };
// 迷你形态尺寸（参照 docs/design/mini/moodj-mini.html）。
const MINI_SIZE = { w: 360, h: 252 };

// 进入迷你形态：先把最小尺寸放开到 mini 尺寸，否则 setSize 会被 minSize 卡住。
export async function enterMiniShape(): Promise<void> {
  if (!inTauri()) return;
  const win = getCurrentWindow();
  await win.setResizable(false);
  await win.setMinSize(new LogicalSize(MINI_SIZE.w, MINI_SIZE.h));
  await win.setSize(new LogicalSize(MINI_SIZE.w, MINI_SIZE.h));
  await win.setAlwaysOnTop(true);
}

// 退出迷你形态：恢复约束 + 尺寸 + 取消置顶 + 重新允许缩放。
export async function exitMiniShape(): Promise<void> {
  if (!inTauri()) return;
  const win = getCurrentWindow();
  await win.setAlwaysOnTop(false);
  await win.setMinSize(new LogicalSize(MAIN_MIN.w, MAIN_MIN.h));
  await win.setSize(new LogicalSize(MAIN_SIZE.w, MAIN_SIZE.h));
  await win.setResizable(true);
}
