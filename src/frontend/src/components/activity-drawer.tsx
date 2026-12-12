"use client";

import type { ReactNode } from "react";

import { useDrawer } from "@/contexts/drawer-context";

type ActivityDrawerProps = {
  children: ReactNode;
};

// 抽屉从 paper 右边滑入。窗口窄时几乎覆盖全部内容；窗口宽时只覆盖右侧。
// 背后 backdrop 半透明，点击或 ESC 关闭。aria-hidden 跟随 open 状态。
export function ActivityDrawer({ children }: ActivityDrawerProps) {
  const { open, close } = useDrawer();

  return (
    <>
      <button
        type="button"
        aria-label="Close drawer"
        className={open ? "drawer-backdrop open" : "drawer-backdrop"}
        onClick={close}
        tabIndex={open ? 0 : -1}
      />
      <aside
        className={open ? "activity-drawer open" : "activity-drawer"}
        inert={!open}
        {...(open ? {} : { "aria-hidden": true as const })}
      >
        <div className="drawer-head">
          <span className="drawer-title">ACTIVITY</span>
          <button
            type="button"
            className="drawer-close"
            onClick={close}
            aria-label="Close drawer"
          >
            ×
          </button>
        </div>
        <div className="drawer-body">{children}</div>
      </aside>
    </>
  );
}
