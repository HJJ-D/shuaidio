"use client";

import { useEffect, useRef } from "react";

// HITL 确认弹窗 —— destructive 工具（remove_from_library）执行前由后端 interrupt
// 触发。Dark Editorial 风格：纸面卡片 + ember 强调确认按钮。
//
// 用法见 app/page.tsx：open 由 chat.pendingInterrupt 驱动，确认/取消调 chat.resume。

export type ConfirmDialogProps = {
  open: boolean;
  summary: string;
  confirmLabel?: string;
  cancelLabel?: string;
  onConfirm: () => void;
  onCancel: () => void;
};

export function ConfirmDialog({
  open,
  summary,
  confirmLabel = "确认",
  cancelLabel = "取消",
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const cancelRef = useRef<HTMLButtonElement | null>(null);

  // Esc 关闭（= 取消，destructive 的安全默认）+ 打开时聚焦到取消按钮
  useEffect(() => {
    if (!open) return;
    cancelRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onCancel]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/60 p-6 backdrop-blur-[2px]"
      onMouseDown={(e) => {
        // 点遮罩空白处 = 取消
        if (e.target === e.currentTarget) onCancel();
      }}
    >
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-dialog-title"
        aria-describedby="confirm-dialog-body"
        className="confirm-card w-full max-w-[420px] border border-ink-soft bg-paper shadow-[6px_6px_0_rgba(42,31,21,0.25)]"
      >
        <div
          id="confirm-dialog-title"
          className="flex items-center gap-2 border-b border-dashed border-rule px-4 py-2.5 font-mono text-[10px] tracking-[2.5px] text-ember-dim"
        >
          <span>◆ CONFIRM · DESTRUCTIVE</span>
        </div>

        <p
          id="confirm-dialog-body"
          className="px-4 py-4 font-typewriter text-[15px] leading-[1.5] text-ink"
        >
          {summary}
        </p>

        <div className="flex justify-end gap-2.5 border-t border-dashed border-rule px-4 py-3">
          <button
            ref={cancelRef}
            type="button"
            onClick={onCancel}
            className="cursor-pointer border border-rule bg-transparent px-4 py-1.5 font-mono text-[11px] tracking-[2px] text-ink-soft hover:bg-[rgba(42,31,21,0.06)]"
          >
            {cancelLabel}
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className="cursor-pointer border border-ember-dim bg-ember px-4 py-1.5 font-mono text-[11px] tracking-[2px] text-paper hover:bg-ember-bright"
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
