// API 基地址 + 共享类型。
//
// Tauri 打包时 dev 走 http://localhost:8000，prod 同样默认本机后端
// （MoodDJ 是单用户桌面应用）。如要部署到云上自行设 NEXT_PUBLIC_API_BASE。

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/+$/, "") ??
  "http://localhost:8000";

// ---------------------------------------------------------------------------
// 后端结构 (与 src/api/sse.py / src/api/perception.py 对齐)
// ---------------------------------------------------------------------------

export type PerceptionAxes = {
  warmth: number;
  density: number;
  tension: number;
  brightness: number;
};

export type Candidate = {
  track_id: string;
  name: string;
  artist: string;
  similarity: number;
  perception?: PerceptionAxes | null;
  duration_ms?: number | null;
};

// SSE 事件 8 类（与 src/api/sse.py 协议一一对应）
export type SseEvent =
  | { event: "status"; data: { node: string; phase: "start" | "end" } }
  | { event: "intent"; data: { intent: string } }
  | {
      event: "tool_call";
      data: { name: string; args: Record<string, unknown>; id: string | null };
    }
  | {
      event: "tool_result";
      data: {
        name: string;
        id: string | null;
        candidates: Candidate[];
        raw_preview: string;
      };
    }
  | { event: "token"; data: { text: string } }
  | { event: "message"; data: { role: string; content: string } }
  | { event: "deep_progress"; data: { stage: string; detail: string } }
  | {
      event: "reflection";
      data: {
        ok: boolean;
        attempt: number;
        note: string;
        revised_query: string | null;
      };
    }
  | {
      event: "interrupt";
      data: {
        interrupt_id: string;
        tool: string;
        args: Record<string, unknown>;
        summary: string;
      };
    }
  | { event: "done"; data: { thread_id: string } }
  | { event: "error"; data: { message: string; type: string } };

export type SseEventName = SseEvent["event"];
