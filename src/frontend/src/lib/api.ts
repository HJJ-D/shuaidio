// API 基地址 + 共享类型。
//
// 浏览器部署与 API 同源。Next dev 和 Tauri 则继续访问电脑上的 FastAPI。
export function isTauriWindow(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function defaultApiBase(): string {
  if (typeof window === "undefined") return "";
  const { hostname, port } = window.location;
  const localDev = port === "3100" && ["localhost", "127.0.0.1", "[::1]"].includes(hostname);
  return isTauriWindow() || localDev ? "http://localhost:8000" : "";
}

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/+$/, "") ??
  defaultApiBase();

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

export type VisibleTrack = Pick<Candidate, "track_id" | "name" | "artist">;

export type CandidateTool =
  | "search_by_vibe"
  | "discover_by_vibe"
  | "deep_discover"
  | "pick_random_from_library"
  | "recommend_like"
  | "recommend_for_me"
  | "list_by_artist";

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
  | {
      event: "queue";
      data: {
        tool: CandidateTool;
        vibe_query: string | null;
        context_id?: string;
        candidates: Candidate[];
      };
    }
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
