// SSE 流解析 + chat/stream POST 调用。
//
// 浏览器原生 EventSource 不支持 POST（只能 GET），所以这里用 fetch +
// ReadableStream 手动解析 SSE。OpenAI / Anthropic 前端 SDK 都是这么做的。
//
// SSE 协议（W3C EventSource Spec 简化版）：
//   - 事件之间用 \n\n 分隔
//   - 每事件内部按行 (\n) 分割
//   - 行以 "event:" 开头 → 事件名
//   - 行以 "data:" 开头 → 数据负载（多行 data: 用 \n 拼接）
//   - ":" 开头的行 → 注释（忽略）
//   - 其他 → 忽略

import { API_BASE, type SseEvent, type VisibleTrack } from "./api";

export type RecommendSource = "discover" | "library";

export type PostChatStreamArgs = {
  message: string;
  threadId?: string;
  // 推荐来源模式（前端常驻开关）。省略时后端按 "discover" 兜底。
  recommendSource?: RecommendSource;
  visibleQueue?: VisibleTrack[];
  // 按键强制调工具（深度推荐）。forcedTool="deep_discover" 时 planner 跳过 LLM 选工具。
  // vibe / seedTrackIds 是它的参数；message 仅用于会话历史展示。
  forcedTool?: string;
  vibe?: string;
  seedTrackIds?: string[];
  signal?: AbortSignal;
};

/**
 * 触发 POST /api/chat/stream 并返回事件异步生成器。
 *
 * 失败模式：
 *  - 网络错误 / 非 2xx → throw Error (调用方包到 try/catch)
 *  - 流中途断开 → 生成器自然结束（done 事件可能缺失，调用方应当处理）
 */
export async function* postChatStream(
  args: PostChatStreamArgs,
): AsyncGenerator<SseEvent> {
  const body: Record<string, unknown> = { message: args.message };
  if (args.threadId) body.thread_id = args.threadId;
  if (args.recommendSource) body.recommend_source = args.recommendSource;
  if (args.visibleQueue) {
    body.visible_queue = args.visibleQueue.map(({ track_id, name, artist }) => ({
      track_id,
      name: name.slice(0, 500),
      artist: artist.slice(0, 500),
    }));
  }
  if (args.forcedTool) body.forced_tool = args.forcedTool;
  if (args.vibe) body.vibe = args.vibe;
  if (args.seedTrackIds && args.seedTrackIds.length > 0)
    body.seed_track_ids = args.seedTrackIds;

  const resp = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: args.signal,
  });

  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    throw new Error(`chat/stream HTTP ${resp.status}: ${text || resp.statusText}`);
  }
  if (!resp.body) {
    throw new Error("chat/stream: response body is null");
  }

  yield* parseSseStream(resp.body);
}

export type PostChatResumeArgs = {
  threadId: string;
  approved: boolean;
  reason?: string;
  signal?: AbortSignal;
};

/**
 * 触发 POST /api/chat/resume（HITL 续跑被 interrupt 暂停的 thread），
 * 返回事件异步生成器。失败模式同 postChatStream。
 */
export async function* postChatResume(
  args: PostChatResumeArgs,
): AsyncGenerator<SseEvent> {
  const body: Record<string, unknown> = {
    thread_id: args.threadId,
    approved: args.approved,
  };
  if (args.reason != null) body.reason = args.reason;

  const resp = await fetch(`${API_BASE}/api/chat/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: args.signal,
  });

  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    throw new Error(`chat/resume HTTP ${resp.status}: ${text || resp.statusText}`);
  }
  if (!resp.body) {
    throw new Error("chat/resume: response body is null");
  }

  yield* parseSseStream(resp.body);
}

/**
 * 把 ReadableStream<Uint8Array> 解析成 SseEvent 异步序列。
 *
 * 解析失败的事件块会被静默跳过（容错），而不是抛错 —— 因为 SSE 可能
 * 包含我们不认识的事件名或心跳注释行。
 */
export async function* parseSseStream(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<SseEvent> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        // 流结束。如果缓冲里还有内容（最后一个事件没拖 \n\n），尝试解析。
        if (buffer.trim().length > 0) {
          const ev = parseBlock(buffer);
          if (ev) yield ev;
        }
        break;
      }

      buffer += decoder.decode(value, { stream: true });

      // 按 \n\n 切事件块（一次循环里可能切出多个）
      while (true) {
        const boundary = buffer.indexOf("\n\n");
        if (boundary === -1) break;
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);

        const ev = parseBlock(block);
        if (ev) yield ev;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function parseBlock(block: string): SseEvent | null {
  let eventName: string | null = null;
  const dataLines: string[] = [];

  for (const rawLine of block.split("\n")) {
    const line = rawLine.replace(/\r$/, "");
    if (line.startsWith(":") || line.length === 0) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      // SSE 规范要求剥掉 "data:" 后第一个空格；用户实际多行 data 时用 \n 拼接
      const v = line.slice(5);
      dataLines.push(v.startsWith(" ") ? v.slice(1) : v);
    }
    // 其他字段（id: / retry:）暂不支持，忽略
  }

  if (!eventName || dataLines.length === 0) return null;

  try {
    const data = JSON.parse(dataLines.join("\n"));
    return { event: eventName, data } as SseEvent;
  } catch {
    return null;
  }
}
