"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import {
  type Candidate,
  type PerceptionAxes,
  type SseEvent,
} from "@/lib/api";
import { fetchPerceptionForQuery } from "@/lib/perception-client";
import {
  type RecommendSource,
  postChatResume,
  postChatStream,
} from "@/lib/sse-client";

// 推荐来源开关的 localStorage 键。常驻 + 持久（见 docs/recommend_source_toggle.md）。
const RECOMMEND_SOURCE_KEY = "mooddj.recommend_source";
const DEFAULT_RECOMMEND_SOURCE: RecommendSource = "discover";

// ---------------------------------------------------------------------------
// 外部消费的状态形状（与现有组件 props 对齐）
// ---------------------------------------------------------------------------

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string; // ISO
};

export type TraceStep = {
  label: string;
  detail?: string;
  status: "pending" | "active" | "done";
};

export type TickerLogEntry = {
  id: string;
  timestamp: string; // ISO
  type: "tool_call" | "tool_result" | "intent" | "info";
  message: string;
};

export type ChatStatus = "idle" | "streaming" | "error";

// 当前生效的 candidates 来自哪条 query — 用于把 vibe_query 写到 play_history.source
// 当用户点 Queue 触发 /api/playback/play 时把这个传给后端。
export type CandidateProvenance = {
  toolName:
    | "search_by_vibe"
    | "discover_by_vibe"
    | "deep_discover"
    | "pick_random_from_library"
    | "recommend_like"
    | "recommend_for_me"
    | "list_by_artist";
  vibeQuery: string; // 英文 query / 中文 reference|vibe 拼接 / 艺人名 / 用户当下 vibe
};

// 深度推荐（deep_discover）的分阶段进度。耗时较长，给用户实时反馈。
export type DeepProgress = { stage: string; detail: string };

// HITL：destructive 工具（remove_from_library）执行前后端会 interrupt 暂停，
// 等用户在前端确认 dialog 里点确认 / 取消后调 /chat/resume 续跑。
export type InterruptInfo = {
  interruptId: string;
  tool: string;
  args: Record<string, unknown>;
  summary: string;
};

export type DjChatState = {
  messages: ChatMessage[];
  currentSpeech: string; // responder 当前轮的流式 token 累积；message 事件来后归零
  agentTrace: TraceStep[];
  ticker: TickerLogEntry[];
  candidates: Candidate[];
  candidateProvenance: CandidateProvenance | null;
  currentVibe: PerceptionAxes | null;
  threadId: string | null;
  status: ChatStatus;
  error: string | null;
  // 深度推荐进行中的分阶段进度（null = 没在跑深度推荐）。
  deepProgress: DeepProgress | null;
  // 非 null 时前端应弹确认 dialog（HITL）。用户决策后调 resume() 续跑。
  pendingInterrupt: InterruptInfo | null;
};

// ---------------------------------------------------------------------------
// 4 步 trace（视觉简化）—— 把 5 个后端节点 map 成 4 个用户可读步骤
// ---------------------------------------------------------------------------

const STEP_LABELS = ["SENSE", "PLAN", "RETRIEVE", "NARRATE"] as const;

// intent_router + context_enricher 都归到 SENSE
const NODE_TO_STEP: Record<string, number> = {
  intent_router: 0,
  context_enricher: 0,
  planner: 1,
  executor: 2,
  responder: 3,
};

function freshTrace(): TraceStep[] {
  return STEP_LABELS.map((label, i) => ({
    label,
    status: i === 0 ? "active" : "pending",
  }));
}

// ---------------------------------------------------------------------------
// Reducer
// ---------------------------------------------------------------------------

type Action =
  | { type: "begin"; userText: string; messageId: string; timestamp: string }
  | { type: "resumeBegin" }
  | { type: "sse"; ev: SseEvent; entryId: string; timestamp: string }
  | { type: "vibe"; axes: PerceptionAxes }
  | { type: "fail"; message: string }
  | { type: "reset" };

const INITIAL_STATE: DjChatState = {
  messages: [],
  currentSpeech: "",
  agentTrace: freshTrace(),
  ticker: [],
  candidates: [],
  candidateProvenance: null,
  currentVibe: null,
  threadId: null,
  status: "idle",
  error: null,
  pendingInterrupt: null,
  deepProgress: null,
};

const MAX_TICKER = 60; // 头部最多保留 N 条

function reducer(state: DjChatState, action: Action): DjChatState {
  switch (action.type) {
    case "begin": {
      const userMsg: ChatMessage = {
        id: action.messageId,
        role: "user",
        content: action.userText,
        timestamp: action.timestamp,
      };
      // 不在 begin 时清 candidates —— 如果这一轮没有新的 search/recommend
      // （比如用户只是说"播放第 2 首"），Queue 应该保留上一轮的候选。
      // 新的 recommend/search 结果到来时，下面 tool_result case 会覆盖。
      return {
        ...state,
        messages: [...state.messages, userMsg],
        currentSpeech: "",
        agentTrace: freshTrace(),
        status: "streaming",
        error: null,
        pendingInterrupt: null,
        deepProgress: null,
      };
    }

    case "resumeBegin": {
      // 用户在确认 dialog 里做了决策 → 关 dialog、回到 streaming，等 /chat/resume 续跑。
      return {
        ...state,
        status: "streaming",
        error: null,
        pendingInterrupt: null,
      };
    }

    case "sse": {
      const { ev, entryId, timestamp } = action;
      switch (ev.event) {
        case "status": {
          if (ev.data.phase !== "end") return state;
          const stepIdx = NODE_TO_STEP[ev.data.node];
          if (stepIdx === undefined) return state;
          const trace = state.agentTrace.map((s) => ({ ...s }));
          trace[stepIdx].status = "done";
          // 找下一个 pending 标为 active
          const firstPending = trace.findIndex((s) => s.status === "pending");
          if (firstPending !== -1) trace[firstPending].status = "active";
          return { ...state, agentTrace: trace };
        }

        case "intent": {
          const entry: TickerLogEntry = {
            id: entryId,
            timestamp,
            type: "intent",
            message: `**▸ intent** classified as **${ev.data.intent}**`,
          };
          return prependTicker(state, entry);
        }

        case "tool_call": {
          const args = JSON.stringify(ev.data.args);
          const entry: TickerLogEntry = {
            id: entryId,
            timestamp,
            type: "tool_call",
            message: `**▸ tool** ${ev.data.name}(${args})`,
          };
          // 顺手 capture 一下，给 Queue 点击播放时往 play_history 里写 vibe_query
          const next = prependTicker(state, entry);
          if (ev.data.name === "search_by_vibe") {
            const q = (ev.data.args as { query?: string }).query;
            if (q) {
              return {
                ...next,
                candidateProvenance: { toolName: "search_by_vibe", vibeQuery: q },
              };
            }
          } else if (ev.data.name === "discover_by_vibe") {
            const v = (ev.data.args as { vibe?: string }).vibe;
            if (v) {
              return {
                ...next,
                candidateProvenance: { toolName: "discover_by_vibe", vibeQuery: v },
              };
            }
          } else if (ev.data.name === "deep_discover") {
            const a = ev.data.args as { vibe?: string; seed_track_ids?: string[] };
            const q =
              a.vibe ||
              (a.seed_track_ids && a.seed_track_ids.length > 0
                ? `${a.seed_track_ids.length} 首种子`
                : "deep");
            return {
              ...next,
              candidateProvenance: { toolName: "deep_discover", vibeQuery: q },
            };
          } else if (ev.data.name === "pick_random_from_library") {
            return {
              ...next,
              candidateProvenance: {
                toolName: "pick_random_from_library",
                vibeQuery: "random",
              },
            };
          } else if (ev.data.name === "recommend_like") {
            const a = ev.data.args as { reference?: string; vibe?: string };
            const parts = [a.reference, a.vibe].filter((x): x is string => !!x);
            if (parts.length > 0) {
              return {
                ...next,
                candidateProvenance: {
                  toolName: "recommend_like",
                  vibeQuery: parts.join(" | "),
                },
              };
            }
          } else if (ev.data.name === "list_by_artist") {
            const artist = (ev.data.args as { artist?: string }).artist;
            if (artist) {
              return {
                ...next,
                candidateProvenance: { toolName: "list_by_artist", vibeQuery: artist },
              };
            }
          } else if (ev.data.name === "recommend_for_me") {
            const v = (ev.data.args as { vibe?: string }).vibe;
            return {
              ...next,
              candidateProvenance: {
                toolName: "recommend_for_me",
                vibeQuery: v || "for-me",
              },
            };
          }
          return next;
        }

        case "tool_result": {
          const candidates = ev.data.candidates || [];
          const entry: TickerLogEntry = {
            id: entryId,
            timestamp,
            type: "tool_result",
            message: `**◂ result** ${ev.data.name} → **${candidates.length}** candidates`,
          };
          // 只有"产生候选"的工具才覆盖 candidates 列表。其他工具（如 play_song /
          // dislike_recommendation）返回空 candidates，但我们不能因此清掉 Queue。
          const PRODUCES_CANDIDATES = new Set([
            "search_by_vibe",
            "discover_by_vibe",
            "deep_discover",
            "pick_random_from_library",
            "recommend_like",
            "recommend_for_me",
            "list_by_artist",
          ]);
          const next = prependTicker(state, entry);
          if (!PRODUCES_CANDIDATES.has(ev.data.name)) {
            return next;
          }
          // 候选到了 → 深度推荐进度收尾清空（responder 接力讲歌）
          return { ...next, candidates, deepProgress: null };
        }

        case "deep_progress": {
          return {
            ...state,
            deepProgress: { stage: ev.data.stage, detail: ev.data.detail },
          };
        }

        case "token": {
          return {
            ...state,
            currentSpeech: state.currentSpeech + (ev.data.text || ""),
          };
        }

        case "message": {
          const aiMsg: ChatMessage = {
            id: entryId,
            role: "assistant",
            content: ev.data.content,
            timestamp,
          };
          return {
            ...state,
            messages: [...state.messages, aiMsg],
            currentSpeech: "",
          };
        }

        case "reflection": {
          // 信息性事件 —— 记一条 ticker，不影响主链路。
          const entry: TickerLogEntry = {
            id: entryId,
            timestamp,
            type: "info",
            message: `**◆ reflect** ${ev.data.ok ? "ok" : `retry#${ev.data.attempt}`}${
              ev.data.note ? ` · ${ev.data.note}` : ""
            }`,
          };
          return prependTicker(state, entry);
        }

        case "interrupt": {
          // destructive 工具拦截 —— 存下来驱动确认 dialog。后续紧跟的 done 会把
          // status 归 idle，但 pendingInterrupt 仍在 → dialog 照常显示。
          return {
            ...state,
            pendingInterrupt: {
              interruptId: ev.data.interrupt_id,
              tool: ev.data.tool,
              args: ev.data.args,
              summary: ev.data.summary,
            },
          };
        }

        case "done": {
          // 所有 step 收尾标为 done（防止 ReAct 多轮里某步停在 active）
          const trace = state.agentTrace.map((s) => ({
            ...s,
            status: "done" as const,
          }));
          return {
            ...state,
            agentTrace: trace,
            threadId: ev.data.thread_id,
            status: "idle",
            deepProgress: null,
          };
        }

        case "error": {
          return {
            ...state,
            status: "error",
            error: `${ev.data.type}: ${ev.data.message}`,
          };
        }

        default:
          return state;
      }
    }

    case "vibe":
      return { ...state, currentVibe: action.axes };

    case "fail":
      return { ...state, status: "error", error: action.message };

    case "reset":
      return INITIAL_STATE;

    default:
      return state;
  }
}

function prependTicker(state: DjChatState, entry: TickerLogEntry): DjChatState {
  // ticker 最新在前（index 0），与 TickerTape 组件渲染约定一致
  const next = [entry, ...state.ticker];
  if (next.length > MAX_TICKER) next.length = MAX_TICKER;
  return { ...state, ticker: next };
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

export type UseDjChatReturn = DjChatState & {
  recommendSource: RecommendSource;
  setRecommendSource: (mode: RecommendSource) => void;
  sendMessage: (text: string) => Promise<void>;
  // 深度推荐（杀手锏）：按钮带 vibe / 地图种子篮子带 seedTrackIds。强制调 deep_discover。
  deepDiscover: (opts: { vibe?: string; seedTrackIds?: string[] }) => Promise<void>;
  resume: (approved: boolean, reason?: string) => Promise<void>;
  reset: () => void;
};

export function useDjChat(): UseDjChatReturn {
  const [state, dispatch] = useReducer(reducer, INITIAL_STATE);
  const inFlightAbort = useRef<AbortController | null>(null);

  // 推荐来源开关：常驻 + 持久。用 ref 镜像当前值，让 sendMessage 不必进依赖列表
  // 也能读到最新档位（避免 setRecommendSource 后重建 sendMessage / 用到旧值）。
  const [recommendSource, setRecommendSourceState] =
    useState<RecommendSource>(DEFAULT_RECOMMEND_SOURCE);
  const recommendSourceRef = useRef<RecommendSource>(DEFAULT_RECOMMEND_SOURCE);

  useEffect(() => {
    // 挂载后从 localStorage 同步档位。用 effect 而非 useState 惰性初始化，是为了
    // 避免 SSR/hydration 首帧不一致（服务端没有 localStorage）—— 与 useLocalClock 同款。
    try {
      const saved = localStorage.getItem(RECOMMEND_SOURCE_KEY);
      if (saved === "library" || saved === "discover") {
        // eslint-disable-next-line react-hooks/set-state-in-effect -- 客户端持久化读取，SSR 安全模式
        setRecommendSourceState(saved);
        recommendSourceRef.current = saved;
      }
    } catch {
      // localStorage 不可用（隐私模式等）→ 用默认值，不影响功能
    }
  }, []);

  const setRecommendSource = useCallback((mode: RecommendSource) => {
    recommendSourceRef.current = mode;
    setRecommendSourceState(mode);
    try {
      localStorage.setItem(RECOMMEND_SOURCE_KEY, mode);
    } catch {
      // 持久化失败不阻塞切换
    }
  }, []);

  const sendMessage = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;

      // 防并发：如果有在跑的 stream，先 abort
      inFlightAbort.current?.abort();
      const ac = new AbortController();
      inFlightAbort.current = ac;

      const startedAt = new Date().toISOString();
      dispatch({
        type: "begin",
        userText: trimmed,
        messageId: makeId("u"),
        timestamp: startedAt,
      });

      // 并行：拿当前 query 的感知轴投影喂 PerceptionGauges
      void (async () => {
        try {
          const axes = await fetchPerceptionForQuery(trimmed, ac.signal);
          dispatch({ type: "vibe", axes });
        } catch {
          // 静默失败 —— gauges 保留上一次的值即可，不影响主流程
        }
      })();

      // SSE 主流
      try {
        const threadIdSnap = state.threadId;
        for await (const ev of postChatStream({
          message: trimmed,
          threadId: threadIdSnap ?? undefined,
          recommendSource: recommendSourceRef.current,
          signal: ac.signal,
        })) {
          dispatch({
            type: "sse",
            ev,
            entryId: makeId("e"),
            timestamp: new Date().toISOString(),
          });
        }
      } catch (e) {
        if (ac.signal.aborted) return; // 主动取消不算错
        const msg = e instanceof Error ? e.message : String(e);
        dispatch({ type: "fail", message: msg });
      }
    },
    // state.threadId 直接通过闭包读 —— 但 useCallback 依赖列表不能漏，否则
    // 第一次拿到 thread_id 之后第二次发消息不会带上。
    [state.threadId],
  );

  const deepDiscover = useCallback(
    async (opts: { vibe?: string; seedTrackIds?: string[] }) => {
      const vibe = opts.vibe?.trim() || undefined;
      const seedTrackIds =
        opts.seedTrackIds && opts.seedTrackIds.length > 0
          ? opts.seedTrackIds
          : undefined;
      // 无 vibe 无种子 = 纯随机深度推荐（后端兜底）。调用方都是显式用户操作，不再额外拦。

      inFlightAbort.current?.abort();
      const ac = new AbortController();
      inFlightAbort.current = ac;

      // 会话历史里展示的合成文案（message 字段仅用于展示，不当 vibe 解析）
      const display = vibe
        ? `深度推荐：${vibe}`
        : seedTrackIds
          ? `深度推荐 · ${seedTrackIds.length} 首种子`
          : "深度推荐";

      dispatch({
        type: "begin",
        userText: display,
        messageId: makeId("u"),
        timestamp: new Date().toISOString(),
      });

      // 有 vibe 时顺手拉感知轴喂 gauges（无 vibe/纯种子时跳过，保留上次值）
      if (vibe) {
        void (async () => {
          try {
            const axes = await fetchPerceptionForQuery(vibe, ac.signal);
            dispatch({ type: "vibe", axes });
          } catch {
            // 静默失败
          }
        })();
      }

      try {
        const threadIdSnap = state.threadId;
        for await (const ev of postChatStream({
          message: display,
          threadId: threadIdSnap ?? undefined,
          recommendSource: recommendSourceRef.current,
          forcedTool: "deep_discover",
          vibe,
          seedTrackIds,
          signal: ac.signal,
        })) {
          dispatch({
            type: "sse",
            ev,
            entryId: makeId("e"),
            timestamp: new Date().toISOString(),
          });
        }
      } catch (e) {
        if (ac.signal.aborted) return;
        const msg = e instanceof Error ? e.message : String(e);
        dispatch({ type: "fail", message: msg });
      }
    },
    [state.threadId],
  );

  const resume = useCallback(
    async (approved: boolean, reason?: string) => {
      const threadId = state.threadId;
      if (!threadId || !state.pendingInterrupt) return;

      // 复用同一个 abort 通道（确认/取消后开一条新的 resume 流）
      inFlightAbort.current?.abort();
      const ac = new AbortController();
      inFlightAbort.current = ac;

      dispatch({ type: "resumeBegin" });

      try {
        for await (const ev of postChatResume({
          threadId,
          approved,
          reason,
          signal: ac.signal,
        })) {
          dispatch({
            type: "sse",
            ev,
            entryId: makeId("e"),
            timestamp: new Date().toISOString(),
          });
        }
      } catch (e) {
        if (ac.signal.aborted) return;
        const msg = e instanceof Error ? e.message : String(e);
        dispatch({ type: "fail", message: msg });
      }
    },
    [state.threadId, state.pendingInterrupt],
  );

  const reset = useCallback(() => {
    inFlightAbort.current?.abort();
    dispatch({ type: "reset" });
  }, []);

  return {
    ...state,
    recommendSource,
    setRecommendSource,
    sendMessage,
    deepDiscover,
    resume,
    reset,
  };
}

function makeId(prefix: string): string {
  // crypto.randomUUID 在所有现代浏览器和 Tauri WebView2 都可用
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return `${prefix}_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}
