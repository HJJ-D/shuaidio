"use client";

// 自动续播（电台模式）。歌单放完后按 recommend_source 档位续上一批新歌，无缝继续。
// 详见 docs/autocontinue_playback.md。
//
// 配合 useSpotifyPlayer 的两个回调用：
//   - onLastTrack → prefetch()：播到最后一首时后台拉下一批（discover 的 ~30s 生成
//     在最后一首播放期间完成，避免静音空档）。
//   - onQueueEnd  → playNext()：最后一首放完时接续播放预取好的那批。

import { useCallback, useEffect, useRef } from "react";

import type { Candidate } from "@/lib/api";
import { fetchAutoContinue, playAll } from "@/lib/playback-client";

export type UseAutoContinueOpts = {
  enabled: boolean;
  source: "library" | "discover";
  // 拿到新一批时回调（让 page 替换 Queue 显示）。
  onBatchReady: (candidates: Candidate[]) => void;
};

export type UseAutoContinueReturn = {
  prefetch: () => void;
  playNext: () => void;
};

// source → play_history 归因：库内随机 = liked_songs，画像推荐 = recommendation。
const SOURCE_TO_PROVENANCE: Record<
  "library" | "discover",
  "liked_songs" | "recommendation"
> = {
  library: "liked_songs",
  discover: "recommendation",
};

export function useAutoContinue(opts: UseAutoContinueOpts): UseAutoContinueReturn {
  // 镜像最新值，让回调（存在 player 的 ref 里）始终读到当前档位 / 开关。
  // 在 effect 里同步（不能在 render 期间写 ref.current）。
  const enabledRef = useRef(opts.enabled);
  const sourceRef = useRef(opts.source);
  const onBatchReadyRef = useRef(opts.onBatchReady);
  useEffect(() => {
    enabledRef.current = opts.enabled;
    sourceRef.current = opts.source;
    onBatchReadyRef.current = opts.onBatchReady;
  });

  const prefetchedRef = useRef<Candidate[] | null>(null); // 已备好待播的一批
  const prefetchingRef = useRef(false); // 是否有在途请求
  const pendingPlayRef = useRef(false); // 队列已空但还没等到这批

  // 把一批换上 Queue 并起播。下一轮的预取由这批播到最后一首时的 onLastTrack 触发——
  // 那时这批大多已写 play_history，exclusion set 才能正确排除，避免连续两批重复。
  const playBatch = useCallback((batch: Candidate[]) => {
    const source = sourceRef.current;
    onBatchReadyRef.current(batch);
    void playAll({
      trackIds: batch.map((c) => c.track_id),
      source: SOURCE_TO_PROVENANCE[source],
      vibeQuery: "auto-continue",
    }).catch((e) => {
      console.error("[useAutoContinue] playAll 失败", e);
    });
    prefetchedRef.current = null;
  }, []);

  const prefetch = useCallback(() => {
    if (!enabledRef.current) return;
    if (prefetchingRef.current || prefetchedRef.current) return;
    prefetchingRef.current = true;
    const source = sourceRef.current;
    fetchAutoContinue(source)
      .then((candidates) => {
        if (candidates.length === 0) return; // 没货就算了，下次触发再拉
        prefetchedRef.current = candidates;
        // 若队列在预取期间就空了（pendingPlay），立即接上。
        if (pendingPlayRef.current) {
          pendingPlayRef.current = false;
          playBatch(candidates);
        }
      })
      .catch((e) => {
        console.error("[useAutoContinue] prefetch 失败", e);
      })
      .finally(() => {
        prefetchingRef.current = false;
      });
  }, [playBatch]);

  const playNext = useCallback(() => {
    if (!enabledRef.current) return;
    const batch = prefetchedRef.current;
    if (batch) {
      playBatch(batch);
    } else {
      // 还没预取好（或刚好没在途）→ 标记待播 + 确保有请求在跑。
      pendingPlayRef.current = true;
      prefetch();
    }
  }, [playBatch, prefetch]);

  return { prefetch, playNext };
}
