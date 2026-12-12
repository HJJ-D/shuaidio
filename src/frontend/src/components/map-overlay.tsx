"use client";

// Phase 6.5 歌单地图全窗覆盖层。
//
// 布局：宽矩形窗口里，正方形地图居中（LibraryMap 自己居中），右侧留白放详情面板
// （选中歌 + CLAP 最近邻）。点击地图上的点 → 播放该歌 + 拉最近邻；点击最近邻 → 链式探索。

import { useCallback, useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";

import { LibraryMap } from "@/components/library-map";
import { useMapView } from "@/contexts/map-context";
import {
  fetchMap,
  fetchNeighbors,
  type MapData,
  type MapPoint,
  type Neighbor,
} from "@/lib/map-client";

export type MapOverlayProps = {
  nowPlayingId?: string | null;
  onPlayTrack: (trackId: string) => void;
  /** 深度推荐：在地图上多选种子后触发。传入选中的 track_id 列表。 */
  onDeepDiscover?: (seedTrackIds: string[]) => void;
};

export function MapOverlay({ nowPlayingId, onPlayTrack, onDeepDiscover }: MapOverlayProps) {
  const { open, close } = useMapView();
  const [data, setData] = useState<MapData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<MapPoint | null>(null);
  const [neighbors, setNeighbors] = useState<Neighbor[]>([]);
  const [loadingNbr, setLoadingNbr] = useState(false);
  // 深度推荐"选种子"模式 + 种子篮子（多选的 track_id）。
  const [seedMode, setSeedMode] = useState(false);
  const [basket, setBasket] = useState<Map<string, MapPoint>>(new Map());
  // Portal 目标只在挂载后可用（SSR/hydration 安全）
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  // 首次打开时加载地图（之后缓存）
  useEffect(() => {
    if (!open || data || loading) return;
    setLoading(true);
    setError(null);
    fetchMap()
      .then(setData)
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [open, data, loading]);

  const toggleSeed = useCallback((p: MapPoint) => {
    setBasket((prev) => {
      const next = new Map(prev);
      if (next.has(p.track_id)) next.delete(p.track_id);
      else next.set(p.track_id, p);
      return next;
    });
  }, []);

  const pick = useCallback(
    (p: MapPoint) => {
      // 选种子模式：点击加/移出篮子，不播放、不拉最近邻。
      if (seedMode) {
        toggleSeed(p);
        return;
      }
      setSelected(p);
      setNeighbors([]);
      setLoadingNbr(true);
      onPlayTrack(p.track_id);
      fetchNeighbors(p.track_id, 8)
        .then(setNeighbors)
        .catch(() => setNeighbors([]))
        .finally(() => setLoadingNbr(false));
    },
    [onPlayTrack, seedMode, toggleSeed],
  );

  const basketIds = useMemo(() => new Set(basket.keys()), [basket]);

  const runDeepDiscover = useCallback(() => {
    if (basket.size === 0 || !onDeepDiscover) return;
    onDeepDiscover([...basket.keys()]);
    setBasket(new Map());
    setSeedMode(false);
    close(); // 关地图，回主界面看进度 + 结果
  }, [basket, onDeepDiscover, close]);

  // 点最近邻：在 data 里找到对应 MapPoint 再 pick（链式探索）
  const pickNeighbor = useCallback(
    (n: Neighbor) => {
      const p = data?.points.find((pt) => pt.track_id === n.track_id);
      if (p) pick(p);
    },
    [data, pick],
  );

  if (!open || !mounted) return null;

  const selectedCluster =
    selected && data
      ? data.clusters.find((c) => c.cluster === selected.cluster)
      : undefined;

  // Portal 到 body：逃出 .paper-bg 的 overflow:hidden / isolation 子树，
  // 让 fixed inset-0 真正相对视口铺满整窗。
  return createPortal(
    <div className="map-overlay fixed inset-0 z-[100] flex flex-col bg-paper text-ink">
      {/* 头部（计数已移到地图内的仪表卡边框，这里只留标题 + 关闭，避免重复） */}
      <header className="flex items-center justify-between border-b border-dashed border-rule px-5 py-3">
        <span className="font-pixel text-[20px] tracking-[2px]">library map</span>
        <div className="flex items-center gap-4">
          {onDeepDiscover && (
            <button
              type="button"
              onClick={() => setSeedMode((v) => !v)}
              aria-pressed={seedMode ? "true" : "false"}
              title="选种子模式：在地图上点选几首歌当种子，再深度推荐曲库外相似歌"
              className={[
                "border px-2.5 py-1 font-mono text-[10px] tracking-[1.5px] transition-colors",
                seedMode
                  ? "border-ember bg-ember text-paper"
                  : "border-ember/60 text-ember hover:bg-ember/10",
              ].join(" ")}
            >
              ◆ 选种子{basket.size > 0 ? ` · ${basket.size}` : ""}
            </button>
          )}
          <button
            type="button"
            onClick={close}
            aria-label="Close map"
            className="font-pixel text-[12px] tracking-[2.5px] text-ink-faded transition-colors hover:text-ember"
          >
            ✕ CLOSE
          </button>
        </div>
      </header>

      {/* 主体：地图在上（用满整宽），详情在下 */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="relative min-h-0 flex-1">
          {loading && (
            <div className="absolute inset-0 flex items-center justify-center text-[12px] tracking-[2px] text-ink-faded">
              LOADING MAP…
            </div>
          )}
          {error && (
            <div className="absolute inset-0 flex items-center justify-center text-[12px] text-ember">
              {error}
            </div>
          )}
          {data && (
            <LibraryMap
              data={data}
              nowPlayingId={nowPlayingId}
              selectedId={seedMode ? null : selected?.track_id ?? null}
              seedIds={basketIds}
              onPick={pick}
            />
          )}
        </div>

        {/* 底部详情栏（横向布局）—— min-h 保证够高，描述换行不截断 */}
        <aside className="map-details min-h-[140px] shrink-0 border-t border-dashed border-rule px-5 py-4">
          {seedMode ? (
            <div className="flex items-start gap-6">
              <div className="w-[220px] shrink-0">
                <div className="text-[10px] tracking-[2px] text-ink-faded">
                  种子篮子 · {basket.size}
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-ink-faded">
                  在地图上点选几首歌当种子（挑相近的点效果最好），再深度推荐曲库外
                  真人共听的相似歌。耗时较长。
                </p>
                <button
                  type="button"
                  disabled={basket.size === 0}
                  onClick={runDeepDiscover}
                  className="mt-3 border border-ember bg-ember px-3 py-1.5 font-mono text-[11px] tracking-[1.5px] text-paper transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  ⊙ 深度推荐{basket.size > 0 ? ` (${basket.size})` : ""}
                </button>
              </div>
              <div className="min-w-0 flex-1 border-l border-dashed border-rule pl-6">
                {basket.size === 0 ? (
                  <div className="py-6 text-[12px] tracking-[1px] text-ink-faded">
                    还没选种子 — 点地图上的点加入篮子，再点一次移出。
                  </div>
                ) : (
                  <ul className="grid grid-cols-2 gap-x-8 gap-y-0.5 lg:grid-cols-3">
                    {[...basket.values()].map((p) => (
                      <li key={p.track_id}>
                        <button
                          type="button"
                          onClick={() => toggleSeed(p)}
                          title="点击移出篮子"
                          className="flex w-full items-baseline justify-between gap-2 py-0.5 text-left transition-colors hover:text-ember"
                        >
                          <span className="min-w-0 flex-1 truncate text-[12px]">
                            <span className="text-ink-faded">{p.artist} · </span>
                            {p.name}
                          </span>
                          <span className="shrink-0 font-mono text-[11px] text-ink-faded">
                            ✕
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          ) : !selected ? (
            <div className="py-6 text-center text-[12px] tracking-[1px] text-ink-faded">
              点击地图上的任意一首歌 — 试听 + 查看 CLAP 最相似的歌
            </div>
          ) : (
            <div className="flex items-start gap-6">
              {/* 选中歌信息 */}
              <div className="w-[300px] shrink-0">
                <div className="text-[10px] tracking-[2px] text-ink-faded">NOW PICKED</div>
                <div className="mt-0.5 truncate text-[15px] font-semibold leading-tight">
                  {selected.name}
                </div>
                {selected.artist && (
                  <div className="truncate text-[12px] text-ink-soft">{selected.artist}</div>
                )}
                {selectedCluster?.name && (
                  <span className="mt-2 inline-block border border-rule px-2 py-0.5 text-[11px] text-ink-soft">
                    ◆ {selectedCluster.name}
                  </span>
                )}
                {selectedCluster?.description && (
                  <div className="mt-1.5 text-[11px] leading-relaxed text-ink-faded">
                    {selectedCluster.description}
                  </div>
                )}
              </div>

              {/* 最近邻（横向 wrap，两列网格铺开） */}
              <div className="min-w-0 flex-1 border-l border-dashed border-rule pl-6">
                <div className="text-[10px] tracking-[2px] text-ink-faded">
                  NEAREST · CLAP COSINE {loadingNbr && "…"}
                </div>
                <ul className="mt-1 grid grid-cols-2 gap-x-8 gap-y-0.5 lg:grid-cols-4">
                  {neighbors.map((n) => (
                    <li key={n.track_id}>
                      <button
                        type="button"
                        onClick={() => pickNeighbor(n)}
                        className="flex w-full items-baseline justify-between gap-2 py-0.5 text-left transition-colors hover:text-ember"
                      >
                        <span className="min-w-0 flex-1 truncate text-[12px]">
                          <span className="text-ink-faded">{n.artist} · </span>
                          {n.name}
                        </span>
                        <span className="shrink-0 font-mono text-[11px] text-ink-faded">
                          {n.similarity.toFixed(2)}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>,
    document.body,
  );
}
