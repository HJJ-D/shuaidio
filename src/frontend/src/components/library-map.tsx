"use client";

// Phase 6.5 歌单地图 —— 1248 首歌的 CLAP embedding UMAP 2D 投影。
//
// 设计（docs/design/dark-editorial.md §6.4）：正方形散点，簇着色 + 簇名标签，
// 当前播放歌 ember 高亮，hover 显歌名，点击选中（父组件拉最近邻 + 播放）。
//
// 工程要点：
//   - SVG 用容器短边的像素尺寸 + viewBox 1:1 → d3-zoom 缩放对准光标
//   - 数据等比投影（保距离）+ 居中 + 翻转 y
//   - 基础点层 useMemo（不随 zoom/hover 重建）；高亮/簇名分薄层
//   - d3-zoom 只当手势源 → setState transform，DOM 由 React 渲染

import { select } from "d3-selection";
import { zoom as d3zoom, zoomIdentity, type ZoomTransform } from "d3-zoom";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { MapData, MapPoint } from "@/lib/map-client";

// 16 个簇用的分类色板（中深饱和，能在 cream 纸底上显色）
const CLUSTER_COLORS = [
  "#c0392b", "#d35400", "#b7950b", "#1e8449",
  "#117a65", "#1f618d", "#5b2c6f", "#7d3c98",
  "#a93226", "#6e2c00", "#196f3d", "#0e6655",
  "#2c3e50", "#884ea0", "#7d6608", "#cb4335",
];

const PAD = 48; // 投影到正方形时四周留白（像素）

// 颜色对齐 globals.css 主题 token（用常量而非 var()——SVG filter floodColor /
// 属性对 CSS 变量支持不可靠）。改主题时同步这里。
const PAPER = "#d9c9a8"; // --paper：cream 背景，与主面板一致
const GRID = "#4a3826"; // --ink-soft：深棕网格线 / 边框（低透明度下隐约可见）
const INK = "#2a1f15"; // --ink：点描边 + 选中环（near-black 棕）
const EMBER = "#d2521f"; // --ember：橙色强调，必须与主面板 "now playing" 一致
const FRAME = "#d2521f"; // --ember：边框角标（同 EMBER）

export type LibraryMapProps = {
  data: MapData;
  nowPlayingId?: string | null;
  selectedId?: string | null;
  /** 种子篮子里已选中的歌（多选高亮，ember 空心环）。深度推荐选种子模式用。 */
  seedIds?: ReadonlySet<string>;
  /** 点击一个点：父组件负责拉最近邻 + 播放 + 高亮（选种子模式下则是加/移出篮子）。 */
  onPick: (point: MapPoint) => void;
};

export function LibraryMap({ data, nowPlayingId, selectedId, seedIds, onPick }: LibraryMapProps) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [side, setSide] = useState(0); // 正方形边长（像素）
  const [transform, setTransform] = useState<ZoomTransform>(zoomIdentity);
  const [hovered, setHovered] = useState<MapPoint | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  // onPick 用 ref 保持基础点层 memo 稳定（不因父组件重渲染失效）
  const onPickRef = useRef(onPick);
  useEffect(() => {
    onPickRef.current = onPick;
  }, [onPick]);

  // 容器短边 → 正方形边长
  useEffect(() => {
    if (!wrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      setSide(Math.max(0, Math.floor(Math.min(r.width, r.height))));
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  // 数据 → 像素坐标（等比 scale 保距离 + 居中 + flip y）
  const { positions, project } = useMemo(() => {
    if (side <= 0 || data.points.length === 0) {
      return { positions: [], project: (x: number, y: number) => ({ sx: x, sy: y }) };
    }
    const xs = data.points.map((p) => p.x);
    const ys = data.points.map((p) => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const dataW = maxX - minX || 1, dataH = maxY - minY || 1;
    const scale = (side - 2 * PAD) / Math.max(dataW, dataH);
    const offX = (side - dataW * scale) / 2;
    const offY = (side - dataH * scale) / 2;
    const proj = (x: number, y: number) => ({
      sx: offX + (x - minX) * scale,
      sy: offY + (maxY - y) * scale, // SVG y 向下，翻转
    });
    const pos = data.points.map((p) => {
      const { sx, sy } = proj(p.x, p.y);
      return { p, sx, sy };
    });
    return { positions: pos, project: proj };
  }, [data, side]);

  const posById = useMemo(() => {
    const m = new Map<string, { sx: number; sy: number; p: MapPoint }>();
    for (const it of positions) m.set(it.p.track_id, it);
    return m;
  }, [positions]);

  // d3-zoom 手势 → transform state
  useEffect(() => {
    if (!svgRef.current || side <= 0) return;
    const sel = select(svgRef.current);
    const behavior = d3zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.7, 14])
      .on("zoom", (e: { transform: ZoomTransform }) => setTransform(e.transform));
    sel.call(behavior);
    sel.on("dblclick.zoom", null); // 双击不缩放，留给将来交互
    return () => {
      sel.on(".zoom", null);
    };
  }, [side]);

  const k = transform.k;
  const dotR = 3.4; // 数据空间半径（随 zoom 自然放大，便于钻进密集簇）

  // 基础点层：仅依赖 positions，zoom/hover/选中都不重建（性能关键）
  const baseDots = useMemo(
    () =>
      positions.map(({ p, sx, sy }) => (
        <circle
          key={p.track_id}
          cx={sx}
          cy={sy}
          r={dotR}
          fill={CLUSTER_COLORS[p.cluster % CLUSTER_COLORS.length]}
          fillOpacity={0.8}
          stroke={INK}
          strokeWidth={0.4}
          strokeOpacity={0.5}
          style={{ cursor: "pointer" }}
          onMouseEnter={() => setHovered(p)}
          onClick={() => onPickRef.current(p)}
        />
      )),
    [positions],
  );

  // 簇名标签：屏幕空间（用 transform.apply 投影），保持字号恒定
  // TODO(item C, 可选): hover 簇名时把非该簇的点降到 fillOpacity 0.18。
  //   暂跳过——干净实现需改 useMemo 基础点层（逐点切透明会 flicker + 强制重建），
  //   以后用 CSS :not([data-cluster]) + 父层 data 属性的方式做，不动基础层。
  const labels = useMemo(() => {
    return data.clusters
      .filter((c) => c.name)
      .map((c) => {
        const { sx, sy } = project(c.centroid_x, c.centroid_y);
        const [tx, ty] = transform.apply([sx, sy]);
        if (tx < -40 || ty < -10 || tx > side + 40 || ty > side + 10) return null;
        return (
          <text
            key={c.cluster}
            x={tx}
            y={ty}
            textAnchor="middle"
            className="select-none"
            style={{
              fontSize: 13,
              fontWeight: 600,
              fill: "var(--ink)",
              paintOrder: "stroke",
              stroke: "var(--paper)",
              strokeWidth: 3,
              strokeLinejoin: "round",
              pointerEvents: "none",
            }}
          >
            {c.name}
          </text>
        );
      });
  }, [data.clusters, project, transform, side]);

  const nowPos = nowPlayingId ? posById.get(nowPlayingId) : undefined;
  const selPos = selectedId ? posById.get(selectedId) : undefined;
  const hovPos = hovered ? posById.get(hovered.track_id) : undefined;

  const trackCount = data.points.length;
  const clusterCount = data.clusters.length;

  // 渐变 / 网格 / 发光滤镜 —— 定义一次，永不重建
  const defs = useMemo(
    () => (
      <defs>
        <pattern id="lm-grid" width={22} height={22} patternUnits="userSpaceOnUse">
          <path d="M22 0H0V22" fill="none" stroke={GRID} strokeWidth={0.5} opacity={0.1} />
        </pattern>
        <radialGradient id="lm-vignette" cx="46%" cy="48%" r="62%">
          <stop offset="0%" stopColor="#000" stopOpacity={0} />
          <stop offset="70%" stopColor="#000" stopOpacity={0} />
          <stop offset="100%" stopColor="#3a2c18" stopOpacity={0.3} />
        </radialGradient>
        <radialGradient id="lm-warm" cx="44%" cy="46%" r="42%">
          <stop offset="0%" stopColor="#e7d9bd" stopOpacity={0.6} />
          <stop offset="100%" stopColor="#e7d9bd" stopOpacity={0} />
        </radialGradient>
        <filter id="lm-glow" x="-120%" y="-120%" width="340%" height="340%">
          <feDropShadow dx={0} dy={0} stdDeviation={3.5} floodColor={EMBER} floodOpacity={0.9} />
        </filter>
      </defs>
    ),
    [],
  );

  return (
    <div
      ref={wrapRef}
      className="relative flex h-full w-full items-center justify-center"
      onMouseMove={(e) => {
        const rect = wrapRef.current?.getBoundingClientRect();
        if (rect) setCursor({ x: e.clientX - rect.left, y: e.clientY - rect.top });
      }}
      onMouseLeave={() => setHovered(null)}
    >
      {side > 0 && (
        <svg
          ref={svgRef}
          width={side}
          height={side}
          viewBox={`0 0 ${side} ${side}`}
          style={{ display: "block", cursor: "grab", touchAction: "none" }}
        >
          {defs}

          {/* —— 固定背景层（不随 zoom 移动）—— */}
          <rect width={side} height={side} fill={PAPER} />
          <rect width={side} height={side} fill="url(#lm-warm)" pointerEvents="none" />
          <rect width={side} height={side} fill="url(#lm-grid)" pointerEvents="none" />

          {/* —— 缩放世界层（唯一会 pan/scale 的层）—— */}
          <g transform={`translate(${transform.x},${transform.y}) scale(${k})`}>
            <g>{baseDots}</g>

            {/* 高亮薄层（最多 1-3 个圆点） */}
            <g>
              {/* 种子篮子（深度推荐选种子模式）：ember 空心环，多选 */}
              {seedIds &&
                seedIds.size > 0 &&
                [...seedIds].map((id) => {
                  const sp = posById.get(id);
                  if (!sp) return null;
                  return (
                    <circle
                      key={`seed-${id}`}
                      cx={sp.sx}
                      cy={sp.sy}
                      r={6}
                      fill={EMBER}
                      fillOpacity={0.18}
                      stroke={EMBER}
                      strokeWidth={1.5}
                      pointerEvents="none"
                    />
                  );
                })}

              {/* 选中（NOW PICKED）：ink 细环，无 glow，与 ember 解耦 */}
              {selPos && (
                <circle
                  cx={selPos.sx}
                  cy={selPos.sy}
                  r={5.5}
                  fill="none"
                  stroke={INK}
                  strokeWidth={1.3}
                  pointerEvents="none"
                />
              )}

              {/* hover：ember 光环 + 实心点，光环让密集区里的目标无歧义 */}
              {hovPos && (
                <>
                  <circle
                    cx={hovPos.sx}
                    cy={hovPos.sy}
                    r={7}
                    fill="none"
                    stroke={EMBER}
                    strokeWidth={1}
                    filter="url(#lm-glow)"
                    pointerEvents="none"
                  />
                  <circle
                    cx={hovPos.sx}
                    cy={hovPos.sy}
                    r={3.2}
                    fill={EMBER}
                    filter="url(#lm-glow)"
                    pointerEvents="none"
                  />
                </>
              )}

              {/* 当前播放：ember 实心 + glow */}
              {nowPos && (
                <circle
                  cx={nowPos.sx}
                  cy={nowPos.sy}
                  r={3.2}
                  fill={EMBER}
                  filter="url(#lm-glow)"
                  pointerEvents="none"
                />
              )}
            </g>
          </g>

          {/* —— 暗角（压在点之上，但不挡鼠标）—— */}
          <rect width={side} height={side} fill="url(#lm-vignette)" pointerEvents="none" />

          {/* —— 仪表卡边框 + ember 角标 + 等宽标签 —— */}
          <g pointerEvents="none">
            <rect
              x={10}
              y={10}
              width={side - 20}
              height={side - 20}
              fill="none"
              stroke={GRID}
              strokeWidth={0.75}
              opacity={0.35}
            />
            <path
              d={`M10 26V10H26 M${side - 26} 10H${side - 10}V26 M${side - 10} ${side - 26}V${side - 10}H${side - 26} M26 ${side - 10}H10V${side - 26}`}
              fill="none"
              stroke={FRAME}
              strokeWidth={1.4}
              opacity={0.85}
            />
            <text
              x={22}
              y={34}
              fill={FRAME}
              fontFamily="ui-monospace, monospace"
              fontSize={9}
              letterSpacing={2}
            >
              LIBRARY MAP
            </text>
            <text
              x={130}
              y={34}
              fill={GRID}
              fontFamily="ui-monospace, monospace"
              fontSize={9}
              letterSpacing={1.5}
              opacity={0.7}
            >
              {trackCount.toLocaleString()} TRACKS · {clusterCount} CLUSTERS
            </text>
          </g>

          {/* 簇名标签层（屏幕空间，字号恒定） */}
          {labels}
        </svg>
      )}

      {/* hover tooltip（跟随光标） */}
      {hovered && (
        <div
          className="pointer-events-none absolute z-10 max-w-[260px] border border-rule bg-paper px-2 py-1 text-[11px] leading-tight text-ink shadow-sm"
          style={{ left: cursor.x + 12, top: cursor.y + 12, fontFamily: "var(--font-mono, monospace)" }}
        >
          <div className="font-semibold">{hovered.name}</div>
          {hovered.artist && <div className="text-ink-faded">{hovered.artist}</div>}
        </div>
      )}
    </div>
  );
}
