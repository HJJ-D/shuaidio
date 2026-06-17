// 歌单地图数据客户端（Phase 6.5）。
//
// 调后端 /api/clusters/map（整张地图）+ /api/tracks/{id}/neighbors（CLAP 最近邻）。
// 与 src/api/routes/clusters.py 对齐。

import { API_BASE } from "./api";

export type MapPoint = {
  track_id: string;
  name: string;
  artist: string | null;
  x: number;
  y: number;
  cluster: number;
};

export type MapCluster = {
  cluster: number;
  name: string | null;
  description: string | null;
  size: number;
  centroid_x: number;
  centroid_y: number;
};

export type MapData = {
  version: string;
  points: MapPoint[];
  clusters: MapCluster[];
};

export type Neighbor = {
  track_id: string;
  name: string;
  artist: string | null;
  similarity: number;
};

export async function fetchMap(version = "v1"): Promise<MapData> {
  const r = await fetch(`${API_BASE}/api/clusters/map?version=${encodeURIComponent(version)}`);
  if (!r.ok) throw new Error(`fetchMap failed: ${r.status}`);
  return (await r.json()) as MapData;
}

export async function fetchNeighbors(trackId: string, k = 8): Promise<Neighbor[]> {
  const r = await fetch(
    `${API_BASE}/api/tracks/${encodeURIComponent(trackId)}/neighbors?k=${k}`,
  );
  if (!r.ok) throw new Error(`fetchNeighbors failed: ${r.status}`);
  const data = (await r.json()) as { neighbors: Neighbor[] };
  return data.neighbors;
}
