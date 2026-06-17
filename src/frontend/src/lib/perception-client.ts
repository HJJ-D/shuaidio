// /api/perception/* 端点客户端。

import { API_BASE, type PerceptionAxes } from "./api";

export type QueryPerceptionResult = {
  query: string;
  axes: PerceptionAxes;
};

export async function fetchPerceptionForQuery(
  text: string,
  signal?: AbortSignal,
): Promise<PerceptionAxes> {
  const url = `${API_BASE}/api/perception/query?text=${encodeURIComponent(text)}`;
  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    throw new Error(`perception/query HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as QueryPerceptionResult;
  return data.axes;
}
