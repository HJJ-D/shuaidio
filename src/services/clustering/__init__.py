"""聚类 / 歌单地图相关服务。

- placement：把新收藏歌增量放进已有地图（不重算 UMAP）。
  全量重建仍走 scripts/cluster_tracks.py。
"""

from src.services.clustering.placement import place_tracks_in_map

__all__ = ["place_tracks_in_map"]
