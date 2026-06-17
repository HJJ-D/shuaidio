"""抓取 Spotify Liked Songs 元数据的入口脚本。

用法：
    python scripts/fetch_metadata.py

首次运行会打开浏览器进行 Spotify 授权。
授权完成后自动抓取 Liked Songs 的元数据并保存到 data/spotify_metadata.json。
"""

import sys
from pathlib import Path

# 把项目根目录加入 Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.spotify.auth import get_spotify_client
from src.services.spotify.metadata import fetch_all_metadata, save_metadata


def main():
    print("=" * 50)
    print("MoodDJ — Spotify Liked Songs 抓取")
    print("=" * 50)

    # 1. 获取授权客户端
    print("\n[1/2] 连接 Spotify...")
    sp = get_spotify_client()
    user = sp.current_user()
    print(f"  已登录: {user['display_name']} ({user['id']})")

    # 2. 抓取元数据
    print("\n[2/2] 抓取 Liked Songs 元数据...\n")
    data = fetch_all_metadata(sp)

    # 3. 保存
    save_metadata(data)
    print("\n完成！")


if __name__ == "__main__":
    main()
