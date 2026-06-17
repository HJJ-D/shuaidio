"""用自然语言查询 Liked Songs（CLAP 跨模态检索）。

用法：
    python scripts/clap_search.py "像下雨天咖啡馆里会放的歌"
    python scripts/clap_search.py "uplifting electronic music for running" -k 20

需要先跑 scripts/generate_clap_embeddings.py 生成 audio embeddings。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.clap.encoder import CLAPEncoder

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "data" / "spotify_metadata.json"
EMBEDDINGS_PATH = ROOT_DIR / "data" / "clap_embeddings.npz"
DEFAULT_CKPT_PATH = ROOT_DIR / "clap_ckpt" / "music_audioset_epoch_15_esc_90.14.pt"


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(norm, 1e-8, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="自然语言描述，例如 '雨夜公路片配乐'")
    parser.add_argument("-k", "--top-k", type=int, default=10)
    parser.add_argument("--checkpoint", default=None,
                        help=f"CLAP 权重路径（默认 {DEFAULT_CKPT_PATH}，"
                             "也可用 CLAP_CKPT_PATH 环境变量覆盖）")
    parser.add_argument("--amodel", default="HTSAT-base")
    args = parser.parse_args()

    ckpt_path = args.checkpoint or os.environ.get("CLAP_CKPT_PATH") or str(DEFAULT_CKPT_PATH)

    if not EMBEDDINGS_PATH.exists():
        print(f"找不到 {EMBEDDINGS_PATH}")
        print("请先运行 scripts/generate_clap_embeddings.py")
        sys.exit(1)
    if not METADATA_PATH.exists():
        print(f"找不到 {METADATA_PATH}")
        sys.exit(1)

    print(f"加载 embeddings: {EMBEDDINGS_PATH}")
    data = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    track_ids: np.ndarray = data["track_ids"]
    audio_emb: np.ndarray = data["embeddings"]
    print(f"  {len(track_ids)} 首歌, 维度 {audio_emb.shape}")

    audio_emb = l2_normalize(audio_emb, axis=1)

    encoder = CLAPEncoder(checkpoint_path=ckpt_path, amodel=args.amodel)
    text_emb = encoder.encode_text([args.query])[0]
    text_emb = l2_normalize(text_emb, axis=0)

    sims = audio_emb @ text_emb
    top_idx = np.argsort(-sims)[: args.top_k]

    with open(METADATA_PATH, encoding="utf-8") as f:
        tracks = json.load(f)["tracks"]

    print(f"\n查询: {args.query}\n")
    print(f"Top {args.top_k}:")
    for rank, idx in enumerate(top_idx, 1):
        tid = str(track_ids[idx])
        t = tracks.get(tid, {})
        artist = t.get("artists", ["?"])[0]
        name = t.get("name", "?")
        print(f"  {rank:2d}. [{sims[idx]:.3f}] {artist} — {name}")


if __name__ == "__main__":
    main()
