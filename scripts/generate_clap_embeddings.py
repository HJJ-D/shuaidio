"""批量生成 Liked Songs 的 CLAP audio embeddings。

用法（通常在 Berzelius A100 上跑）：
    # 默认从 ./clap_ckpt/music_audioset_epoch_15_esc_90.14.pt 加载权重
    python scripts/generate_clap_embeddings.py --batch-size 64
    # 也可通过环境变量或参数覆盖
    export CLAP_CKPT_PATH=/path/to/music_audioset_epoch_15_esc_90.14.pt

输入：
    data/previews/{track_id}.m4a
    data/spotify_metadata.json

输出：
    data/clap_embeddings.npz
        - track_ids: (N,) string array
        - embeddings: (N, 512) float32

支持断点续传：已存在于 npz 中的 track_id 自动跳过。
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
PREVIEWS_DIR = ROOT_DIR / "data" / "previews"
OUTPUT_PATH = ROOT_DIR / "data" / "clap_embeddings.npz"
DEFAULT_CKPT_PATH = ROOT_DIR / "clap_ckpt" / "music_audioset_epoch_15_esc_90.14.pt"
CHECKPOINT_EVERY = 200  # 每编码 200 首保存一次


def load_existing() -> tuple[list[str], np.ndarray]:
    """加载已有的 embeddings，用于断点续传。"""
    if not OUTPUT_PATH.exists():
        return [], np.zeros((0, 512), dtype=np.float32)
    data = np.load(OUTPUT_PATH, allow_pickle=False)
    return list(data["track_ids"]), data["embeddings"]


def save(track_ids: list[str], embeddings: np.ndarray):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_PATH,
        track_ids=np.array(track_ids, dtype=object).astype(str),
        embeddings=embeddings.astype(np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help=f"CLAP 权重路径（默认 {DEFAULT_CKPT_PATH}，也可用 "
                             "CLAP_CKPT_PATH 环境变量覆盖）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amodel", default="HTSAT-base",
                        help="audio model 骨干，music checkpoint 用 HTSAT-base，"
                             "630k 通用 checkpoint 用 HTSAT-tiny")
    args = parser.parse_args()

    if not METADATA_PATH.exists():
        print(f"找不到 {METADATA_PATH}")
        sys.exit(1)

    with open(METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    tracks = meta["tracks"]

    # 列出所有已下载的预览文件
    available: list[tuple[str, Path]] = []
    for tid in tracks:
        p = PREVIEWS_DIR / f"{tid}.m4a"
        if p.exists() and p.stat().st_size > 0:
            available.append((tid, p))

    print(f"元数据中歌曲: {len(tracks)}")
    print(f"已下载预览: {len(available)}")

    # 断点续传
    existing_ids, existing_emb = load_existing()
    existing_set = set(existing_ids)
    pending = [(tid, p) for tid, p in available if tid not in existing_set]

    print(f"已编码: {len(existing_ids)}")
    print(f"待编码: {len(pending)}")

    if not pending:
        print("\n全部已编码。")
        return

    ckpt_path = args.checkpoint or os.environ.get("CLAP_CKPT_PATH") or str(DEFAULT_CKPT_PATH)
    encoder = CLAPEncoder(checkpoint_path=ckpt_path, amodel=args.amodel)

    all_ids: list[str] = list(existing_ids)
    all_emb_chunks: list[np.ndarray] = [existing_emb] if len(existing_ids) else []

    # 分大批处理 + 每 N 首 checkpoint
    chunk_ids: list[str] = []
    chunk_paths: list[Path] = []

    for i, (tid, p) in enumerate(pending, 1):
        chunk_ids.append(tid)
        chunk_paths.append(p)

        if len(chunk_ids) >= CHECKPOINT_EVERY or i == len(pending):
            print(f"\n编码批次：{len(chunk_ids)} 首 (累计 {i}/{len(pending)})")
            emb = encoder.encode_audio_files(
                chunk_paths, batch_size=args.batch_size, verbose=True
            )
            all_ids.extend(chunk_ids)
            all_emb_chunks.append(emb)

            merged = np.vstack(all_emb_chunks)
            save(all_ids, merged)
            print(f"💾 已保存 {len(all_ids)} 条 embedding 到 {OUTPUT_PATH}")
            all_emb_chunks = [merged]  # 合并后续保存只追加新 chunk
            chunk_ids = []
            chunk_paths = []

    merged = np.vstack(all_emb_chunks) if all_emb_chunks else existing_emb
    print(f"\n{'=' * 50}")
    print(f"完成！共 {len(all_ids)} 条 embedding")
    print(f"维度: {merged.shape}")
    print(f"输出: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
