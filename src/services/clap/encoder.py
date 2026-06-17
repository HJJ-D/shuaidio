"""CLAP audio/text embedding 封装。

默认使用 music_audioset_epoch_15_esc_90.14.pt（HTSAT-base 骨干，
music + audioset 上预训练，ESC-50 上 90.14% zero-shot 准确率）。

下载链接（在 Berzelius 上）：
    wget https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt

通过环境变量 CLAP_CKPT_PATH 指定权重路径，或在构造时传入。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    import laion_clap
except ImportError:
    laion_clap = None


class CLAPEncoder:
    """CLAP 模型封装：音频/文本编码到同一 512 维空间。"""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        amodel: str = "HTSAT-base",
        enable_fusion: bool = False,
        device: Optional[str] = None,
    ):
        if laion_clap is None:
            raise ImportError("laion-clap 未安装。pip install laion-clap")
        if torch is None:
            raise ImportError("torch 未安装。")

        if checkpoint_path is None:
            checkpoint_path = os.environ.get("CLAP_CKPT_PATH")
        if not checkpoint_path:
            raise ValueError(
                "未指定 CLAP checkpoint 路径。请设置环境变量 CLAP_CKPT_PATH "
                "或在构造时传入 checkpoint_path 参数。"
            )

        self.checkpoint_path = str(Path(checkpoint_path).expanduser())
        self.amodel = amodel
        self.enable_fusion = enable_fusion
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        print(f"[CLAP] 加载模型: {self.checkpoint_path} (device={self.device})")
        self._model = laion_clap.CLAP_Module(
            enable_fusion=self.enable_fusion,
            amodel=self.amodel,
            device=self.device,
        )
        self._model.load_ckpt(self.checkpoint_path)
        print(f"[CLAP] 模型已加载")

    def encode_audio_files(
        self,
        paths: list[str | Path],
        batch_size: int = 32,
        verbose: bool = True,
    ) -> np.ndarray:
        """批量编码音频文件，返回 (N, 512) float32 numpy 数组。

        laion-clap 内部会自动重采样到 48kHz、裁剪/补齐到 10s。
        """
        self._ensure_loaded()
        paths_str = [str(p) for p in paths]
        chunks = []

        for i in range(0, len(paths_str), batch_size):
            batch = paths_str[i : i + batch_size]
            with torch.no_grad():
                emb = self._model.get_audio_embedding_from_filelist(
                    x=batch, use_tensor=False
                )
            chunks.append(emb)
            if verbose:
                print(f"  [CLAP audio] {min(i + batch_size, len(paths_str))}/{len(paths_str)}")

        return np.vstack(chunks).astype(np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """编码文本列表，返回 (N, 512) float32 numpy 数组。"""
        self._ensure_loaded()
        with torch.no_grad():
            emb = self._model.get_text_embedding(x=texts, use_tensor=False)
        return emb.astype(np.float32)
