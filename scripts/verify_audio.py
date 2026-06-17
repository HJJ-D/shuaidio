"""抽样验证下载的 .m4a 文件能否被 CLAP 的解码栈正常读取。

用 librosa（CLAP 内部使用的解码库）随机加载 N 个文件，检查：
- 能否正常解码（依赖 ffmpeg / audioread）
- 采样率、时长是否合理（应约 30s）
- 是否全静音 / 损坏

用法：
    python scripts/verify_audio.py            # 默认抽 20 个
    python scripts/verify_audio.py 50
"""

import os
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PREVIEWS_DIR = ROOT_DIR / "data" / "previews"

# 把 imageio-ffmpeg 的静态 ffmpeg 二进制注入 PATH，
# 这样 librosa→audioread 能找到 ffmpeg（Windows 上无需系统安装 ffmpeg）
try:
    import imageio_ffmpeg
    ffmpeg_bin_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PATH"] = ffmpeg_bin_dir + os.pathsep + os.environ.get("PATH", "")
    print(f"[ffmpeg] 使用 imageio-ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")
except ImportError:
    print("[ffmpeg] 未安装 imageio-ffmpeg，依赖系统 PATH 中的 ffmpeg")

try:
    import librosa
    import numpy as np
except ImportError:
    print("缺少依赖：pip install librosa numpy")
    sys.exit(1)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    files = sorted(PREVIEWS_DIR.glob("*.m4a"))
    if not files:
        print(f"没找到任何 .m4a 文件: {PREVIEWS_DIR}")
        sys.exit(1)

    sample = random.sample(files, min(n, len(files)))
    print(f"总计 {len(files)} 个 .m4a 文件，随机抽 {len(sample)} 个验证\n")

    failures = []
    silent = []
    durations = []
    sample_rates = set()

    for i, fp in enumerate(sample, 1):
        try:
            # CLAP 内部用 sr=48000 重采样；这里也用 48000 模拟
            y, sr = librosa.load(str(fp), sr=48000, mono=True)
        except Exception as e:
            err = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            failures.append((fp.name, err))
            print(f"  [{i}/{len(sample)}] {fp.name} ✗ 解码失败: {err}")
            continue

        duration = len(y) / sr
        peak = float(np.abs(y).max()) if len(y) else 0.0
        durations.append(duration)
        sample_rates.add(sr)

        if peak < 1e-4:
            silent.append(fp.name)
            print(f"  [{i}/{len(sample)}] {fp.name} ⚠ 静音 ({duration:.1f}s, peak={peak:.4f})")
        else:
            print(f"  [{i}/{len(sample)}] {fp.name} ✓ {duration:.1f}s peak={peak:.3f}")

    print(f"\n{'=' * 50}")
    print(f"抽样: {len(sample)}")
    print(f"  解码成功: {len(sample) - len(failures)}")
    print(f"  解码失败: {len(failures)}")
    print(f"  静音文件: {len(silent)}")
    if durations:
        print(f"  时长范围: {min(durations):.1f}s ~ {max(durations):.1f}s "
              f"(均值 {sum(durations) / len(durations):.1f}s)")
        print(f"  目标采样率 48000 Hz: {'✓' if sample_rates == {48000} else '⚠'} {sample_rates}")

    if failures:
        print(f"\n失败样例：")
        for name, err in failures[:5]:
            print(f"  {name}: {err}")
        print("\n如果失败提示 'audioread' 或 'ffmpeg'，需要先装 ffmpeg：")
        print("  Windows: choco install ffmpeg  或下载放进 PATH")
        print("  Linux:   apt install ffmpeg")

    if not failures and not silent:
        print("\n✓ 全部通过，可以放心传到 Berzelius 跑 CLAP")


if __name__ == "__main__":
    main()
