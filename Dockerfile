# MoodDJ 后端镜像（FastAPI + LangGraph + CLAP，GPU/CUDA）
#
# torch 走 PyTorch cu128 wheel —— wheel 自带 CUDA 运行库，宿主只需 NVIDIA 驱动
# + nvidia-container-toolkit（Docker Desktop WSL2 已内置 GPU 直通），故基础镜像
# 用 python:3.11-slim 即可，无需庞大的 nvidia/cuda 基础镜像。
#
# CLAP 权重(2.3GB) 与 data/ 不烘进镜像，运行时由 docker-compose volume 挂载。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/data/.hf_cache

# 系统依赖：ffmpeg(解码 m4a) + libsndfile1(soundfile) + 编译兜底
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libgomp1 \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先装 torch（最大、最稳定的层，单独缓存）—— 版本对齐本地 2.11.0+cu128
RUN pip install --no-cache-dir \
        torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cu128

# 再装其余依赖（改代码不会让这一层失效）
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# 最后拷贝源码（变动最频繁，放最后）
COPY src/ ./src/
COPY run.py ./

EXPOSE 8000

# Linux 下不需要 run.py 的 WindowsSelectorEventLoopPolicy；main.py 已对 win32 做守卫。
# 容器内直接用 uvicorn，无 --reload。
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
