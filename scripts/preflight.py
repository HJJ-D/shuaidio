"""MoodDJ preflight / environment doctor — 上手前的环境自检.

Run this right after `cp .env.example .env` and filling in your keys. It checks
everything the data pipeline and backend need *before* you spend time running the
long steps, and prints a fix hint for each problem.

环境自检：克隆并填好 .env 后先跑这个，它会在你花时间跑漫长的数据管线之前，
逐项检查依赖/密钥/数据库/权重是否就绪，并对每个问题给出修复提示。

Usage / 用法:
    python scripts/preflight.py
    python scripts/preflight.py --skip-db     # 跳过 Postgres 连接检查

Exit code 0 = all hard checks passed; non-zero = at least one blocker.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
except Exception:  # pragma: no cover - dotenv missing is itself a finding
    pass

# ---- pretty output ---------------------------------------------------------
OK, WARN, FAIL = "ok", "warn", "fail"
_MARK = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]"}

_results: list[tuple[str, str, str]] = []  # (status, title, hint)


def record(status: str, title: str, hint: str = "") -> None:
    _results.append((status, title, hint))
    line = f"{_MARK[status]}  {title}"
    print(line)
    if hint and status != OK:
        print(f"         → {hint}")


# ---- individual checks -----------------------------------------------------
def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) >= (3, 11):
        record(OK, f"Python {v.major}.{v.minor}.{v.micro}")
    elif (v.major, v.minor) == (3, 10):
        record(
            WARN,
            f"Python {v.major}.{v.minor}.{v.micro} (works; 3.11 recommended / 3.10 可用，推荐 3.11)",
            "The project runs on 3.10. On 3.10 the executor manually propagates the "
            "runnable config (asyncio contextvar auto-propagation is 3.11+); already handled "
            "in code. / 3.10 能跑，代码已对 contextvar 做兜底。",
        )
    else:
        record(
            FAIL,
            f"Python {v.major}.{v.minor} (need >= 3.10 / 需要 3.10+)",
            "Use Python 3.10 or 3.11. / 用 Python 3.10 或 3.11。",
        )


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_python_deps() -> None:
    # (import name, pip hint, hard?)
    deps = [
        ("fastapi", "pip install -e .", True),
        ("spotipy", "pip install -e .", True),
        ("psycopg2", "pip install -e .", True),
        ("langgraph", "pip install -e .", True),
        ("numpy", "pip install -e .", True),
        ("torch", "pip install -e '.[ml]'  (CLAP/embeddings 需要)", True),
        ("laion_clap", "pip install -e '.[ml]'", True),
        ("soundfile", "pip install --force-reinstall 'soundfile>=0.12.1'", True),
        ("librosa", "pip install -e '.[ml]'", True),
        ("sklearn", "pip install -e '.[ml]'  (聚类需要)", True),
        ("umap", "pip install -e '.[ml]'  (2D 地图需要)", True),
        ("imageio_ffmpeg", "pip install -e '.[ml]'  (m4a→wav 解码兜底)", False),
    ]
    missing_hard = []
    for mod, hint, hard in deps:
        if _has_module(mod):
            record(OK, f"import {mod}")
        elif hard:
            record(FAIL, f"import {mod}", hint)
            missing_hard.append(mod)
        else:
            record(WARN, f"import {mod} (optional / 可选)", hint)
    return missing_hard


def check_torch_device() -> None:
    if not _has_module("torch"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            record(OK, f"CUDA GPU available: {name} — embeddings will use GPU")
        else:
            record(
                WARN,
                "No CUDA GPU — CLAP embeddings will run on CPU (slow but works)",
                "~1300 songs may take tens of minutes on CPU. "
                "无 GPU 时 embedding 走 CPU，1300 首约几十分钟。",
            )
    except Exception as e:  # pragma: no cover
        record(WARN, f"torch present but device probe failed: {e}")


def check_ffmpeg() -> None:
    # imageio-ffmpeg ships a bundled binary; that's enough for the pipeline.
    if _has_module("imageio_ffmpeg"):
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            record(OK, f"ffmpeg (bundled via imageio-ffmpeg): {Path(exe).name}")
            return
        except Exception:
            pass
    import shutil

    if shutil.which("ffmpeg"):
        record(OK, "ffmpeg (system) on PATH")
    else:
        record(
            WARN,
            "No ffmpeg found",
            "Needed to decode iTunes .m4a previews for CLAP. "
            "Install imageio-ffmpeg (pip install -e '.[ml]') or system ffmpeg.",
        )


PLACEHOLDERS = {
    "",
    "your_spotify_client_id",
    "your_spotify_client_secret",
    "your_gemini_api_key",
    "your_lastfm_api_key",
    "change_me_in_production",
}


def _val(key: str) -> str:
    return (os.environ.get(key) or "").strip()


def _filled(key: str) -> bool:
    return _val(key) not in PLACEHOLDERS


def check_env_file() -> None:
    if (ROOT_DIR / ".env").exists():
        record(OK, ".env present")
    else:
        record(
            FAIL,
            ".env missing",
            "cp .env.example .env  then fill in your keys. / 复制后填入密钥。",
        )


def check_spotify_env() -> None:
    for key in ("SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI"):
        if _filled(key):
            record(OK, f"{key} set")
        else:
            record(
                FAIL,
                f"{key} not set",
                "Register an app at developer.spotify.com/dashboard. "
                "REDIRECT_URI must match the dashboard exactly "
                "(default http://localhost:8888/callback).",
            )


def check_llm_env() -> None:
    provider = (_val("LLM_PROVIDER") or "openai").lower()
    key_for = {
        "google": "GOOGLE_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "zhipu": "ZHIPUAI_API_KEY",
    }
    if provider not in key_for:
        record(
            FAIL,
            f"LLM_PROVIDER={provider!r} unknown",
            "Use openai / zhipu / google / anthropic.",
        )
        return
    key = key_for[provider]
    if _filled(key):
        record(OK, f"LLM_PROVIDER={provider}, {key} set")
    else:
        record(
            FAIL,
            f"LLM_PROVIDER={provider} but {key} not set",
            f"Fill {key} in .env, or switch LLM_PROVIDER to a provider whose key you have.",
        )


def check_lastfm_env() -> None:
    if _filled("LASTFM_API_KEY"):
        record(OK, "LASTFM_API_KEY set")
    else:
        record(
            WARN,
            "LASTFM_API_KEY not set (optional)",
            "Only the deep_discover recommendation feature needs it. "
            "Free instant key: last.fm/api/account/create",
        )


def check_clap_ckpt() -> None:
    path = _val("CLAP_CKPT_PATH") or str(ROOT_DIR / "clap_ckpt" / "music_audioset_epoch_15_esc_90.14.pt")
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = ROOT_DIR / p
    if p.exists() and p.stat().st_size > 100 * 1024 * 1024:
        size_gb = p.stat().st_size / 1e9
        record(OK, f"CLAP weights present ({size_gb:.1f} GB): {p}")
    elif p.exists():
        record(FAIL, f"CLAP weights at {p} look truncated", "Re-download; the file is ~2.3 GB.")
    else:
        record(
            FAIL,
            f"CLAP weights missing: {p}",
            "Download: huggingface.co/lukewys/laion_clap/resolve/main/"
            "music_audioset_epoch_15_esc_90.14.pt  (~2.3 GB), or set CLAP_CKPT_PATH.",
        )


def check_postgres() -> None:
    if not _has_module("psycopg2"):
        record(WARN, "Skipping Postgres check (psycopg2 not importable)")
        return
    import psycopg2

    host = _val("POSTGRES_HOST") or "localhost"
    port = _val("POSTGRES_PORT") or "5433"
    db = _val("POSTGRES_DB") or "mooddj_db"
    user = _val("POSTGRES_USER") or "mooddj"
    pwd = _val("POSTGRES_PASSWORD") or "change_me_in_production"
    try:
        conn = psycopg2.connect(
            host=host, port=port, dbname=db, user=user, password=pwd, connect_timeout=5
        )
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        conn.close()
        record(OK, f"Postgres reachable at {host}:{port}/{db}")
    except Exception as e:
        record(
            FAIL,
            f"Postgres not reachable at {host}:{port}/{db}",
            f"{type(e).__name__}: {e}. Start it with `docker compose up -d postgres` "
            "and confirm POSTGRES_* in .env match docker-compose.yml.",
        )


# ---- main ------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="MoodDJ environment doctor")
    parser.add_argument("--skip-db", action="store_true", help="skip Postgres connection check")
    args = parser.parse_args()

    print("=" * 64)
    print("MoodDJ preflight — environment doctor / 环境自检")
    print("=" * 64)

    print("\n— Runtime / 运行时 —")
    check_python()
    missing = check_python_deps()
    check_torch_device()
    check_ffmpeg()

    print("\n— Configuration (.env) —")
    check_env_file()
    check_spotify_env()
    check_llm_env()
    check_lastfm_env()
    check_clap_ckpt()

    print("\n— Services —")
    if args.skip_db:
        record(WARN, "Postgres check skipped (--skip-db)")
    else:
        check_postgres()

    fails = [r for r in _results if r[0] == FAIL]
    warns = [r for r in _results if r[0] == WARN]

    print("\n" + "=" * 64)
    print(f"Summary: {len(_results) - len(fails) - len(warns)} ok, {len(warns)} warn, {len(fails)} fail")
    if fails:
        print("\nBlockers to fix before running the pipeline / 跑管线前需修复：")
        for _, title, _hint in fails:
            print(f"  - {title}")
        print("\nFix the above, then re-run:  python scripts/preflight.py")
        sys.exit(1)
    print("\nAll hard checks passed. Next: python scripts/setup_pipeline.py")
    if missing:  # unreachable when fails non-empty, kept for clarity
        sys.exit(1)


if __name__ == "__main__":
    main()
