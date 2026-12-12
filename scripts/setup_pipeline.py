"""MoodDJ one-shot data-pipeline orchestrator — 一键数据管线编排.

Runs every data-prep step in the right order so a newcomer doesn't have to invoke
8+ scripts by hand. Every step is idempotent / resumable, so it's safe to re-run
after a crash or interruption — finished work is skipped.

把整条数据准备管线按正确顺序串起来跑（OAuth → 抓元数据 → iTunes 预览 → 下载 →
CLAP embedding → 入库 → 感知轴 → 打标签 → 聚类 → 命名）。每一步都是幂等/可断点续跑，
中断后重跑会自动跳过已完成的部分。

Usage / 用法:
    python scripts/setup_pipeline.py                 # run preflight then the full pipeline
    python scripts/setup_pipeline.py --list          # list steps and exit
    python scripts/setup_pipeline.py --from embeddings   # resume from a step
    python scripts/setup_pipeline.py --to import         # stop after a step
    python scripts/setup_pipeline.py --only tag,cluster,name
    python scripts/setup_pipeline.py --skip verify-audio
    python scripts/setup_pipeline.py --tag-limit 12  # only tag first 12 songs (quick taste test)
    python scripts/setup_pipeline.py --dry-run       # print the commands, run nothing
    python scripts/setup_pipeline.py --yes           # don't pause for confirmation

The LLM steps (tag, name) use whatever LLM_PROVIDER is set in .env.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
except Exception:
    pass

PY = sys.executable

# Mirror of src/agent/llm.py DEFAULT_MODELS so the LLM steps pick a model that
# matches the configured provider (tag_tracks / name_clusters default to openai).
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "gpt-5.4-mini",
    "google": "gemini-2.5-flash",
    "zhipu": "glm-4-flash",
}


def _llm_args() -> list[str]:
    provider = (os.environ.get("LLM_PROVIDER") or "openai").lower()
    model = DEFAULT_MODELS.get(provider, DEFAULT_MODELS["openai"])
    return ["--provider", provider, "--model", model]


# Each step: (name, human description, list-of-argv builder).
# argv builders take the parsed args so a couple of steps can vary their flags.
def _steps(args: argparse.Namespace) -> list[tuple[str, str, list[str]]]:
    tag_cmd = [PY, "scripts/tag_tracks.py", *_llm_args()]
    if args.tag_limit:
        tag_cmd += ["--limit", str(args.tag_limit)]

    return [
        (
            "auth",
            "Verify Spotify OAuth (opens a browser on first run) / 验证 Spotify 授权（首跑开浏览器）",
            [PY, "-m", "src.services.spotify.auth"],
        ),
        (
            "metadata",
            "Fetch your Liked Songs metadata → data/spotify_metadata.json",
            [PY, "scripts/fetch_metadata.py"],
        ),
        (
            "previews-enrich",
            "Look up 30s iTunes preview URLs for each song",
            [PY, "scripts/enrich_itunes_previews.py"],
        ),
        (
            "previews-download",
            "Download previews → data/previews/{track_id}.m4a",
            [PY, "scripts/download_previews.py"],
        ),
        (
            "verify-audio",
            "Sample-check that previews decode (optional)",
            [PY, "scripts/verify_audio.py"],
        ),
        (
            "embeddings",
            "Generate CLAP audio embeddings (GPU if available, else CPU)",
            [PY, "scripts/generate_clap_embeddings.py", "--batch-size", str(args.batch_size)],
        ),
        (
            "import",
            "Apply DB schema + import metadata/embeddings into Postgres",
            [PY, "scripts/import_tracks.py", "--apply-schema"],
        ),
        (
            "perception",
            "Compute interpretable perception axes (warmth/density/tension/brightness)",
            [PY, "scripts/compute_perception_axes.py", "--apply-schema"],
        ),
        (
            "tag",
            "LLM tags each song (mood/scene/style) — costs API tokens, resumable",
            tag_cmd,
        ),
        (
            "cluster",
            "UMAP → 2D + KMeans clustering for the library map",
            [PY, "scripts/cluster_tracks.py"],
        ),
        (
            "name",
            "LLM names each cluster (cross-cluster differentiated naming)",
            [PY, "scripts/name_clusters.py", *_llm_args()],
        ),
    ]


def _select(steps, args) -> list[tuple[str, str, list[str]]]:
    names = [s[0] for s in steps]

    def idx(name: str) -> int:
        if name not in names:
            sys.exit(f"Unknown step: {name!r}. Valid: {', '.join(names)}")
        return names.index(name)

    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        for w in wanted:
            idx(w)
        chosen = [s for s in steps if s[0] in wanted]
    else:
        start = idx(args.from_step) if args.from_step else 0
        end = idx(args.to) + 1 if args.to else len(steps)
        chosen = steps[start:end]

    if args.skip:
        skip = {s.strip() for s in args.skip.split(",") if s.strip()}
        for s in skip:
            idx(s)
        chosen = [s for s in chosen if s[0] not in skip]
    return chosen


def _run_preflight() -> bool:
    print(">> Running preflight checks first...\n")
    rc = subprocess.run([PY, "scripts/preflight.py"], cwd=ROOT_DIR).returncode
    print()
    return rc == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="MoodDJ data-pipeline orchestrator")
    parser.add_argument("--list", action="store_true", help="list steps and exit")
    parser.add_argument("--from", dest="from_step", metavar="STEP", help="start at this step")
    parser.add_argument("--to", metavar="STEP", help="stop after this step")
    parser.add_argument("--only", metavar="STEPS", help="comma-separated steps to run")
    parser.add_argument("--skip", metavar="STEPS", help="comma-separated steps to skip")
    parser.add_argument("--tag-limit", type=int, default=None, help="only tag first N songs")
    parser.add_argument("--batch-size", type=int, default=32, help="CLAP encode batch size")
    parser.add_argument("--dry-run", action="store_true", help="print commands, run nothing")
    parser.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--skip-preflight", action="store_true", help="don't run preflight first")
    args = parser.parse_args()

    steps = _steps(args)

    if args.list:
        print("Pipeline steps (in order) / 管线步骤（按顺序）:\n")
        for i, (name, desc, _cmd) in enumerate(steps, 1):
            print(f"  {i:>2}. {name:<18} {desc}")
        return

    chosen = _select(steps, args)
    if not chosen:
        sys.exit("No steps selected.")

    print("=" * 72)
    print("MoodDJ data pipeline / 数据管线")
    print("=" * 72)
    print("Will run these steps in order:")
    for name, desc, _cmd in chosen:
        print(f"  - {name:<18} {desc}")
    print()

    if not args.dry_run and not args.skip_preflight:
        if not _run_preflight():
            sys.exit(
                "Preflight found blockers (see above). Fix them, or re-run with "
                "--skip-preflight to bypass."
            )

    if not args.dry_run and not args.yes:
        try:
            ans = input("Proceed? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            sys.exit("Aborted.")

    for i, (name, desc, cmd) in enumerate(chosen, 1):
        printable = " ".join(cmd)
        print("\n" + "-" * 72)
        print(f"[{i}/{len(chosen)}] {name} — {desc}")
        print(f"$ {printable}")
        print("-" * 72)
        if args.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT_DIR).returncode
        dt = time.time() - t0
        if rc != 0:
            print(f"\n!! Step '{name}' failed (exit {rc}) after {dt:.0f}s.")
            print(
                "   It's safe to fix the cause and resume with:\n"
                f"   python scripts/setup_pipeline.py --from {name}"
            )
            sys.exit(rc)
        print(f"\n   done in {dt:.0f}s.")

    if args.dry_run:
        print("\n(dry run — nothing executed)")
        return

    print("\n" + "=" * 72)
    print("Pipeline complete. Start the app:")
    print("  Backend : python run.py")
    print("  Frontend: cd src/frontend && npm install && npm run tauri dev")
    print("=" * 72)


if __name__ == "__main__":
    main()
