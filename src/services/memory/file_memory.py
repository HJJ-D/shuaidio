"""Build the scene notes and confirmed profile from archived evidence."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from src.db.connection import ROOT_DIR, conn_ctx

log = logging.getLogger(__name__)
_rebuild_lock = threading.Lock()
_dirty = threading.Event()
_dirty.set()
_command_results: dict[str, str] = {}

_SCENES = {
    "低落": r"心情(?:不太好|不好|很差|低落)|难过|低落|伤心|郁闷|沮丧|sad|downhearted",
    "开心": r"开心|高兴|好心情|快乐|兴奋|happy|joyful",
    "疲惫": r"累了|好累|疲惫|困了|tired|exhausted",
    "紧张": r"焦虑|紧张|压力(?:很|太)?大|anxious|stressed",
    "工作学习": r"工作|加班|学习|写代码|赶作业|coding|study|focus",
    "运动": r"运动|跑步|健身|锻炼|workout|running",
    "睡前": r"睡前|睡觉|助眠|入睡|bedtime",
    "音乐氛围": r"想听|来点|推荐|放点|找首|给我放|play|music",
}
_MOODS = {"低落", "开心", "疲惫", "紧张"}
_MUSIC_MOOD = re.compile(
    r"(?:想听|要听|找|推荐|放|来点)[^，。！？]{0,25}(?:悲伤|伤感|难过|开心|快乐)"
)
_GOAL_TEXT = re.compile(r"(?:想听|要听|希望|推荐|找点|放|来点|深度推荐[：:])\s*([^。！？]+)")
_GOALS = {
    "安静": r"安静|舒缓|放松|轻柔|轻一点|calm|quiet|gentle",
    "振奋": r"振奋|有劲|提神|热闹|兴奋|动感|upbeat|energetic",
    "陪伴低落": r"悲伤|伤感|难过|忧郁|sad|melanchol",
    "纯音乐": r"纯音乐|无歌词|没人声|instrumental",
}
_REFERENCE = re.compile(r"上次|之前|以前|这种感觉|那种感觉|last time", re.IGNORECASE)
_CHANGE_STYLE = re.compile(
    r"换(?:个|一种|点|别的).{0,10}(?:风格|类型|口味|路子)|不一样|different", re.I
)
_CONFIRM = re.compile(r"^\s*(?:请)?(?:帮我)?记住[，：:、\s]*(.+)$", re.DOTALL)
_STANDING = re.compile(r"^\s*(?:以[后後]|今后|今後|从今以后|从现在起)(?:\s*|[，,])(.+)$", re.DOTALL)
_RULE = re.compile(r"默认|每次|别再|别放|不要|优先|都(?:放|推荐|听)|一直")
_SCOPE = re.compile(r"^(?:以后[，,\s]*)?([^，。！？,]{1,24}?(?:的时候|时|期间))")
_REVOKE = re.compile(
    r"^\s*(?:请|帮我)?(?:忘掉|撤回|取消记忆|别再参考|记错了[，,]?)\s*[：:]?\s*(.+)$", re.DOTALL
)
_ENTRY_DATA = re.compile(r"^<!-- evidence: (\{.*\}) -->$", re.MULTILINE)


def memory_directory() -> Path:
    return Path(os.environ.get("MOODDJ_MEMORY_DIR") or ROOT_DIR / "data" / "memory")


def scene_names(message: str) -> list[str]:
    if _MUSIC_MOOD.search(message):
        # 「我想听悲伤的歌」只说明音乐目标；同句明确自述仍可归入状态场景。
        message = _MUSIC_MOOD.sub("想听", message)
    matches = [name for name, pattern in _SCENES.items() if re.search(pattern, message, re.I)]
    return [name for name in matches if name != "音乐氛围"] or matches


def music_goals(message: str) -> set[str]:
    goal = _GOAL_TEXT.search(message)
    if not goal:
        return set()
    return {name for name, pattern in _GOALS.items() if re.search(pattern, goal[1], re.I)}


def memory_command(text: str) -> tuple[str, str] | None:
    if match := _REVOKE.match(text):
        return "revoke", match[1].strip()
    if match := _CONFIRM.match(text):
        if value := match[1].strip():
            if not re.match(r"了吗|了么|没|[？?]", value):
                return "confirm", value
    if (match := _STANDING.match(text)) and _RULE.search(match[1]):
        return "confirm", text.strip()
    return None


def mark_memory_dirty() -> None:
    _dirty.set()


def _write(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_evidence(cur):
    cur.execute("""
        SELECT id, thread_id, content, created_at
        FROM chat_messages WHERE role = 'user' ORDER BY created_at, id
    """)
    messages = cur.fetchall()
    cur.execute("""
        SELECT p.context_id, p.id, p.track_id, t.name, p.completion_ratio, p.end_reason
        FROM play_history p JOIN tracks t USING (track_id)
        WHERE p.context_id IS NOT NULL ORDER BY p.started_at, p.id
    """)
    plays = defaultdict(list)
    for context, *play in cur.fetchall():
        plays[context].append(play)
    cur.execute("""
        SELECT COALESCE(p.context_id, e.context_id), e.id, e.track_id, t.name, e.action
        FROM user_events e JOIN tracks t USING (track_id)
        LEFT JOIN play_history p
            ON p.play_instance_id = e.play_instance_id AND p.track_id = e.track_id
        WHERE COALESCE(p.context_id, e.context_id) IS NOT NULL
          AND e.action IN ('like', 'unlike', 'dislike')
        ORDER BY e.created_at, e.id
    """)
    actions = defaultdict(list)
    for context, *action in cur.fetchall():
        actions[context].append(action)
    return messages, plays, actions


def _rule_key(value: str) -> str:
    return re.sub(r"[\s，。！？、,.!?：:]+", "", value).lower()


def _quoted(value: str, limit: int = 320) -> str:
    text = " ".join(value.split())
    return json.dumps(text[:limit] + ("…" if len(text) > limit else ""), ensure_ascii=False)


def _render(messages, plays, actions) -> tuple[dict[str, list[str]], str, dict[str, str]]:
    scenes: dict[str, list[str]] = defaultdict(list)
    confirmed: dict[str, tuple[str, str, str]] = {}
    results: dict[str, str] = {}
    withdrawn: set[str] = set()
    latest_mood = {}
    zone = ZoneInfo(os.environ.get("LONG_TERM_MEMORY_TIMEZONE", "Asia/Shanghai"))
    for message_id, thread_id, text, created_at in messages:
        tags = scene_names(text)
        command, value = memory_command(text) or (None, "")
        if command == "revoke":
            target = _rule_key(value)
            matches = [
                key
                for key, (rule, identifier, _) in confirmed.items()
                if target and (target == identifier or target in _rule_key(rule))
            ]
            if target in {"上一条", "刚才那条"}:
                matches = list(confirmed)[-1:]
            if len(matches) == 1:
                _, source, _ = confirmed.pop(matches[0])
                withdrawn.add(source)
                results[message_id] = "这条偏好已撤回，之后推荐会按当前偏好来。"
            else:
                results[message_id] = "我没能定位到唯一的偏好。你可以告诉我想撤回的原话。"
            continue
        rule = value if command == "confirm" else None
        inherited_mood = None
        if moods := [name for name in tags if name in _MOODS and not _REFERENCE.search(text)]:
            latest_mood[thread_id] = (moods, message_id, text, created_at)
        elif tags or message_id in plays or message_id in actions:
            previous_mood = latest_mood.get(thread_id)
            if previous_mood and created_at - previous_mood[3] <= timedelta(hours=1):
                moods, source, previous_text, _ = previous_mood
                tags = [*moods, *(name for name in tags if name != "音乐氛围")]
                inherited_mood = (
                    f"- 同一对话中的状态 {_quoted(previous_text)}（`message:{source}`）"
                )
        if rule:
            scope = _SCOPE.match(rule)
            key = _rule_key(scope[1]) if scope and "默认" in rule else _rule_key(rule)
            if previous := confirmed.pop(key, None):
                withdrawn.add(previous[1])
            confirmed[key] = (rule, message_id, tags[0] if tags else "通用")
            results[message_id] = f"记住了。{rule}"
        if rule or message_id in plays or message_id in actions:
            tags = tags or ["通用"]
        if not tags:
            continue

        evidence = [f"- 用户原话摘录 {_quoted(text)}（`message:{message_id}`）"]
        if inherited_mood:
            evidence.append(inherited_mood)
        positive: set[str] = set()
        for event_id, track_id, name, ratio, reason in plays.get(message_id, ()):
            outcome = "主动跳过" if reason == "skip" else "播放记录"
            if ratio is not None:
                outcome += f"，进度 {ratio:.0%}"
                if ratio >= 0.9 and reason != "skip":
                    positive.add(track_id)
            evidence.append(f"- {outcome} {_quoted(name, 100)}（`play_history:{event_id}`）")
        for event_id, track_id, name, action in actions.get(message_id, ()):
            label = {"like": "收藏", "unlike": "取消收藏", "dislike": "明确不喜欢"}[action]
            if action == "like":
                positive.add(track_id)
            else:
                positive.discard(track_id)
            evidence.append(f"- {label} {_quoted(name, 100)}（`user_events:{event_id}`）")
        local_time = created_at.astimezone(zone)
        metadata = json.dumps(
            {
                "positive": sorted(positive),
                "goals": sorted(music_goals(text)),
                "session_day": f"{thread_id}:{local_time.date()}",
            },
            ensure_ascii=False,
        )
        entry = "\n".join(
            [
                f"## {local_time.isoformat(timespec='microseconds')} · {message_id}",
                *evidence,
                f"<!-- evidence: {metadata} -->",
            ]
        )
        for name in tags:
            scenes[name].append(entry)

    profile = "# 已确认的用户画像\n"
    for value, message_id, scene in reversed(list(confirmed.values())):
        line = f"\n- {_quoted(value)}（[出处](scenes/{scene}.md)，`message:{message_id}`）\n"
        if len(profile) + len(line) > 2000:
            break
        profile += line
    for name, entries in scenes.items():
        scenes[name] = [
            entry
            for entry in entries
            if entry.split("\n", 1)[0].rsplit(" · ", 1)[-1] not in withdrawn
        ]
    return scenes, profile, results


def refresh_file_memory(*, force: bool = False) -> None:
    global _command_results
    with _rebuild_lock:
        if not force and not _dirty.is_set():
            return
        _dirty.clear()
        try:
            with conn_ctx(register_pgvector=False) as conn, conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(74206902)")
                scenes, profile, results = _render(*_read_evidence(cur))
                root = memory_directory()
                for name, entries in scenes.items():
                    content = f"# {name}\n\n" + "\n\n".join(entries) + "\n"
                    _write(root / "scenes" / f"{name}.md", content)
                _write(root / "profile.md", profile)
            _command_results = results
        except Exception:
            _dirty.set()
            raise


def recall_file_memory(text: str, context_id: str, previous_texts: list[str]) -> dict:
    refresh_file_memory()
    root = memory_directory()
    profile = (root / "profile.md").read_text(encoding="utf-8").strip()
    tags = scene_names(text)
    goals = music_goals(text)
    if (not tags or tags == ["音乐氛围"]) and (_REFERENCE.search(text) or goals):
        for prior in previous_texts:
            if names := [name for name in scene_names(prior) if name != "音乐氛围"]:
                tags = names
                break
    excerpts: list[str] = []
    positive: Counter[str] = Counter()
    seen: set[str] = set()
    positive_sessions: set[str] = set()
    entries: list[str] = []
    for name in tags:
        path = root / "scenes" / f"{name}.md"
        if path.is_file():
            entries.extend(path.read_text(encoding="utf-8").split("\n## ")[1:])
    for entry in sorted(entries, reverse=True):
        heading, _, content = entry.partition("\n")
        identifier = heading.rsplit(" · ", 1)[-1]
        if identifier == context_id or identifier in seen:
            continue
        seen.add(identifier)
        evidence = _ENTRY_DATA.search(content)
        if evidence and len(seen) <= 12:
            metadata = json.loads(evidence[1])
            if not goals or goals.intersection(metadata["goals"]):
                ids = metadata["positive"]
                positive.update(ids)
                if ids:
                    positive_sessions.add(metadata["session_day"])
        if len(excerpts) < 3:
            excerpts.append(f"## {heading}\n" + _ENTRY_DATA.sub("", content).strip()[:900])
        if len(seen) == 12:
            break
    seed_ids = [track for track, _ in positive.most_common(5)]
    if len(positive_sessions) < 2 or _CHANGE_STYLE.search(text) or tags == ["音乐氛围"]:
        seed_ids = []
    return {
        "memory_profile": profile if "\n- " in profile else "",
        "scene_memory": "\n".join(excerpts),
        "scene_seed_ids": seed_ids,
        "memory_reply": _command_results.get(context_id),
        "long_term_memories": [],
    }


async def maintain_file_memory() -> None:
    while True:
        try:
            await asyncio.to_thread(refresh_file_memory)
        except Exception:
            log.exception("场景记忆归纳失败，将重试")
        await asyncio.sleep(30)
