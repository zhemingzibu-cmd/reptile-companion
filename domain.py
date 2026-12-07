"""Confirmed observations, durable memory and deterministic summaries."""
from __future__ import annotations

import io
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOCAL_TZ = timezone(timedelta(hours=8))
KINDS = {"feed": "喂食", "water": "换水", "clean": "清洁", "weight": "称重", "observe": "观察", "memory": "小纪念"}
STAGES = ["暂不确定", "幼体", "亚成体", "成体"]


def now() -> datetime:
    return datetime.now(LOCAL_TZ)


def stamp(value: datetime | None = None) -> str:
    return (value or now()).isoformat(timespec="seconds")


def parse_time(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    return result.replace(tzinfo=LOCAL_TZ) if result.tzinfo is None else result.astimezone(LOCAL_TZ)


def validate_event(raw: dict[str, Any]) -> dict[str, Any]:
    kind = raw.get("kind", "observe")
    if kind not in KINDS:
        raise ValueError("请选择有效的记录类型。")
    occurred = parse_time(str(raw.get("occurred_at") or stamp()))
    if occurred > now() + timedelta(minutes=5):
        raise ValueError("实际发生的记录不能填未来时间。")
    result: dict[str, Any] = {
        "kind": kind, "occurred_at": stamp(occurred),
        "note": str(raw.get("note", "")).strip()[:1200],
        "food": str(raw.get("food", "")).strip()[:60],
        "offered": None, "observed": None, "weight_g": None,
    }
    for field in ("offered", "observed"):
        value = raw.get(field)
        if kind == "feed" and value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or not 0 <= value <= 1000:
                raise ValueError("投喂和已观察进食数量应为 0–1000 的整数；不知道时留空。")
            result[field] = int(value)
    if kind == "feed" and result["offered"] is not None and result["observed"] is not None:
        if result["observed"] > result["offered"]:
            raise ValueError("已观察吃下的数量不能大于本次投喂数量。")
    if kind == "weight":
        value = raw.get("weight_g")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 2000:
            raise ValueError("请填写大于 0、且不超过 2000 克的实测体重。")
        result["weight_g"] = round(float(value), 2)
    if kind in ("observe", "memory") and not result["note"]:
        raise ValueError("请写一句现场观察或想留下的回忆。")
    return result


def brief(event: dict[str, Any]) -> str:
    if event["kind"] == "feed":
        offered = "未知" if event.get("offered") is None else f'{event["offered"]} 只'
        observed = "未确认" if event.get("observed") is None else f'{event["observed"]} 只'
        return f'{event.get("food") or "食物未注明"} · 投喂 {offered} · 观察吃下 {observed}'
    if event["kind"] == "weight":
        return f'实测体重 {event["weight_g"]:g} g'
    return event.get("note", "") or KINDS[event["kind"]]


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else ROOT / "data" / "xiyouji.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS profiles(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, stage TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '', is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events(
                    id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, payload TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1, photo TEXT, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, FOREIGN KEY(profile_id) REFERENCES profiles(id)
                );
                CREATE TABLE IF NOT EXISTS confirmations(
                    token TEXT PRIMARY KEY, event_id TEXT NOT NULL, confirmed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions(
                    id INTEGER PRIMARY KEY, event_id TEXT NOT NULL, payload TEXT NOT NULL,
                    revision INTEGER NOT NULL, changed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS followups(
                    id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, question TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_profile ON events(profile_id);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def profiles(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM profiles ORDER BY is_demo DESC, created_at")]

    def remove_demo_profiles(self) -> int:
        """Remove only legacy demo profiles and their dependent database rows."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            count = db.execute("SELECT COUNT(*) FROM profiles WHERE is_demo=1").fetchone()[0]
            if not count:
                return 0
            demo_events = "SELECT id FROM events WHERE profile_id IN (SELECT id FROM profiles WHERE is_demo=1)"
            db.execute(f"DELETE FROM confirmations WHERE event_id IN ({demo_events})")
            db.execute(f"DELETE FROM revisions WHERE event_id IN ({demo_events})")
            db.execute("DELETE FROM events WHERE profile_id IN (SELECT id FROM profiles WHERE is_demo=1)")
            db.execute("DELETE FROM followups WHERE profile_id IN (SELECT id FROM profiles WHERE is_demo=1)")
            db.execute("DELETE FROM profiles WHERE is_demo=1")
            return count

    def profile(self, profile_id: str) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone()
        if row is None:
            raise ValueError("没有找到这份档案。")
        return dict(row)

    def create_profile(self, name: str, stage: str, notes: str = "", is_demo: bool = False, profile_id: str | None = None) -> str:
        name = name.strip()
        if not name or len(name) > 30 or stage not in STAGES:
            raise ValueError("请填写 1–30 字的名字，并选择生长阶段。")
        profile_id = profile_id or uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO profiles VALUES(?,?,?,?,?,?)", (profile_id, name, stage, notes[:800], int(is_demo), stamp()))
        return profile_id

    def update_profile(self, profile_id: str, name: str, stage: str, notes: str) -> None:
        if not name.strip() or len(name.strip()) > 30 or stage not in STAGES:
            raise ValueError("请核对名字和生长阶段。")
        with self.connect() as db:
            db.execute("UPDATE profiles SET name=?, stage=?, notes=? WHERE id=?", (name.strip(), stage, notes[:800], profile_id))

    def add_followup(self, profile_id: str, question: str) -> str:
        self.profile(profile_id)
        question = question.strip()
        if not question or len(question) > 200:
            raise ValueError("下次想聊的话题请填写 1–200 字。")
        item_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO followups VALUES(?,?,?,0,?)", (item_id, profile_id, question, stamp()))
        return item_id

    def followups(self, profile_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM followups WHERE profile_id=? AND done=0 ORDER BY created_at DESC", (profile_id,))]

    def close_followup(self, profile_id: str, item_id: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE followups SET done=1 WHERE id=? AND profile_id=?", (item_id, profile_id))

    def events(self, profile_id: str, days: int | None = None, query: str = "") -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM events WHERE profile_id=?", (profile_id,)).fetchall()
        results = []
        cutoff = now() - timedelta(days=days) if days is not None else None
        for row in rows:
            event = json.loads(row["payload"])
            event.update(id=row["id"], revision=row["revision"], photo=row["photo"])
            if cutoff and parse_time(event["occurred_at"]) < cutoff:
                continue
            if query and query.casefold() not in (event.get("note", "") + event.get("food", "") + KINDS[event["kind"]]).casefold():
                continue
            results.append(event)
        return sorted(results, key=lambda e: (e["occurred_at"], e["id"]), reverse=True)

    def event(self, profile_id: str, event_id: str) -> dict[str, Any]:
        for event in self.events(profile_id):
            if event["id"] == event_id:
                return event
        raise ValueError("记录不属于当前宠物，或已不存在。")

    def commit(self, profile_id: str, draft: dict[str, Any], photo: str | None = None) -> str:
        """Called by the human confirmation UI, never exposed as an LLM tool."""
        self.profile(profile_id)
        if draft.get("profile_id") != profile_id:
            raise ValueError("草稿属于另一份档案，请重新生成。")
        token = draft.get("token")
        if not isinstance(token, str) or not token:
            raise ValueError("缺少确认标记，请重新生成草稿。")
        event = validate_event(draft["event"])
        payload = json.dumps(event, ensure_ascii=False)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            confirmed = db.execute("SELECT event_id FROM confirmations WHERE token=?", (token,)).fetchone()
            if confirmed:
                return confirmed["event_id"]
            event_id = draft.get("target_id") or uuid.uuid4().hex
            if draft.get("target_id"):
                row = db.execute("SELECT * FROM events WHERE id=? AND profile_id=?", (event_id, profile_id)).fetchone()
                if row is None or row["revision"] != draft.get("expected_revision"):
                    raise ValueError("这条记录已有更新，请刷新后重新编辑。")
                db.execute("INSERT INTO revisions(event_id,payload,revision,changed_at) VALUES(?,?,?,?)", (event_id, row["payload"], row["revision"], stamp()))
                db.execute("UPDATE events SET payload=?, revision=revision+1, photo=?, updated_at=? WHERE id=?", (payload, photo or row["photo"], stamp(), event_id))
            else:
                db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)", (event_id, profile_id, payload, 1, photo, stamp(), stamp()))
            db.execute("INSERT INTO confirmations VALUES(?,?,?)", (token, event_id, stamp()))
        return event_id

    def export(self, profile_id: str) -> dict[str, Any]:
        return {"format_version": 1, "exported_at": stamp(), "profile": self.profile(profile_id), "events": self.events(profile_id), "followups": self.followups(profile_id)}


def make_draft(profile_id: str, event: dict[str, Any], target: dict[str, Any] | None = None) -> dict[str, Any]:
    draft = {"token": uuid.uuid4().hex, "profile_id": profile_id, "event": validate_event(event)}
    if target:
        draft.update(target_id=target["id"], expected_revision=target["revision"])
    return draft


def statistics(events: list[dict[str, Any]], days: int = 7, anchor: date | None = None) -> dict[str, Any]:
    if not 1 <= days <= 90:
        raise ValueError("统计范围应为 1–90 天。")
    today = anchor or now().date()
    start = today - timedelta(days=days - 1)
    selected = [e for e in events if start <= parse_time(e["occurred_at"]).date() <= today]
    feeds = [e for e in selected if e["kind"] == "feed"]
    weights = sorted([e for e in selected if e["kind"] == "weight"], key=lambda e: e["occurred_at"])
    return {
        "from": str(start), "to": str(today), "days": days, "records": len(selected),
        "recorded_days": len({parse_time(e["occurred_at"]).date() for e in selected}),
        "feed_records": len(feeds), "offered_known_total": sum(e["offered"] for e in feeds if e.get("offered") is not None),
        "observed_known_total": sum(e["observed"] for e in feeds if e.get("observed") is not None),
        "unknown_observation_records": sum(e.get("observed") is None for e in feeds),
        "weight_change_g": round(weights[-1]["weight_g"] - weights[0]["weight_g"], 2) if len(weights) >= 2 else None,
        "weight_measurements": len(weights),
        "interpretation": "进食总数仅代表已观察到的数量；没有记录不代表未照护，观察到部分进食不等于整餐最终食量。不同食物的只数不能直接代表营养摄入。",
    }


def save_photo(data: bytes, profile_id: str, folder: Path | None = None) -> str:
    from PIL import Image, ImageOps
    if len(data) > 15 * 1024 * 1024:
        raise ValueError("照片请小于 15 MB。")
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1800, 1800))
        relative = f'photos/{uuid.uuid4().hex}.jpg'
        destination = (folder or ROOT / "data") / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="JPEG", quality=88)
    return relative


