"""
Drone Security Analyst Agent - Streamlit prototype.

Two-tier hybrid pipeline:
  Tier 1: OpenCV frame differencing drops static frames before they reach the model.
  Tier 2: gemini flash-lite looks at each remaining frame together with simulated
          telemetry and the last 3 logged events, and returns structured JSON.

Everything the model returns is stored in SQLite (drone_logs.db) so the frame index,
the keyword search and the Q&A chat all read from the same place.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    from google import genai
    from google.genai import types

    GENAI_OK = True
except Exception:  # keeps the offline test suite usable even if the SDK is missing
    genai = None
    types = None
    GENAI_OK = False

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "drone_logs.db")
DEFAULT_VIDEO = BASE_DIR / "drone_parking video.mp4"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Rough price of one frame analysis (image + prompt + JSON reply). It is an
# assumption used only for the "cost saved" card, not a billing figure.
EST_COST_PER_CALL = 0.0006
MEMORY_SIZE = 3
PIXEL_DIFF_THRESHOLD = 25

ZONES = ["Main Gate", "Parking Lot", "Perimeter North", "Warehouse A", "Loading Dock"]
LEVELS = ["NORMAL", "WARNING", "HIGH"]
LEVEL_RANK = {"NORMAL": 0, "WARNING": 1, "HIGH": 2}
LEVEL_COLORS = {"HIGH": "#ff4d4f", "WARNING": "#ffc53d", "NORMAL": "#2ecc71"}
LEVEL_ICON = {"HIGH": "\U0001F534", "WARNING": "\U0001F7E1", "NORMAL": "\U0001F7E2"}
PERSON_WORDS = {
    "person", "persons", "people", "human", "humans", "pedestrian", "pedestrians",
    "intruder", "intruders", "individual", "individuals", "man", "men", "woman",
    "women", "trespasser", "figure",
}

INJECTED_SCENARIO = (
    "One person has been standing almost motionless next to the Main Gate barrier "
    "for several minutes after midnight. Face is covered and they are carrying a bag. "
    "No vehicle is nearby and nobody is scheduled to be on site."
)

SYSTEM_PROMPT = (
    "You are the vision analyst for an autonomous security drone patrolling an industrial "
    "site. For each frame you get telemetry (timestamp, zone, altitude, battery) and the "
    "last few logged events. Describe only what you can actually see. Do not invent "
    "objects. Alert levels: HIGH means an intrusion, weapon, fire, breach, or a person "
    "somewhere they should not be (especially after hours). WARNING means something odd "
    "that needs a second look, such as an unfamiliar vehicle idling or an open gate. "
    "NORMAL means routine activity or nothing of note. Reply with a single JSON object and "
    "nothing else."
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class FatalAPIError(Exception):
    """Bad key, no permission, unknown model. Retrying will not help."""


class ModelOutputError(Exception):
    """The model answered, but not with usable JSON."""

    def __init__(self, message, calls=1):
        super().__init__(message)
        self.calls = calls


# --------------------------------------------------------------------------- #
# SQLite layer
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT,
    video_name TEXT,
    summary TEXT DEFAULT '',
    frames_sampled INTEGER DEFAULT 0,
    frames_skipped INTEGER DEFAULT 0,
    api_calls INTEGER DEFAULT 0,
    api_errors INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    source TEXT,
    frame_idx INTEGER,
    video_sec REAL,
    timestamp TEXT,
    zone TEXT,
    altitude_m REAL,
    battery_pct REAL,
    objects TEXT,
    description TEXT,
    alert_level TEXT,
    alert_message TEXT,
    recommended_action TEXT,
    motion_score REAL,
    rule_triggered INTEGER DEFAULT 0,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_frames_run ON frames(run_id);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_frames_level ON frames(alert_level);
"""

RUN_FIELDS = {"summary", "frames_sampled", "frames_skipped", "api_calls", "api_errors"}


@contextmanager
def db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=DB_PATH):
    with db(db_path) as conn:
        conn.executescript(SCHEMA)


def create_run(db_path, video_name):
    run_id = uuid.uuid4().hex[:8]
    with db(db_path) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, created_at, video_name) VALUES (?, ?, ?)",
            (run_id, datetime.now().isoformat(timespec="seconds"), video_name),
        )
    return run_id


def update_run(db_path, run_id, **fields):
    fields = {k: v for k, v in fields.items() if k in RUN_FIELDS}
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields)
    with db(db_path) as conn:
        conn.execute(f"UPDATE runs SET {cols} WHERE run_id = ?", [*fields.values(), run_id])


def bump_run(db_path, run_id, **deltas):
    deltas = {k: v for k, v in deltas.items() if k in RUN_FIELDS and k != "summary"}
    if not deltas:
        return
    cols = ", ".join(f"{k} = {k} + ?" for k in deltas)
    with db(db_path) as conn:
        conn.execute(f"UPDATE runs SET {cols} WHERE run_id = ?", [*deltas.values(), run_id])


def get_run(db_path, run_id):
    if not run_id:
        return None
    with db(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def latest_run_id(db_path):
    with db(db_path) as conn:
        row = conn.execute("SELECT run_id FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
    return row["run_id"] if row else None


def insert_frame(db_path, rec):
    with db(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO frames (run_id, source, frame_idx, video_sec, timestamp, zone,
               altitude_m, battery_pct, objects, description, alert_level, alert_message,
               recommended_action, motion_score, rule_triggered, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rec["run_id"], rec.get("source", "video"), rec.get("frame_idx"),
                rec.get("video_sec"), rec["timestamp"], rec["zone"],
                rec.get("altitude_m"), rec.get("battery_pct"),
                json.dumps(rec.get("objects", []), ensure_ascii=False).lower(),
                rec.get("description", ""), rec.get("alert_level", "NORMAL"),
                rec.get("alert_message", ""), rec.get("recommended_action", ""),
                rec.get("motion_score"), int(rec.get("rule_triggered", 0)),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        return cur.lastrowid


def _row_to_dict(row):
    d = dict(row)
    try:
        d["objects"] = json.loads(d.get("objects") or "[]")
    except (TypeError, ValueError):
        d["objects"] = []
    return d


def query_frames(db_path, run_id=None, zone=None, level=None, keyword=None,
                 limit=1000, newest_first=False):
    sql = "SELECT * FROM frames WHERE 1=1"
    params = []
    if run_id:
        sql += " AND run_id = ?"
        params.append(run_id)
    if zone and zone != "All":
        sql += " AND zone = ?"
        params.append(zone)
    if level and level != "All":
        sql += " AND alert_level = ?"
        params.append(level)
    if keyword:
        for term in keyword.lower().split():
            like = f"%{term}%"
            sql += (" AND (lower(objects) LIKE ? OR lower(description) LIKE ?"
                    " OR lower(alert_message) LIKE ? OR lower(recommended_action) LIKE ?)")
            params += [like, like, like, like]
    sql += " ORDER BY id " + ("DESC" if newest_first else "ASC") + " LIMIT ?"
    params.append(int(limit))
    with db(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def recent_events(db_path, run_id, n=MEMORY_SIZE):
    rows = query_frames(db_path, run_id=run_id, limit=n, newest_first=True)
    return list(reversed(rows))


def distinct_zones(db_path):
    with db(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT zone FROM frames ORDER BY zone").fetchall()
    return [r["zone"] for r in rows if r["zone"]]


def alert_counts(db_path, run_id):
    with db(db_path) as conn:
        rows = conn.execute(
            "SELECT alert_level, COUNT(*) AS n FROM frames WHERE run_id = ? GROUP BY alert_level",
            (run_id,),
        ).fetchall()
    return {r["alert_level"]: r["n"] for r in rows}


def clear_all(db_path):
    with db(db_path) as conn:
        conn.execute("DELETE FROM frames")
        conn.execute("DELETE FROM runs")


# --------------------------------------------------------------------------- #
# Tier 1: motion filter
# --------------------------------------------------------------------------- #
def prep_gray(frame, width=320):
    h, w = frame.shape[:2]
    if w != width:
        frame = cv2.resize(frame, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


def motion_score(prev_gray, cur_gray):
    """Percent of pixels that changed by more than PIXEL_DIFF_THRESHOLD."""
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return 100.0
    diff = cv2.absdiff(prev_gray, cur_gray)
    _, mask = cv2.threshold(diff, PIXEL_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    return 100.0 * float(np.count_nonzero(mask)) / float(mask.size)


def motion_threshold(sensitivity):
    """Sensitivity 1 needs ~5% of the frame to change, sensitivity 10 needs ~0.5%."""
    return 5.0 / max(1, int(sensitivity))


def is_active(score, sensitivity):
    return score >= motion_threshold(sensitivity)


def encode_jpeg(frame, max_width=768):
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise ValueError("Could not encode frame as JPEG")
    return buf.tobytes()


# --------------------------------------------------------------------------- #
# Telemetry, rules, parsing
# --------------------------------------------------------------------------- #
def make_telemetry(i, video_sec, start_dt):
    return {
        "timestamp": (start_dt + timedelta(seconds=video_sec)).isoformat(timespec="seconds"),
        "zone": ZONES[(i // 3) % len(ZONES)],
        "altitude_m": round(40 + 6 * math.sin(i / 4), 1),
        "battery_pct": round(max(5.0, 100 - 0.9 * i), 1),
    }


def has_person(objects):
    for o in objects or []:
        if PERSON_WORDS & set(re.findall(r"[a-z]+", str(o).lower())):
            return True
    return False


def is_after_hours(timestamp):
    try:
        dt = datetime.fromisoformat(str(timestamp))
    except ValueError:
        return False
    return dt.hour >= 22 or dt.hour < 5


def apply_rules(rec):
    """Deterministic safety net on top of the model. It can raise an alert, never lower one."""
    out = dict(rec)
    out["rule_triggered"] = 0
    if is_after_hours(rec.get("timestamp")) and has_person(rec.get("objects")):
        out["rule_triggered"] = 1
        if LEVEL_RANK.get(out.get("alert_level", "NORMAL"), 0) < LEVEL_RANK["HIGH"]:
            clock = str(rec["timestamp"])[11:16]
            out["alert_level"] = "HIGH"
            out["alert_message"] = f"After-hours intruder: person detected at {rec.get('zone', 'site')} at {clock}."
            out["recommended_action"] = (
                f"Hold position over {rec.get('zone', 'the zone')}, keep the subject in frame, "
                "stream live video and alert the control room to dispatch security."
            )
    return out


def parse_model_json(text):
    if not text or not text.strip():
        raise ValueError("empty response")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in response")
        data = json.loads(cleaned[start:end + 1])
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    return data


def normalize_result(data):
    objs = data.get("objects", [])
    if isinstance(objs, str):
        objs = re.split(r"[,;]", objs)
    elif not isinstance(objs, list):
        objs = []
    clean = []
    for o in objs:
        if isinstance(o, dict):
            o = o.get("name") or o.get("label") or ""
        o = str(o).strip().lower()
        if o and o not in clean:
            clean.append(o)

    level = str(data.get("alert_level", "NORMAL")).strip().upper()
    if level in ("CRITICAL", "SEVERE", "ALERT", "DANGER"):
        level = "HIGH"
    elif level in ("WARN", "MEDIUM", "CAUTION", "ELEVATED"):
        level = "WARNING"
    elif level not in LEVELS:
        level = "NORMAL"

    description = str(data.get("description", "")).strip()[:600] or "No description returned."
    message = str(data.get("alert_message", "")).strip()[:300]
    if not message:
        message = "No anomaly detected." if level == "NORMAL" else "Needs operator review."
    action = str(data.get("recommended_action", "")).strip()[:300] or "Continue patrol."
    return {
        "objects": clean, "description": description, "alert_level": level,
        "alert_message": message, "recommended_action": action,
    }


def fallback_result(reason):
    return {
        "objects": [],
        "description": f"[analysis unavailable] {reason}",
        "alert_level": "NORMAL",
        "alert_message": "Frame not analyzed.",
        "recommended_action": "Re-run analysis for this frame.",
    }


# --------------------------------------------------------------------------- #
# Gemini calls
# --------------------------------------------------------------------------- #
def get_secret_key():
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "") or "")
    except Exception:
        return ""


def _is_fatal(e):
    code = getattr(e, "code", None)
    msg = str(e).lower()
    if code in (401, 403, 404):
        return True
    return any(k in msg for k in ("api key not valid", "api_key_invalid", "invalid api key",
                                  "permission_denied", "unauthenticated"))


def _is_transient(e):
    code = getattr(e, "code", None)
    msg = str(e).lower()
    if code in (429, 500, 502, 503, 504):
        return True
    return any(k in msg for k in ("429", "resource_exhausted", "quota", "rate limit",
                                  "unavailable", "overloaded", "timed out", "timeout", "503"))


def generate_with_retry(client, model, contents, config, max_attempts=4):
    last = None
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as e:  # noqa: BLE001 - SDK raises several exception types
            last = e
            if _is_fatal(e):
                hint = " Check the model name in Advanced settings." if getattr(e, "code", None) == 404 else ""
                raise FatalAPIError(f"{str(e)[:300]}{hint}") from e
            if not _is_transient(e) or attempt == max_attempts - 1:
                break
            time.sleep(min(3 * (2 ** attempt), 30))
    raise last


def _response_text(resp):
    try:
        text = resp.text
    except Exception:
        text = None
    if text:
        return text
    try:
        return "".join(getattr(p, "text", "") or "" for p in resp.candidates[0].content.parts)
    except Exception:
        return ""


def build_prompt(telemetry, memory, scenario_note=None):
    if memory:
        mem = "\n".join(
            f"- {str(m['timestamp'])[11:19]} | {m['zone']} | {m['alert_level']} | {m['description'][:160]}"
            for m in memory
        )
    else:
        mem = "- (nothing logged yet)"
    parts = [
        "TELEMETRY",
        f"Timestamp: {telemetry['timestamp']}",
        f"Zone: {telemetry['zone']}",
        f"Altitude: {telemetry['altitude_m']} m",
        f"Battery: {telemetry['battery_pct']}%",
        "",
        f"LAST {MEMORY_SIZE} LOGGED EVENTS (oldest first)",
        mem,
        "",
    ]
    if scenario_note:
        parts += [
            "There is no camera image for this one. It is a simulated field report from the "
            "operator, so treat it as the observation:",
            scenario_note,
            "",
        ]
    else:
        parts += ["Analyze the attached camera frame.", ""]
    parts += [
        "Return JSON with exactly these keys:",
        '{"objects": [list of short lowercase nouns, e.g. "truck", "person"],',
        ' "description": "one or two plain sentences about what is happening",',
        ' "alert_level": "NORMAL" | "WARNING" | "HIGH",',
        ' "alert_message": "short headline, or No anomaly detected.",',
        ' "recommended_action": "what the drone should do next"}',
    ]
    return "\n".join(parts)


def call_model_for_json(client, model, contents, parse_attempts=2):
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        temperature=0.2,
    )
    last_err = None
    for n in range(1, parse_attempts + 1):
        resp = generate_with_retry(client, model, contents, cfg)
        try:
            return normalize_result(parse_model_json(_response_text(resp))), n
        except ValueError as e:
            last_err = e
    raise ModelOutputError(f"Model returned unusable JSON: {last_err}", calls=parse_attempts)


def analyze_frame(client, model, jpeg, telemetry, memory, scenario_note=None):
    """Returns (result, api_calls_made, error_message_or_None). Only raises FatalAPIError."""
    prompt = build_prompt(telemetry, memory, scenario_note)
    if jpeg is None:
        contents = [prompt]
    else:
        contents = [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt]
    try:
        result, calls = call_model_for_json(client, model, contents)
        return result, calls, None
    except FatalAPIError:
        raise
    except ModelOutputError as e:
        return fallback_result("The model's reply could not be parsed."), e.calls, str(e)
    except Exception as e:  # noqa: BLE001
        reason = "Rate limit or network problem after several retries."
        return fallback_result(reason), 1, f"{type(e).__name__}: {str(e)[:200]}"


def local_summary(rows):
    if not rows:
        return "No frames were analyzed."
    levels = Counter(r["alert_level"] for r in rows)
    objs = Counter(o for r in rows for o in r["objects"])
    top = ", ".join(o for o, _ in objs.most_common(4)) or "no notable objects"
    return (f"Patrol covered {len(rows)} analyzed frames with {levels.get('HIGH', 0)} high and "
            f"{levels.get('WARNING', 0)} warning alerts; most seen: {top}.")


def summarize_run(client, model, rows):
    if not rows:
        return "No frames were analyzed.", 0
    if client is not None:
        lines = "\n".join(
            f"{str(r['timestamp'])[11:19]} {r['zone']} [{r['alert_level']}]: {r['description'][:200]}"
            for r in rows[:120]
        )
        prompt = ("Below is the frame-by-frame log from one drone patrol. Write exactly ONE "
                  "sentence (under 45 words) summarizing what happened and whether anything "
                  "needs attention. Plain text, no preamble.\n\n" + lines)
        try:
            resp = generate_with_retry(client, model, [prompt], types.GenerateContentConfig(temperature=0.3))
            text = " ".join(_response_text(resp).split())
            if text:
                return text, 1
        except Exception:
            pass
    return local_summary(rows), 0


STOPWORDS = {"what", "were", "there", "that", "this", "with", "from", "have", "show", "tell",
             "about", "any", "the", "and", "did", "does", "which", "when", "where", "into"}


def build_log_context(rows, question, cap=250):
    if len(rows) <= cap:
        chosen = rows
    else:
        terms = {t for t in re.findall(r"[a-z]{4,}", question.lower()) if t not in STOPWORDS}
        picked = {}
        for r in rows:
            blob = (" ".join(r["objects"]) + " " + r["description"] + " " + r["zone"]).lower()
            if r["alert_level"] != "NORMAL" or any(t in blob for t in terms):
                picked[r["id"]] = r
        for r in rows[-60:]:
            picked[r["id"]] = r
        chosen = sorted(picked.values(), key=lambda r: r["id"])[-cap:]
    lines = []
    for r in chosen:
        sim = " (simulated)" if r.get("source") == "injected" else ""
        lines.append(
            f"#{r['id']} {str(r['timestamp'])[11:19]} | {r['zone']} | alt {r['altitude_m']}m | "
            f"batt {r['battery_pct']}% | {r['alert_level']}{sim} | objects: "
            f"{', '.join(r['objects']) or 'none'} | {r['description']} | action: {r['recommended_action']}"
        )
    return "\n".join(lines), len(chosen), len(rows)


def answer_question(client, model, question, history, rows):
    if not rows:
        return "Nothing is indexed yet. Run an analysis (or inject the emergency scenario) first."
    context, shown, total = build_log_context(rows, question)
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = (
        f"FRAME LOG ({shown} of {total} indexed frames):\n{context}\n\n"
        f"RECENT CONVERSATION:\n{convo or '(none)'}\n\n"
        f"QUESTION: {question}"
    )
    cfg = types.GenerateContentConfig(
        system_instruction=(
            "You answer questions about a drone security patrol using only the frame log you "
            "are given. Mention frame ids (#12) and clock times when they help. If the log does "
            "not contain the answer, say so plainly instead of guessing. Keep answers short and "
            "concrete."
        ),
        temperature=0.2,
    )
    resp = generate_with_retry(client, model, [prompt], cfg)
    text = _response_text(resp).strip()
    return text or "The model sent back an empty answer. Try rephrasing the question."


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def build_record(run_id, source, frame_idx, video_sec, telemetry, result, score):
    rec = {
        "run_id": run_id, "source": source, "frame_idx": frame_idx, "video_sec": video_sec,
        "motion_score": score, **telemetry, **result,
    }
    return apply_rules(rec)


def run_pipeline(video_path, video_name, client, model, params, ui):
    run_id = create_run(DB_PATH, video_name)
    st.session_state.run_id = run_id
    st.session_state.chat = []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("OpenCV could not open that video. Try re-encoding it as H.264 .mp4.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * params["interval"])))
    expected = max(1, min(params["max_frames"], math.ceil(total / step) if total else params["max_frames"]))
    start_dt = datetime.combine(date.today(), params["start_time"])

    sampled = skipped = api_calls = api_errors = 0
    prev_gray = None
    idx = 0
    last_error = None
    aborted = None

    progress = ui["progress"].progress(0.0, text="Starting...")
    render_metrics(ui["metrics"], run_id)

    try:
        while sampled < params["max_frames"]:
            if not cap.grab():
                break
            if idx % step != 0:
                idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                idx += 1
                continue

            video_sec = idx / fps
            gray = prep_gray(frame)
            score = motion_score(prev_gray, gray)
            active = prev_gray is None or is_active(score, params["sensitivity"])
            prev_gray = gray

            if active:
                telemetry = make_telemetry(sampled, video_sec, start_dt)
                memory = recent_events(DB_PATH, run_id)
                try:
                    result, calls, err = analyze_frame(client, model, encode_jpeg(frame), telemetry, memory)
                except FatalAPIError as e:
                    aborted = str(e)
                    break
                api_calls += calls
                if err:
                    api_errors += 1
                    last_error = err
                insert_frame(DB_PATH, build_record(run_id, "video", sampled, video_sec, telemetry, result, score))
                if params["call_gap"] > 0:
                    time.sleep(params["call_gap"])
            else:
                skipped += 1

            sampled += 1
            idx += 1
            update_run(DB_PATH, run_id, frames_sampled=sampled, frames_skipped=skipped,
                       api_calls=api_calls, api_errors=api_errors)
            progress.progress(min(1.0, sampled / expected),
                              text=f"Sampled {sampled}/{expected} frames  |  skipped {skipped} static")
            render_metrics(ui["metrics"], run_id)
            if active:
                render_logs(ui["logs"], run_id)
    finally:
        cap.release()

    if aborted:
        progress.empty()
        st.error(f"Stopped early: {aborted}")
    else:
        rows = query_frames(DB_PATH, run_id=run_id)
        progress.progress(1.0, text="Writing the summary...")
        summary, extra_calls = summarize_run(client, model, rows)
        update_run(DB_PATH, run_id, summary=summary, api_calls=api_calls + extra_calls)
        progress.empty()
        if last_error:
            st.warning(f"{api_errors} frame(s) could not be analyzed (last error: {last_error}). "
                       "They are logged as 'analysis unavailable'. Raising the pause between API "
                       "calls in Advanced settings usually helps with rate limits.")
        if sampled and not rows:
            st.info("Every sampled frame was static, so nothing was sent to the model. "
                    "Try a higher motion sensitivity.")
    render_metrics(ui["metrics"], run_id)
    render_logs(ui["logs"], run_id)
    render_summary(ui["summary"], run_id)


def inject_emergency(client, model):
    run_id = st.session_state.get("run_id") or create_run(DB_PATH, "Injected scenario")
    st.session_state.run_id = run_id
    memory = recent_events(DB_PATH, run_id)
    battery = memory[-1]["battery_pct"] if memory else 68.0
    telemetry = {
        "timestamp": datetime.combine(date.today(), dtime(0, 1)).isoformat(timespec="seconds"),
        "zone": "Main Gate", "altitude_m": 30.0, "battery_pct": battery,
    }
    result, calls, note = None, 0, None
    if client is not None:
        try:
            result, calls, note = analyze_frame(client, model, None, telemetry, memory,
                                                scenario_note=INJECTED_SCENARIO)
        except FatalAPIError as e:
            note = f"API problem ({str(e)[:120]}). Used the built-in scenario text instead."
            result = None
    else:
        note = "No API key set, so the scenario was logged without a model call."
    if result is None or result["description"].startswith("[analysis unavailable]"):
        result = {
            "objects": ["person", "bag"],
            "description": "Simulated: " + INJECTED_SCENARIO,
            "alert_level": "WARNING",
            "alert_message": "Loitering person at Main Gate after midnight.",
            "recommended_action": "Move closer and confirm identity.",
        }
    if "person" not in result["objects"]:
        result["objects"].insert(0, "person")
    rec = build_record(run_id, "injected", None, None, telemetry, result, None)
    insert_frame(DB_PATH, rec)
    bump_run(DB_PATH, run_id, api_calls=calls)
    return rec, note


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
CSS = """
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #14213d 0%, #0b1220 55%); color: #e6edf7; }
section[data-testid="stSidebar"] { background: #0e1627; border-right: 1px solid #1d2a44; }
section[data-testid="stSidebar"] .stButton button { width: 100%; }
#MainMenu, footer { visibility: hidden; }
.mc-title { font-size: 1.9rem; font-weight: 700; letter-spacing: .02em; margin: 0; color: #f1f6ff; }
.mc-sub { color: #8fa3c4; margin: 2px 0 14px 0; font-size: .92rem; }
.pill { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; margin-right: 6px;
        border: 1px solid #2a3a5c; color: #9fb4d6; background: #111b30; }
.metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 18px 0; }
@media (max-width: 900px) { .metric-grid { grid-template-columns: repeat(2, 1fr); } }
.metric-card { background: #111a2e; border: 1px solid #1f2e4d; border-radius: 12px; padding: 14px 16px; }
.metric-card.alert { border-color: #ff4d4f; box-shadow: 0 0 0 1px rgba(255,77,79,.35) inset; }
.metric-label { color: #8fa3c4; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
.metric-value { font-size: 2rem; font-weight: 700; color: #f1f6ff; line-height: 1.2; }
.metric-sub { color: #6f86ab; font-size: .78rem; }
.log-card { background: #111a2e; border: 1px solid #1f2e4d; border-radius: 10px; padding: 10px 14px; margin-bottom: 10px; }
.log-top { display:flex; justify-content: space-between; align-items:center; gap: 10px; }
.log-meta { color: #8fa3c4; font-size: .8rem; }
.lvl { font-size: .72rem; font-weight: 700; padding: 2px 8px; border-radius: 6px; color: #0b1220; }
.log-desc { margin: 6px 0 4px 0; color: #dbe5f5; font-size: .93rem; }
.log-act { color: #9fb4d6; font-size: .85rem; }
.chip { display:inline-block; font-size: .7rem; padding: 1px 8px; border-radius: 999px; margin-left: 6px;
        background: #2a1517; color: #ff9a9c; border: 1px solid #5c2326; }
.summary-box { background: #0f2238; border: 1px solid #1f4068; border-radius: 12px; padding: 14px 16px; color: #dbe9fb; }
.summary-label { color: #7fb2ff; font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; margin-bottom: 4px; }
.empty { color: #6f86ab; padding: 18px; border: 1px dashed #26375a; border-radius: 10px; text-align: center; }
.badge { display:inline-block; font-weight: 700; font-size: .8rem; padding: 3px 12px; border-radius: 6px; color: #0b1220; }
.badge.pass { background: #2ecc71; } .badge.fail { background: #ff4d4f; }
.test-row { background: #111a2e; border: 1px solid #1f2e4d; border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; }
.test-name { font-weight: 600; color: #f1f6ff; margin-right: 10px; }
.test-detail { color: #8fa3c4; font-size: .85rem; margin-top: 6px; }
"""


def esc(x):
    return html.escape(str(x if x is not None else ""))


def compute_stats(run_id):
    run = get_run(DB_PATH, run_id) if run_id else None
    if not run:
        return {"analyzed": 0, "sampled": 0, "skipped": 0, "high": 0, "warn": 0, "saved": 0.0}
    counts = alert_counts(DB_PATH, run_id)
    return {
        "analyzed": sum(counts.values()),
        "sampled": run["frames_sampled"],
        "skipped": run["frames_skipped"],
        "high": counts.get("HIGH", 0),
        "warn": counts.get("WARNING", 0),
        "saved": run["frames_skipped"] * EST_COST_PER_CALL,
    }


def render_metrics(ph, run_id):
    s = compute_stats(run_id)
    alert_cls = " alert" if s["high"] else ""
    cards = [
        ("Frames Analyzed", s["analyzed"], f"of {s['sampled']} sampled", ""),
        ("Static Frames Skipped", s["skipped"], "dropped by the OpenCV filter", ""),
        ("Active Alerts", s["high"] + s["warn"], f"{s['high']} high, {s['warn']} warning", alert_cls),
        ("Est. API Cost Saved", f"${s['saved']:.4f}", f"assumes ${EST_COST_PER_CALL}/call", ""),
    ]
    body = "".join(
        f'<div class="metric-card{cls}"><div class="metric-label">{lbl}</div>'
        f'<div class="metric-value">{val}</div><div class="metric-sub">{sub}</div></div>'
        for lbl, val, sub, cls in cards
    )
    ph.markdown(f'<div class="metric-grid">{body}</div>', unsafe_allow_html=True)


def log_card_html(r):
    lvl = r["alert_level"]
    color = LEVEL_COLORS.get(lvl, "#2ecc71")
    sim = " &middot; simulated" if r.get("source") == "injected" else ""
    rule = '<span class="chip">after-hours rule</span>' if r.get("rule_triggered") else ""
    objs = esc(", ".join(r["objects"]) or "nothing detected")
    return (
        f'<div class="log-card" style="border-left:4px solid {color}">'
        f'<div class="log-top"><div class="log-meta">{esc(str(r["timestamp"])[11:19])} &middot; '
        f'{esc(r["zone"])} &middot; {esc(r["altitude_m"])} m &middot; {esc(r["battery_pct"])}%{sim}</div>'
        f'<div><span class="lvl" style="background:{color}">{esc(lvl)}</span>{rule}</div></div>'
        f'<div class="log-desc"><b>{esc(r["alert_message"])}</b> {esc(r["description"])}</div>'
        f'<div class="log-meta">Objects: {objs}</div>'
        f'<div class="log-act">Recommended: {esc(r["recommended_action"])}</div></div>'
    )


def render_logs(ph, run_id, limit=40):
    rows = query_frames(DB_PATH, run_id=run_id, limit=limit, newest_first=True) if run_id else []
    if not rows:
        ph.markdown('<div class="empty">No events yet. Run an analysis or inject the emergency scenario.</div>',
                    unsafe_allow_html=True)
        return
    ph.markdown("".join(log_card_html(r) for r in rows), unsafe_allow_html=True)


def render_summary(ph, run_id):
    run = get_run(DB_PATH, run_id) if run_id else None
    text = (run or {}).get("summary") or ""
    if not text:
        text = "The one-line summary shows up here once a run finishes."
    ph.markdown(f'<div class="summary-box"><div class="summary-label">AI summary</div>{esc(text)}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Automated tests (all offline, each uses its own throwaway database)
# --------------------------------------------------------------------------- #
def _test_rec(run_id, zone, level, objects, desc, ts):
    return {
        "run_id": run_id, "source": "video", "frame_idx": 0, "video_sec": 0.0, "timestamp": ts,
        "zone": zone, "altitude_m": 40.0, "battery_pct": 90.0, "objects": objects,
        "description": desc, "alert_level": level, "alert_message": "test",
        "recommended_action": "test", "motion_score": 10.0,
    }


def _temp_db():
    folder = tempfile.mkdtemp(prefix="dronetest_")
    path = os.path.join(folder, "test.db")
    init_db(path)
    return folder, path


def test_object_logging():
    folder, path = _temp_db()
    try:
        raw = ('```json\n{"objects": ["Truck", "Person", "truck"], "description": "A white truck '
               'is parked by the gate.", "alert_level": "warning", "alert_message": "Unscheduled truck", '
               '"recommended_action": "Hover and capture the plate"}\n```')
        data = normalize_result(parse_model_json(raw))
        assert data["objects"] == ["truck", "person"], f"objects came back as {data['objects']}"
        assert data["alert_level"] == "WARNING", f"level came back as {data['alert_level']}"
        run = create_run(path, "unit-test")
        rec = _test_rec(run, "Main Gate", data["alert_level"], data["objects"], data["description"],
                        "2026-01-01T14:00:00")
        insert_frame(path, rec)
        rows = query_frames(path, run_id=run)
        assert len(rows) == 1 and rows[0]["objects"] == ["truck", "person"], "stored objects do not match"
        return True, "Fenced JSON parsed, objects de-duplicated and lowercased, row stored and read back."
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_midnight_intruder_rule():
    base = {"zone": "Main Gate", "alert_level": "NORMAL", "alert_message": "ok",
            "recommended_action": "patrol"}
    night = apply_rules({**base, "timestamp": "2026-01-01T00:01:00", "objects": ["person"]})
    assert night["alert_level"] == "HIGH" and night["rule_triggered"] == 1, "00:01 person was not HIGH"
    late = apply_rules({**base, "timestamp": "2026-01-01T23:00:00", "objects": ["person walking"]})
    assert late["alert_level"] == "HIGH", "23:00 person was not HIGH"
    day = apply_rules({**base, "timestamp": "2026-01-01T14:00:00", "objects": ["person"]})
    assert day["alert_level"] == "NORMAL" and day["rule_triggered"] == 0, "daytime person wrongly escalated"
    truck = apply_rules({**base, "timestamp": "2026-01-01T00:01:00", "objects": ["truck"]})
    assert truck["alert_level"] == "NORMAL", "a truck alone should not trip the person rule"
    keep = apply_rules({**base, "alert_level": "HIGH", "timestamp": "2026-01-01T14:00:00", "objects": []})
    assert keep["alert_level"] == "HIGH", "rule must never lower an alert"
    return True, "Person at 00:01 and 23:00 goes HIGH; daytime person, night truck and existing HIGH are untouched."


def test_frame_index_querying():
    folder, path = _temp_db()
    try:
        run = create_run(path, "unit-test")
        data = [
            ("Main Gate", "HIGH", ["person"], "A person stands at the gate.", "2026-01-01T00:01:00"),
            ("Main Gate", "NORMAL", ["car"], "A car leaves through the gate.", "2026-01-01T14:00:00"),
            ("Parking Lot", "WARNING", ["truck", "car"], "A white truck idles next to two cars.", "2026-01-01T14:02:30"),
            ("Loading Dock", "NORMAL", ["truck"], "A delivery truck is unloading.", "2026-01-01T14:05:00"),
            ("Warehouse A", "NORMAL", [], "Empty yard.", "2026-01-01T14:07:30"),
        ]
        for zone, lvl, objs, desc, ts in data:
            insert_frame(path, _test_rec(run, zone, lvl, objs, desc, ts))
        checks = [
            (len(query_frames(path, run_id=run)), 5, "all rows"),
            (len(query_frames(path, run_id=run, zone="Main Gate")), 2, "zone filter"),
            (len(query_frames(path, run_id=run, level="HIGH")), 1, "alert level filter"),
            (len(query_frames(path, run_id=run, keyword="truck")), 2, "keyword 'truck'"),
            (len(query_frames(path, run_id=run, keyword="white truck")), 1, "two-word keyword"),
            (len(query_frames(path, run_id=run, zone="Main Gate", keyword="car")), 1, "zone + keyword"),
            (len(query_frames(path, run_id=run, keyword="helicopter")), 0, "no-match keyword"),
        ]
        for got, want, label in checks:
            assert got == want, f"{label}: expected {want}, got {got}"
        return True, "Zone, alert level, keyword and combined filters all returned the expected rows."
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_motion_filter():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    small = blank.copy()
    small[100:168, 100:168] = 255          # roughly 2% of the frame
    big = blank.copy()
    big[100:300, 100:300] = 255            # roughly 13% of the frame
    g_blank, g_small, g_big = prep_gray(blank), prep_gray(small), prep_gray(big)

    same = motion_score(g_blank, prep_gray(blank.copy()))
    assert same == 0.0, f"identical frames scored {same}"
    assert not is_active(same, 10), "identical frames should be skipped even at max sensitivity"
    assert motion_score(None, g_blank) == 100.0, "first frame must always be analyzed"
    assert is_active(motion_score(g_blank, g_big), 1), "large change should pass at low sensitivity"
    s = motion_score(g_blank, g_small)
    assert not is_active(s, 1), f"small change ({s:.2f}%) should be skipped at sensitivity 1"
    assert is_active(s, 10), f"small change ({s:.2f}%) should pass at sensitivity 10"
    return True, f"Identical frames skipped, first frame kept, small change ({s:.1f}%) toggles with the slider."


TESTS = [
    ("Object Logging", "Model JSON is parsed, cleaned and stored with its objects.", test_object_logging),
    ("Midnight Intruder Alert Rule", "A person after hours is forced to HIGH; day and non-person cases are not.", test_midnight_intruder_rule),
    ("Frame Index Querying", "SQLite filters by zone, alert level and keyword.", test_frame_index_querying),
    ("Motion Filter Skip Logic", "Static frames are skipped and the sensitivity slider moves the cutoff.", test_motion_filter),
]


def run_test_suite():
    results = []
    for name, blurb, fn in TESTS:
        try:
            ok, detail = fn()
        except AssertionError as e:
            ok, detail = False, f"Assertion failed: {e}"
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append({"name": name, "blurb": blurb, "passed": ok, "detail": detail})
    return results


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Drone Mission Control", page_icon="\U0001F681", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
init_db(DB_PATH)

if "run_id" not in st.session_state:
    st.session_state.run_id = latest_run_id(DB_PATH)
if "chat" not in st.session_state:
    st.session_state.chat = []
if "test_results" not in st.session_state:
    st.session_state.test_results = None

# ---- Sidebar ------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Mission setup")
    secret_key = get_secret_key()
    typed_key = st.text_input("Gemini API key", type="password",
                              placeholder="Paste key, or set GEMINI_API_KEY in secrets")
    api_key = typed_key.strip() or secret_key or os.environ.get("GEMINI_API_KEY", "")
    if secret_key and not typed_key.strip():
        st.caption("Using GEMINI_API_KEY from Streamlit secrets.")

    uploaded = st.file_uploader("Drone video (.mp4)", type=["mp4"])
    default_exists = DEFAULT_VIDEO.exists()
    if uploaded is None and default_exists:
        st.caption("No upload, so drone_video.mp4 from the repo will be used.")
    has_video = uploaded is not None or default_exists

    sensitivity = st.slider("Motion filter sensitivity", 1, 10, 5,
                            help="Higher means smaller changes count as motion, so fewer frames are skipped.")
    st.caption(f"Frame must change by at least {motion_threshold(sensitivity):.2f}% to be analyzed.")
    interval = st.slider("Seconds between sampled frames", 2.0, 3.0, 2.5, 0.5)
    max_frames = st.slider("Max frames to sample", 5, 120, 40, 5,
                           help="Caps run time and API usage on Streamlit Cloud.")
    start_time = st.time_input("Simulated mission clock start", value=dtime(14, 0),
                               help="Set it to 23:30 to watch the after-hours rule fire on real footage.")

    with st.expander("Advanced"):
        model_name = st.text_input("Model", value=DEFAULT_MODEL)
        call_gap = st.number_input("Pause between API calls (s)", min_value=0.0, max_value=10.0,
                                   value=1.0, step=0.5,
                                   help="Raise this if you hit rate limits on the free tier.")

    run_clicked = st.button("Run analysis", type="primary", disabled=not has_video)
    inject_clicked = st.button("Inject Emergency Scenario",
                               help="Logs a loitering person at the Main Gate at 00:01.")
    with st.expander("Maintenance"):
        if st.button("Clear all logs"):
            clear_all(DB_PATH)
            st.session_state.run_id = None
            st.session_state.chat = []
            st.rerun()

client = None
if api_key and GENAI_OK:
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Could not create the Gemini client: {e}")

# ---- Header -------------------------------------------------------------- #
key_pill = "API key set" if client else "no API key"
st.markdown(
    '<p class="mc-title">\U0001F681 Drone Mission Control</p>'
    '<p class="mc-sub">Security analyst agent &middot; OpenCV motion filter into Gemini vision</p>'
    f'<span class="pill">{esc(model_name)}</span><span class="pill">{key_pill}</span>'
    '<span class="pill">SQLite frame index</span>',
    unsafe_allow_html=True,
)
metrics_ph = st.empty()
render_metrics(metrics_ph, st.session_state.run_id)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Live Feed & Summary", "Frame Index & Search", "Agent Q&A Chat", "Automated Test Suite"]
)

# ---- Tab 1 --------------------------------------------------------------- #
with tab1:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### Video feed")
        if uploaded is not None:
            st.video(uploaded.getvalue())
        elif default_exists:
            st.video(str(DEFAULT_VIDEO))
        else:
            st.markdown('<div class="empty">Upload an .mp4 in the sidebar to get started.</div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown("##### Mission summary")
        summary_ph = st.empty()
        render_summary(summary_ph, st.session_state.run_id)
    progress_ph = st.empty()
    st.markdown("##### Live log and alerts")
    logs_ph = st.empty()
    render_logs(logs_ph, st.session_state.run_id)

ui = {"progress": progress_ph, "metrics": metrics_ph, "logs": logs_ph, "summary": summary_ph}

# ---- Actions (run after the placeholders exist so they can update live) --- #
if inject_clicked:
    with st.spinner("Injecting the midnight intruder scenario..."):
        rec, note = inject_emergency(client, model_name)
    render_metrics(metrics_ph, st.session_state.run_id)
    render_logs(logs_ph, st.session_state.run_id)
    if note:
        st.toast(note)
    st.toast(f"Logged: {rec['alert_level']} alert at {rec['zone']}, {rec['timestamp'][11:16]}")

if run_clicked:
    if not GENAI_OK:
        st.error("The google-genai package is not installed. Check requirements.txt.")
    elif client is None:
        st.error("Add a Gemini API key in the sidebar (or in Streamlit secrets) before running.")
    else:
        tmp_path = None
        try:
            if uploaded is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                video_path, video_name = tmp_path, uploaded.name
            else:
                video_path, video_name = str(DEFAULT_VIDEO), DEFAULT_VIDEO.name
            params = {"sensitivity": sensitivity, "interval": interval, "max_frames": max_frames,
                      "start_time": start_time, "call_gap": call_gap}
            run_pipeline(video_path, video_name, client, model_name, params, ui)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

run_id = st.session_state.run_id

# ---- Tab 2 --------------------------------------------------------------- #
with tab2:
    st.markdown("##### Search the frame index")
    c1, c2, c3, c4 = st.columns([2, 2, 3, 2])
    zone_f = c1.selectbox("Zone", ["All"] + sorted(set(ZONES) | set(distinct_zones(DB_PATH))))
    level_f = c2.selectbox("Alert level", ["All"] + LEVELS[::-1])
    kw = c3.text_input("Keyword", placeholder="truck, car, person...")
    current_only = c4.checkbox("Current run only", value=True)
    rows = query_frames(DB_PATH, run_id=run_id if current_only else None, zone=zone_f,
                        level=level_f, keyword=kw.strip(), limit=2000)
    st.caption(f"{len(rows)} matching frame(s)")
    if rows:
        df = pd.DataFrame([{
            "id": r["id"],
            "time": str(r["timestamp"])[11:19],
            "zone": r["zone"],
            "level": f"{LEVEL_ICON.get(r['alert_level'], '')} {r['alert_level']}",
            "objects": ", ".join(r["objects"]),
            "description": r["description"],
            "alert": r["alert_message"],
            "recommended action": r["recommended_action"],
            "alt (m)": r["altitude_m"],
            "battery %": r["battery_pct"],
            "source": r["source"],
        } for r in rows])
        st.dataframe(df, hide_index=True)
        st.download_button("Download results as CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="drone_frame_index.csv", mime="text/csv")
    else:
        st.markdown('<div class="empty">No frames match. Loosen the filters or run an analysis.</div>',
                    unsafe_allow_html=True)

# ---- Tab 3 --------------------------------------------------------------- #
with tab3:
    st.markdown("##### Ask the agent about the patrol")
    st.caption('Answers come from the indexed SQLite log. Try "What vehicles entered the parking lot?" '
               'or "Were there any alerts?"')
    if client is None:
        st.info("Add a Gemini API key in the sidebar to chat with the logs.")
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    question = st.chat_input("Ask about the footage...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if client is None:
                answer = "I need a Gemini API key to answer. Add one in the sidebar."
            else:
                with st.spinner("Checking the logs..."):
                    try:
                        log_rows = query_frames(DB_PATH, run_id=run_id, limit=5000) if run_id else []
                        answer = answer_question(client, model_name, question, st.session_state.chat, log_rows)
                    except FatalAPIError as e:
                        answer = f"The API rejected the request: {e}"
                    except Exception as e:  # noqa: BLE001
                        answer = ("I couldn't get an answer from the model just now (likely a rate limit). "
                                  f"Wait a few seconds and ask again. Details: {type(e).__name__}")
            st.markdown(answer)
        st.session_state.chat.append({"role": "user", "content": question})
        st.session_state.chat.append({"role": "assistant", "content": answer})

# ---- Tab 4 --------------------------------------------------------------- #
with tab4:
    st.markdown("##### Automated test suite")
    st.caption("Runs against throwaway databases and synthetic frames. No API key or video needed.")
    if st.button("Run Test Suite"):
        st.session_state.test_results = run_test_suite()
    results = st.session_state.test_results
    if results:
        passed = sum(1 for r in results if r["passed"])
        st.markdown(f"**{passed} of {len(results)} checks passed**")
        for r in results:
            cls, label = ("pass", "PASS") if r["passed"] else ("fail", "FAIL")
            st.markdown(
                f'<div class="test-row"><span class="test-name">{esc(r["name"])}</span>'
                f'<span class="badge {cls}">{label}</span>'
                f'<div class="test-detail">{esc(r["blurb"])}</div>'
                f'<div class="test-detail">{esc(r["detail"])}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="empty">Press "Run Test Suite" to check the four rules.</div>',
                    unsafe_allow_html=True)
