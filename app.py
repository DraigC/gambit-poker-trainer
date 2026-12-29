"""Gambit Bot-Exploit Trainer — Flask API server and static router."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from engine.equity import (
    EquityValidationError,
    evaluate_equity_request,
    normalize_card,
    validate_equity_request,
)
from engine.exploits import (
    ARCHETYPES,
    BOT_TYPES,
    equity_tier,
    get_exploit,
    get_meta,
)

# ---------------------------------------------------------------------------
# Paths & Flask setup
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
HANDS_FILE = STORAGE_DIR / "hands.json"

RECENT_HAND_LIMIT = 20
MAX_ABS_BB_DELTA = 1_000_000.0

app = Flask(__name__, template_folder="templates")
app.json.sort_keys = False
app.config["JSON_SORT_KEYS"] = False
app.config["TEMPLATES_AUTO_RELOAD"] = True  # pick up index.html edits without a restart


# ---------------------------------------------------------------------------
# Persistent hand log (atomic file writes, thread-safe)
# ---------------------------------------------------------------------------

_STORE_LOCK = threading.Lock()


def _atomic_write_hands(hands: list[dict[str, Any]]) -> None:
    """Write the hand log atomically: temp file in the same dir + os.replace."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hands-", suffix=".tmp", dir=str(STORAGE_DIR))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(hands, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, HANDS_FILE)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _ensure_storage() -> None:
    """Auto-initialise storage/hands.json as [] when missing."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    if not HANDS_FILE.exists():
        _atomic_write_hands([])


def _read_hands() -> list[dict[str, Any]]:
    """Load the hand log (caller must hold ``_STORE_LOCK``).

    Missing file -> initialise as [].  Corrupt file -> keep a timestamped
    backup next to the log and re-initialise as [] so the app stays usable.
    """
    _ensure_storage()
    try:
        with HANDS_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = STORAGE_DIR / f"hands.corrupt-{stamp}.json"
        try:
            if HANDS_FILE.exists():
                os.replace(HANDS_FILE, backup)
        except OSError:
            pass
        _atomic_write_hands([])
        return []
    if not isinstance(data, list):
        _atomic_write_hands([])
        return []
    return [h for h in data if isinstance(h, dict)]


# ---------------------------------------------------------------------------
# Hand payload validation & aggregation
# ---------------------------------------------------------------------------

class HandValidationError(ValueError):
    """Raised when a POST /api/hands payload is invalid."""


def validate_hand_payload(payload: Any) -> dict[str, Any]:
    """Validate and normalise a hand-log entry (sign of bb_delta follows result)."""
    if not isinstance(payload, dict):
        raise HandValidationError("Request body must be a JSON object.")

    # --- hero (exactly 2 cards) ---
    raw_hero = payload.get("hero")
    if not isinstance(raw_hero, list):
        raise HandValidationError("'hero' must be a list of exactly 2 cards.")
    hero = [normalize_card(c) for c in raw_hero]
    if len(hero) != 2:
        raise HandValidationError("'hero' must contain exactly 2 cards.")

    # --- board (0, 3, 4 or 5 cards) ---
    raw_board = payload.get("board", [])
    if not isinstance(raw_board, list):
        raise HandValidationError("'board' must be a list of 0, 3, 4 or 5 cards.")
    board = [normalize_card(c) for c in raw_board]
    if len(board) not in (0, 3, 4, 5):
        raise HandValidationError("'board' must contain 0, 3, 4 or 5 cards.")

    seen: set[str] = set()
    for card in hero + board:
        key = card.lower()
        if key in seen:
            raise HandValidationError(f"Duplicate card detected: '{card}'.")
        seen.add(key)

    # --- bot_type ---
    bot_type = payload.get("bot_type")
    if not isinstance(bot_type, str) or bot_type not in BOT_TYPES:
        raise HandValidationError(
            f"'bot_type' must be one of: {', '.join(BOT_TYPES)}."
        )

    # --- result ---
    result = payload.get("result")
    if result not in ("win", "loss"):
        raise HandValidationError("'result' must be 'win' or 'loss'.")

    # --- bb_delta ---
    raw_delta = payload.get("bb_delta")
    if isinstance(raw_delta, bool) or not isinstance(raw_delta, (int, float)):
        raise HandValidationError("'bb_delta' must be a number.")
    bb_delta = float(raw_delta)
    if not math.isfinite(bb_delta):
        raise HandValidationError("'bb_delta' must be a finite number.")
    if abs(bb_delta) > MAX_ABS_BB_DELTA:
        raise HandValidationError("'bb_delta' is unrealistically large.")
    bb_delta = abs(bb_delta) if result == "win" else -abs(bb_delta)

    return {
        "hero": hero,
        "board": board,
        "bot_type": bot_type,
        "result": result,
        "bb_delta": round(bb_delta, 2),
    }


def _aggregate(hands: list[dict[str, Any]]) -> dict[str, Any]:
    hands_played = len(hands)
    wins = sum(1 for h in hands if h.get("result") == "win")
    total_bb = sum(float(h.get("bb_delta", 0.0) or 0.0) for h in hands)
    return {
        "hands_played": hands_played,
        "win_rate_pct": round(wins / hands_played * 100.0, 2) if hands_played else 0.0,
        "total_bb": round(total_bb, 2),
        "bb_per_hand": round(total_bb / hands_played, 2) if hands_played else 0.0,
    }


def build_hands_response(hands: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape the GET /api/hands payload: recent 20 hands + per-archetype stats."""
    stats: dict[str, dict[str, Any]] = {}
    for bot in BOT_TYPES:
        bucket = [h for h in hands if h.get("bot_type") == bot]
        stats[bot] = {
            **_aggregate(bucket),
            "label": ARCHETYPES[bot]["label"],
            "style": ARCHETYPES[bot]["style"],
        }
    recent = [dict(h) for h in reversed(hands[-RECENT_HAND_LIMIT:])]
    return {
        "hands": recent,
        "stats": stats,
        "overall": _aggregate(hands),
        "total_hands": len(hands),
        "recent_limit": RECENT_HAND_LIMIT,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.after_request
def _no_store(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "gambit-bot-exploit-trainer"})


@app.get("/api/meta")
def meta():
    return jsonify(get_meta())


@app.post("/api/equity")
def api_equity():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    try:
        params = validate_equity_request(payload, BOT_TYPES)
    except EquityValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    result = evaluate_equity_request(params)
    tier = equity_tier(result["equity_pct"])
    result["tier"] = tier
    result["bot_type"] = params["bot_type"]
    result["exploit"] = get_exploit(params["bot_type"], result["street"], result["equity_pct"])
    return jsonify(result)


@app.get("/api/hands")
def api_hands_get():
    with _STORE_LOCK:
        hands = _read_hands()
    return jsonify(build_hands_response(hands))


@app.post("/api/hands")
def api_hands_post():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    try:
        clean = validate_hand_payload(payload)
    except EquityValidationError as exc:  # normalize_card syntax errors
        return jsonify({"error": str(exc)}), 400
    except HandValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    entry = {
        "id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **clean,
    }
    with _STORE_LOCK:
        hands = _read_hands()
        hands.append(entry)
        _atomic_write_hands(hands)

    return jsonify({"hand": entry}), 201


# ---------------------------------------------------------------------------
# JSON error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(HTTPException)
def handle_http_exception(exc: HTTPException):
    if request.path.startswith("/api/"):
        messages = {
            400: "Bad request.",
            404: "API endpoint not found.",
            405: "Method not allowed for this endpoint.",
        }
        message = messages.get(exc.code, exc.description or "Request failed.")
        return jsonify({"error": message}), exc.code or 500
    return exc


@app.errorhandler(Exception)
def handle_unexpected(exc: Exception):
    app.logger.exception("Unhandled error: %s", exc)
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error."}), 500
    return "Internal server error.", 500


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

_ensure_storage()

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f" * Gambit Bot-Exploit Trainer -> http://localhost:{port}")
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
