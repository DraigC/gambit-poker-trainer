"""Gambit Play Bots auto-player: CLI + polling loop.

Usage
-----
    python -m bot.autoplayer --inspect [--url URL]
    python -m bot.autoplayer --dry-run [--url URL] [--bot-type calling_station] ...
    python -m bot.autoplayer --live    [--url URL] [--bot-type calling_station] ...

``--dry-run`` is the default: it reads the table, runs the equity engine and
exploit matrix, and prints a HUD line per distinct table state without ever
touching the mouse or keyboard.

``--live`` adds a randomized human-like delay (``random.uniform(1.2, 2.8)`` s),
re-verifies the table state, moves the pointer and clicks the chosen button.
A ``TurnGuard`` keyed on the parser's ``turn_fingerprint`` guarantees the same
decision state is never clicked twice while waiting for the site to update.

Every poll cycle is wrapped in try/except so transient DOM re-renders only log
a warning.  SIGINT/SIGTERM close the browser context cleanly (profile intact).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import sys
import time
from collections import deque
from typing import Any, Iterable, Mapping, TextIO

from bot import browser as browser_mod
from bot.decision import (
    ACTION_NONE,
    DEFAULT_BOT_TYPE,
    DEFAULT_ITERATIONS,
    DEFAULT_OPPONENTS,
    active_opponent_count,
    decide,
)
from bot.parser import GameState, OpponentSeat, parse_game_state
from engine.exploits import ARCHETYPES, BOT_TYPES
from engine.profiler import (
    DEFAULT_MIN_HANDS,
    BotProfiler,
    classify_bot,
    format_learning_meter,
    format_learning_stats,
    format_session_learning_table,
    learning_metrics,
    normalize_seat_name,
)

DEFAULT_POLL_MS = 800
MIN_POLL_MS = 50
DEFAULT_BIG_BLIND = 2.0  # Gambit $1/$2 tables
HUMAN_DELAY_RANGE = (1.2, 2.8)  # seconds, per the spec
SHOWDOWN_DELAY_RANGE = (1.5, 2.8)  # seconds before auto-clicking Next Hand
SEE_RESULT_DELAY_RANGE = (0.8, 1.5)  # seconds before clicking See Result
REVEAL_WAIT_TIMEOUT_S = 4.5  # max seconds to wait for full showdown reveal
DEFAULT_MAX_REBUYS = 10
REBUY_DELAY_RANGE = (1.5, 3.0)  # seconds, per the rebuy spec
REBUY_COOLDOWN_S = 10.0

TIER_LABELS = {
    "nutted": "Nutted · ≥75%",
    "strong": "Strong · 55–74%",
    "medium": "Medium / Draw · 35–54%",
    "weak": "Weak · <35%",
}

# ---------------------------------------------------------------------------
# ANSI colour helpers
# ---------------------------------------------------------------------------
_RESET = "\033[0m"
_CODES = {
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
    "white": "\033[97m",
}
_ACTION_COLORS = {"raise": "green", "call": "green", "check": "yellow", "fold": "red", "none": "dim"}


def _big_blind_from(*sources: Any) -> float:
    """Pick a positive big-blind value from decision/state mappings."""
    for source in sources:
        if isinstance(source, Mapping):
            raw = source.get("big_blind")
        else:
            raw = getattr(source, "big_blind", None)
        try:
            value = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            value = None
        if value is not None and math.isfinite(value) and value > 0:
            return value
    return DEFAULT_BIG_BLIND


def format_raise_size(amount: float, big_blind: float | None = None) -> str:
    """Render a chip-denominated raise with its BB equivalent for logs."""
    bb = _big_blind_from({"big_blind": big_blind})
    chips = float(amount)
    return f"{chips:.1f} chips ({chips / bb:.1f} bb)"


class HudPrinter:
    """Crisp, colour-coded terminal HUD (colours auto-disabled on pipes)."""

    def __init__(self, color: bool | None = None, stream: TextIO | None = None) -> None:
        self.stream = stream if stream is not None else sys.stdout
        if color is None:
            env = os.environ.get("GAMBIT_BOT_COLOR", "").strip().lower()
            if env in ("1", "true", "yes", "on"):
                color = True
            elif env in ("0", "false", "no", "off") or os.environ.get("NO_COLOR"):
                color = False
            else:
                try:
                    color = bool(self.stream.isatty())
                except Exception:  # noqa: BLE001
                    color = False
        self.color = bool(color)
        self._last_status: str | None = None

    # -- low level ---------------------------------------------------------
    def paint(self, text: str, *styles: str) -> str:
        if not self.color or not styles:
            return text
        prefix = "".join(_CODES.get(s, "") for s in styles)
        return f"{prefix}{text}{_RESET}"

    def emit(self, text: str = "") -> None:
        try:
            print(text, file=self.stream, flush=True)
        except Exception:  # noqa: BLE001 - a broken pipe must never crash the bot
            pass

    # -- building blocks ---------------------------------------------------
    def banner(self, *, live: bool, bot_type: str, opponents: int, url: str, poll_ms: int, once: bool, seed: int | None) -> None:
        mode = "LIVE" if live else "DRY-RUN (default)"
        rule = "─" * 78
        self.emit(self.paint(rule, "dim"))
        self.emit(
            self.paint(" Gambit Auto-Player ", "bold")
            + self.paint(f"| mode: {mode}", "green" if live else "yellow")
            + f" | bot: {ARCHETYPES[bot_type]['label']} ({bot_type})"
            + f" | opponents: {opponents} | poll: {poll_ms} ms"
        )
        self.emit(self.paint(f" table: {url or 'about:blank'}") + (f" | seed: {seed}" if seed is not None else "") + (" | once" if once else ""))
        self.emit(self.paint(rule, "dim"))

    def info(self, text: str) -> None:
        self.emit(self.paint(f"[info] {text}", "dim"))

    def warn(self, text: str) -> None:
        self.emit(self.paint(f"[warn] {text}", "yellow"))

    def status(self, text: str) -> None:
        """Dim one-line status, deduplicated so polling stays quiet."""
        if text == self._last_status:
            return
        self._last_status = text
        self.emit(self.paint(f"[wait] {text}", "dim"))

    def reset_status(self) -> None:
        self._last_status = None

    def hud(
        self,
        state: GameState,
        decision: Mapping[str, Any],
        *,
        live: bool,
        profile_info: Mapping[str, Any] | None = None,
    ) -> None:
        self._last_status = None
        mode = "LIVE" if live else "DRY-RUN"
        street = (state.street or decision.get("street") or "?").upper()
        board_txt = " ".join(state.board_cards) if state.board_cards else "—"
        action = str(decision.get("action") or ACTION_NONE)
        if action == "raise" and decision.get("amount") is not None:
            bb = _big_blind_from(decision, state)
            action_txt = f"RAISE {format_raise_size(float(decision['amount']), bb)}"
        elif action == ACTION_NONE:
            action_txt = "NONE"
        else:
            action_txt = action.upper()

        hero_stack = float(getattr(state, "hero_stack", 0.0) or 0.0)
        if hero_stack > 0:
            stack_txt = f"Stack: {getattr(state, 'stack_bb', hero_stack):g} bb | SPR: {getattr(state, 'spr', 0.0):.1f}"
        else:
            stack_txt = "Stack: — | SPR: —"
        head = (
            self.paint(f"[{street}]", "cyan", "bold")
            + f" Hero: {' '.join(state.hero_cards)} | Board: {board_txt} | "
            + f"{stack_txt} | "
            + f"Eq: {float(decision['equity_pct']):.1f}% vs Req: {float(decision['required_equity_pct']):.1f}% | "
            + self.paint(f"Action: {action_txt}", _ACTION_COLORS.get(action, "white"), "bold")
            + " "
            + self.paint(f"({mode})", "green" if live else "yellow")
        )
        self.emit(head)

        label = ARCHETYPES[decision["bot_type"]]["label"]
        vs_txt = f"vs {label}"
        if profile_info:
            seat_name = str(profile_info.get("seat_name") or profile_info.get("name") or "Bot")
            profile = profile_info.get("profile") or profile_info
            learned_type = str(profile_info.get("bot_type") or decision["bot_type"])
            learned_label = ARCHETYPES.get(learned_type, {}).get("label", learned_type)
            meter = format_learning_meter(profile, min_hands=DEFAULT_MIN_HANDS)
            vs_txt = (
                f"vs {seat_name} [{meter}] · {learned_label} "
                f"({format_learning_stats(profile)})"
            )
        tier = TIER_LABELS.get(decision["tier"], decision["tier"])
        ev = float(decision["ev_bb"])
        ev_txt = ("+" if ev > 0 else "−" if ev < 0 else "") + f"{abs(ev):.2f}"
        verdict = decision["verdict"]
        tone = decision.get("verdict_tone", "")
        verdict_color = {"plus_ev": "green", "marginal": "yellow", "minus_ev": "red", "free": "cyan"}.get(tone, "white")
        self.emit(
            self.paint("       ", "dim")
            + self.paint(vs_txt, "bold")
            + f" · {tier} | EV {ev_txt} bb | "
            + self.paint(verdict, verdict_color, "bold")
        )

        exploit = decision.get("exploit") or {}
        sizing = exploit.get("sizing") or "None"
        bluff = exploit.get("bluff_frequency") or "—"
        frac = decision.get("sizing_fraction")
        frac_txt = f", {frac * 100:.0f}% pot" if action == "raise" and frac is not None else ""
        self.emit(
            self.paint("       ", "dim")
            + self.paint("Playbook: ", "dim")
            + f"{exploit.get('action', '—')} [{sizing}{frac_txt}; bluff: {bluff}]"
        )
        if decision.get("reasoning"):
            self.emit(self.paint("       ", "dim") + self.paint("Why: ", "dim") + str(decision["reasoning"]))
        for note in decision.get("notes") or []:
            self.emit(self.paint("       ", "dim") + self.paint(f"Note: {note}", "yellow"))

    def json_line(self, payload: Mapping[str, Any]) -> None:
        self.emit("JSON " + json.dumps(payload, ensure_ascii=False, default=str))

    def acted(self, decision: Mapping[str, Any]) -> None:
        action = str(decision.get("action") or "")
        if action == "raise" and decision.get("amount") is not None:
            txt = (
                "clicked RAISE "
                + format_raise_size(float(decision["amount"]), _big_blind_from(decision))
            )
        else:
            txt = f"clicked {action.upper()}"
        self.emit(self.paint(f"[live] {txt} (turn {decision.get('fingerprint', '')})", "green", "bold"))

    def click_failed(self, fingerprint: str) -> None:
        self.warn(f"click could not be performed for turn {fingerprint} (button/input missing or disabled); retrying next poll")

    def rebuy_dry_run(self) -> None:
        self.emit(self.paint("[REBUY] Detected bust/rebuy prompt -> would click REBUY (DRY-RUN)", "yellow", "bold"))

    def rebuy_acted(self, count: int, max_rebuys: int) -> None:
        limit = str(max_rebuys) if int(max_rebuys) > 0 else "unlimited"
        self.emit(
            self.paint(
                f"[REBUY] clicked REBUY (rebuy {count}/{limit}); cooling down {REBUY_COOLDOWN_S:.0f}s",
                "green",
                "bold",
            )
        )

    def showdown(self, hands_text: str) -> None:
        self.emit(self.paint(f"[SHOWDOWN] Revealed hands: {hands_text}", "cyan", "bold"))

    def showdown_see_result_dry_run(self) -> None:
        self.emit(self.paint("[SHOWDOWN] Would click See Result (DRY-RUN)", "yellow", "bold"))

    def see_result_acted(self) -> None:
        self.emit(self.paint("[SHOWDOWN] clicked See Result", "green", "bold"))

    def showdown_next_hand_dry_run(self) -> None:
        self.emit(self.paint("[SHOWDOWN] Would click Next Hand (DRY-RUN)", "yellow", "bold"))

    def next_hand_acted(self, hand_id: str = "") -> None:
        suffix = f" (hand {hand_id})" if hand_id else ""
        self.emit(self.paint(f"[SHOWDOWN] clicked Next Hand{suffix}", "green", "bold"))

    def learn(
        self,
        seat_name: str,
        profile: Mapping[str, Any],
        bot_type: str,
        *,
        hand_delta: int = 0,
        reveal_delta: int = 0,
        min_hands: int = DEFAULT_MIN_HANDS,
    ) -> None:
        meter = format_learning_meter(profile, min_hands=min_hands)
        label = ARCHETYPES.get(bot_type, {}).get("label", bot_type)
        parts: list[str] = []
        if hand_delta > 0:
            parts.append(f"+{hand_delta}h")
        if reveal_delta > 0:
            parts.append(f"+{reveal_delta} rev")
        if not parts:
            parts.append("+0h")
        self.emit(
            self.paint(
                f"[LEARN] {seat_name} [{meter}] ({', '.join(parts)} -> {label})",
                "cyan",
                "bold",
            )
        )

    def session_learning_table(self, profiles: Mapping[str, Mapping[str, Any]]) -> None:
        if not profiles:
            return
        self.emit(self.paint("Session Learning Table", "cyan", "bold"))
        self.emit(format_session_learning_table(profiles, min_hands=DEFAULT_MIN_HANDS))


# ---------------------------------------------------------------------------
# Turn guard
# ---------------------------------------------------------------------------

class TurnGuard:
    """Remembers turn fingerprints that were already acted on (bounded LRU).

    If a marked fingerprint is still active after ``stale_after`` seconds the
    live loop can release it (bounded to ``max_retries`` retries per turn) so a
    missed/ignored click never wedges the bot on ``holding turn`` forever.
    """

    def __init__(
        self,
        max_history: int = 128,
        *,
        stale_after: float = 4.0,
        max_retries: int = 2,
    ) -> None:
        self.max_history = max(1, int(max_history))
        self.stale_after = max(0.0, float(stale_after))
        self.max_retries = max(0, int(max_retries))
        self._order: deque[str] = deque()
        self._seen: set[str] = set()
        self._marked_at: dict[str, float] = {}
        self._retries: dict[str, int] = {}

    def seen(self, fingerprint: str) -> bool:
        return fingerprint in self._seen

    def retries(self, fingerprint: str) -> int:
        return self._retries.get(fingerprint, 0)

    def mark(self, fingerprint: str, *, now: float | None = None) -> None:
        if not fingerprint or fingerprint in self._seen:
            return
        self._seen.add(fingerprint)
        self._order.append(fingerprint)
        self._marked_at[fingerprint] = time.monotonic() if now is None else float(now)
        self._retries.setdefault(fingerprint, 0)
        while len(self._order) > self.max_history:
            old = self._order.popleft()
            self._seen.discard(old)
            self._marked_at.pop(old, None)
            self._retries.pop(old, None)

    def release_if_stale(self, fingerprint: str, *, now: float | None = None) -> bool:
        """Release ``fingerprint`` once it has held for ``stale_after`` seconds.

        Returns True when the guard was released for a retry.  Each turn may
        be retried at most ``max_retries`` times; after that the guard keeps
        holding until the table state changes.
        """
        if fingerprint not in self._seen:
            return False
        if self._retries.get(fingerprint, 0) >= self.max_retries:
            return False
        current = time.monotonic() if now is None else float(now)
        marked_at = self._marked_at.get(fingerprint, current)
        if current - marked_at < self.stale_after:
            return False
        self._seen.discard(fingerprint)
        try:
            self._order.remove(fingerprint)
        except ValueError:
            pass
        self._marked_at.pop(fingerprint, None)
        self._retries[fingerprint] = self._retries.get(fingerprint, 0) + 1
        return True

    def clear(self) -> None:
        self._order.clear()
        self._seen.clear()
        self._marked_at.clear()
        self._retries.clear()

    def __len__(self) -> int:
        return len(self._seen)

    def __contains__(self, fingerprint: object) -> bool:
        return fingerprint in self._seen


# ---------------------------------------------------------------------------
# Human-like pointer
# ---------------------------------------------------------------------------

class HumanPointer:
    """Small mouse helper: scroll into view, jittery move, tiny pause, click."""

    def __init__(self, page: Any, rng: Any = None) -> None:
        self.page = page
        self.rng = rng or random
        self.x = 0.0
        self.y = 0.0

    def click(self, locator: Any) -> bool:
        rng = self.rng
        try:
            try:
                locator.scroll_into_view_if_needed(timeout=1500)
            except Exception:  # noqa: BLE001 - scrolling is best-effort
                pass
            box = locator.bounding_box()
            if not box or box.get("width", 0) <= 0 or box.get("height", 0) <= 0:
                return False
            center_x = float(box["x"]) + float(box["width"]) / 2.0
            center_y = float(box["y"]) + float(box["height"]) / 2.0
            # Prefer a standard Playwright click when the locator supports it.
            # React Native Web div[tabindex="0"] controls occasionally fail
            # actionability/interception checks; fall back to a direct mouse
            # click at the element's bounding-box center.
            click_fn = getattr(locator, "click", None)
            if callable(click_fn):
                try:
                    click_fn(timeout=1200)
                    self.x, self.y = center_x, center_y
                    return True
                except Exception:  # noqa: BLE001 - intercepted / not stable / detached
                    try:
                        self.page.mouse.click(center_x, center_y)
                        self.x, self.y = center_x, center_y
                        return True
                    except Exception:  # noqa: BLE001
                        return False
            # Locators without .click() (unit-test fakes): human-like jittered
            # pointer movement straight to page.mouse.click.
            cx = float(box["x"]) + float(box["width"]) * (0.5 + rng.uniform(-0.18, 0.18))
            cy = float(box["y"]) + float(box["height"]) * (0.5 + rng.uniform(-0.18, 0.18))
            steps = rng.randint(8, 18)
            self.page.mouse.move(cx, cy, steps=steps)
            time.sleep(rng.uniform(0.04, 0.14))
            self.page.mouse.click(cx, cy)
            self.x, self.y = cx, cy
            return True
        except Exception:  # noqa: BLE001 - element detached mid-click etc.
            return False


# ---------------------------------------------------------------------------
# Action execution
# ---------------------------------------------------------------------------

_ACTION_CONTROL_SELECTOR = 'button, [role="button"], div[tabindex="0"]'
_OPPONENT_SEAT_SELECTOR = (
    "[data-testid='opponent-seat'], [data-testid='opponent-seats'], "
    "[data-testid^='opponent'], "
    "[data-testid='seat-block']:not([data-testid='hero-seat-block']), "
    "[class*='opponent' i], .seat.villain, .seat:not(.hero), "
    ".opponent-seat, [data-seat]:not([data-seat='hero'])"
)
_OPPONENT_SEAT_JS = """(el) => {
  if (!el || !el.closest) return false;
  try {
    return !!el.closest(%s);
  } catch (e) { return false; }
}""" % json.dumps(_OPPONENT_SEAT_SELECTOR)
_PROFILE_MODAL_JS = r"""() => {
  if (!document.body) return false;
  const text = String(document.body.innerText || document.body.textContent || "");
  return /\bRATING\b/i.test(text);
}"""


def _viewport_height(page: Any) -> float | None:
    """Best-effort viewport height (Playwright Page or test fake)."""
    try:
        size = getattr(page, "viewport_size", None)
        if callable(size):
            size = size()
        if isinstance(size, Mapping) and size.get("height"):
            height = float(size["height"])
            if height > 0:
                return height
    except Exception:  # noqa: BLE001
        pass
    try:
        value = page.evaluate("() => window.innerHeight || (document.documentElement && document.documentElement.clientHeight) || 0")
        if value:
            height = float(value)
            if height > 0:
                return height
    except Exception:  # noqa: BLE001
        pass
    return None


def _hero_seat_bottom(page: Any) -> float | None:
    try:
        loc = page.locator("[data-testid='hero-seat-block']")
        count = min(loc.count(), 5)
    except Exception:  # noqa: BLE001
        return None
    for i in range(count):
        try:
            candidate = loc.nth(i)
            if not candidate.is_visible():
                continue
            box = candidate.bounding_box()
            if box and float(box.get("height", 0)) > 0:
                return float(box["y"]) + float(box["height"])
        except Exception:  # noqa: BLE001
            continue
    return None


def _action_bar_thresholds(page: Any) -> tuple[float | None, float | None]:
    height = _viewport_height(page)
    min_y = height * 0.82 if height is not None else None
    return min_y, _hero_seat_bottom(page)


def _in_opponent_seat(candidate: Any) -> bool:
    evaluate = getattr(candidate, "evaluate", None)
    if not callable(evaluate):
        return False
    try:
        return bool(evaluate(_OPPONENT_SEAT_JS))
    except Exception:  # noqa: BLE001
        return False


def _is_action_bar_target(candidate: Any, thresholds: tuple[float | None, float | None]) -> bool:
    """Reject opponent seat badges and controls above the bottom action strip."""
    if _in_opponent_seat(candidate):
        return False
    try:
        box = candidate.bounding_box()
    except Exception:  # noqa: BLE001
        return False
    if not box or float(box.get("width", 0)) <= 0 or float(box.get("height", 0)) <= 0:
        return False
    top = float(box.get("y", 0.0))
    min_y, hero_bottom = thresholds
    if min_y is not None and top < min_y - 0.5:
        return False
    if hero_bottom is not None and top < hero_bottom - 1.0:
        return False
    return True


def _first_actionable(page: Any, selector: str, *, require_action_bar: bool = False) -> Any | None:
    """First visible + enabled element for ``selector`` or None. Never raises."""
    if not selector:
        return None
    try:
        loc = page.locator(selector)
        count = min(loc.count(), 12)
    except Exception:  # noqa: BLE001
        return None
    thresholds = _action_bar_thresholds(page) if require_action_bar else (None, None)
    for i in range(count):
        candidate = loc.nth(i)
        try:
            if not (candidate.is_visible() and candidate.is_enabled()):
                continue
            if require_action_bar and not _is_action_bar_target(candidate, thresholds):
                continue
            return candidate
        except Exception:  # noqa: BLE001
            continue
    return None


def _find_control_by_text(
    page: Any,
    pattern: re.Pattern[str],
    *,
    require_action_bar: bool = True,
    max_len: int = 60,
) -> Any | None:
    """Scan clickable controls for a normalized text-label match."""
    try:
        loc = page.locator(_ACTION_CONTROL_SELECTOR)
        count = min(loc.count(), 120)
    except Exception:  # noqa: BLE001
        return None
    thresholds = _action_bar_thresholds(page) if require_action_bar else (None, None)
    for i in range(count):
        candidate = loc.nth(i)
        try:
            if not (candidate.is_visible() and candidate.is_enabled()):
                continue
            if require_action_bar and not _is_action_bar_target(candidate, thresholds):
                continue
            text = _normalize_action_label(candidate.inner_text(timeout=300))
        except Exception:  # noqa: BLE001
            continue
        if text and len(text) <= max_len and pattern.match(text):
            return candidate
    return None


def _profile_modal_visible(page: Any) -> bool:
    try:
        evaluate = getattr(page, "evaluate", None)
        if callable(evaluate):
            return bool(evaluate(_PROFILE_MODAL_JS))
    except Exception:  # noqa: BLE001
        pass
    return False


def _find_profile_close_control(page: Any) -> Any | None:
    """Find a visible close (×/X/Close) control inside an open profile modal."""
    try:
        loc = page.locator(_ACTION_CONTROL_SELECTOR)
        count = min(loc.count(), 120)
    except Exception:  # noqa: BLE001
        return None
    close_texts = {"×", "✕", "✖", "x", "close"}
    for i in range(count):
        candidate = loc.nth(i)
        try:
            if not (candidate.is_visible() and candidate.is_enabled()):
                continue
            text = _normalize_action_label(candidate.inner_text(timeout=300)).lower()
            try:
                aria = str(candidate.get_attribute("aria-label") or "").lower()
            except Exception:  # noqa: BLE001
                aria = ""
            if text in close_texts or "close" in aria:
                return candidate
        except Exception:  # noqa: BLE001
            continue
    return None


def dismiss_profile_modal(page: Any) -> bool:
    """Press Escape (or click the close control) on a bot RATING modal.

    Returns True when a profile modal was detected and dismissed.  Never raises.
    """
    if not _profile_modal_visible(page):
        return False
    try:
        keyboard = getattr(page, "keyboard", None)
        if keyboard is not None:
            keyboard.press("Escape")
        else:
            page.press("body", "Escape")
    except Exception:  # noqa: BLE001
        try:
            page.press("body", "Escape")
        except Exception:  # noqa: BLE001
            pass
    try:
        wait_fn = getattr(page, "wait_for_timeout", None)
        if callable(wait_fn):
            wait_fn(50)
    except Exception:  # noqa: BLE001
        pass
    if not _profile_modal_visible(page):
        return True
    # Escape didn't close it: click its close button via the usual click helper.
    target = _find_profile_close_control(page)
    if target is not None:
        try:
            click_fn = getattr(target, "click", None)
            if callable(click_fn):
                try:
                    click_fn(timeout=800)
                except Exception:  # noqa: BLE001
                    box = target.bounding_box()
                    if box:
                        page.mouse.click(
                            float(box["x"]) + float(box["width"]) / 2.0,
                            float(box["y"]) + float(box["height"]) / 2.0,
                        )
            else:
                box = target.bounding_box()
                if box:
                    page.mouse.click(
                        float(box["x"]) + float(box["width"]) / 2.0,
                        float(box["y"]) + float(box["height"]) / 2.0,
                    )
        except Exception:  # noqa: BLE001
            return False
        try:
            wait_fn = getattr(page, "wait_for_timeout", None)
            if callable(wait_fn):
                wait_fn(50)
        except Exception:  # noqa: BLE001
            pass
    return not _profile_modal_visible(page)


def format_amount(amount: float) -> str:
    """Render a raise amount for typing into the site's input."""
    value = round(float(amount), 1)
    if value == int(value):
        return str(int(value))
    return f"{value:.1f}"


def execute_rebuy(page: Any, selectors: Mapping[str, Any], pointer: HumanPointer) -> bool:
    """Click Rebuy (and a confirmation button if a modal appears). Never raises."""
    rebuy_sel = str(selectors.get("btn_rebuy") or "")
    confirm_sel = str(selectors.get("rebuy_confirm") or "")
    target = _first_actionable(page, rebuy_sel)
    if target is None:
        return False
    if not pointer.click(target):
        return False
    if not confirm_sel:
        return True
    # Two-step rebuy: a confirmation modal/button may appear after the click.
    confirm_loc = _first_actionable(page, confirm_sel)
    if confirm_loc is None:
        try:
            page.locator(confirm_sel).first.wait_for(state="visible", timeout=800)
        except Exception:  # noqa: BLE001 - one-step sites never show it
            pass
        confirm_loc = _first_actionable(page, confirm_sel)
    if confirm_loc is not None:
        return pointer.click(confirm_loc)
    return True


_SEE_RESULT_PATTERN = re.compile(r"^(?:see|show)\s+results?$", re.I)


def execute_see_result(page: Any, selectors: Mapping[str, Any], pointer: HumanPointer) -> bool:
    """Click the post-fold ``See Result`` control. Never raises."""
    dismiss_profile_modal(page)
    # Same normalized-text matcher as _EXTRACT_JS, restricted to the bottom
    # action-bar strip and clickable button/div[tabindex=0]/role=button nodes.
    target = _find_control_by_text(page, _SEE_RESULT_PATTERN, require_action_bar=True)
    if target is None:
        target = _first_actionable(
            page, str(selectors.get("btn_see_result") or ""), require_action_bar=True
        )
    if target is None:
        return False
    return pointer.click(target)


def execute_next_hand(page: Any, selectors: Mapping[str, Any], pointer: HumanPointer) -> bool:
    """Click the post-hand ``Next Hand`` control. Never raises."""
    target = _first_actionable(page, str(selectors.get("next_hand") or ""))
    if target is None:
        return False
    return pointer.click(target)


_ACTION_LABEL_PATTERNS: dict[str, re.Pattern[str]] = {
    "fold": re.compile(r"^fold(?:\s*:?\s*\d[\d,.]*)?$", re.I),
    "check": re.compile(r"^check(?:\s*:?\s*\d[\d,.]*)?$", re.I),
    "call": re.compile(r"^call(?:\s*:?\s*\d[\d,.]*)?$", re.I),
    "raise": re.compile(
        r"^(?:(?:bet|raise(?:\s+to)?)(?:\s*:?\s*\d[\d,.]*)?"
        r"|all[\s-]*in\s*:?\s*\d[\d,.]*|all[\s-]*in:|all\s+in)$",
        re.I,
    ),
}


def _normalize_action_label(text: Any) -> str:
    collapsed = " ".join(str(text or "").split())
    return re.sub(r"([A-Za-z])(\d)", r"\1 \2", collapsed)


def _find_action_by_text(page: Any, action: str) -> Any | None:
    """Locate a visible+enabled bottom action-bar control by label."""
    pattern = _ACTION_LABEL_PATTERNS.get(action)
    if pattern is None:
        return None
    return _find_control_by_text(page, pattern, require_action_bar=True)


def _read_input_value(locator: Any) -> str | None:
    """Read an input's live value, supporting Playwright and test fakes."""
    input_value_fn = getattr(locator, "input_value", None)
    if callable(input_value_fn):
        try:
            value = input_value_fn()
            return str(value) if value is not None else None
        except Exception:  # noqa: BLE001
            return None
    if hasattr(locator, "value"):
        try:
            value = getattr(locator, "value")
            return str(value) if value is not None else None
        except Exception:  # noqa: BLE001
            return None
    return None


def _input_value_matches(locator: Any, expected_text: str) -> bool:
    actual = _read_input_value(locator)
    if actual is None:
        return False
    actual = actual.strip()
    expected = expected_text.strip()
    if actual == expected:
        return True
    try:
        return abs(float(actual) - float(expected)) <= 1e-6
    except (TypeError, ValueError):
        return False


def _clear_raise_input(input_loc: Any) -> bool:
    """Fully clear a pre-filled raise input and verify it is empty."""
    try:
        input_loc.press("Control+A")
        input_loc.press("Backspace")
        if _read_input_value(input_loc) == "":
            return True
    except Exception:  # noqa: BLE001
        pass
    fill_fn = getattr(input_loc, "fill", None)
    if callable(fill_fn):
        try:
            fill_fn("")
            if _read_input_value(input_loc) == "":
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _type_raise_amount(input_loc: Any, text: str) -> bool:
    """Type the chip amount and verify the input holds exactly that value."""
    try:
        input_loc.type(text, delay=random.randint(35, 95))
    except Exception:  # noqa: BLE001
        pass
    if _input_value_matches(input_loc, text):
        return True
    # Fallback: atomically replace the value (fixes bad appends/concatenation).
    fill_fn = getattr(input_loc, "fill", None)
    if callable(fill_fn):
        try:
            fill_fn(text)
        except Exception:  # noqa: BLE001
            return False
        return _input_value_matches(input_loc, text)
    return False


def execute_action(
    page: Any,
    decision: Mapping[str, Any],
    selectors: Mapping[str, Any],
    pointer: HumanPointer,
) -> bool:
    """Perform the decided UI action. Returns True only if a click was made.

    Never raises for missing/disabled/hidden elements; returns False instead
    so the caller can retry on the next poll without double-clicking.
    """
    action = str(decision.get("action") or "")
    if action not in ("fold", "check", "call", "raise"):
        return False
    dismiss_profile_modal(page)

    if action in ("fold", "check", "call"):
        target = _first_actionable(
            page, str(selectors.get("btn_" + action) or ""), require_action_bar=True
        )
        if target is None:
            target = _find_action_by_text(page, action)
        if target is None:
            return False
        return pointer.click(target)

    # ---- raise ------------------------------------------------------------
    amount = decision.get("amount")
    input_sel = str(selectors.get("raise_input") or "")
    confirm_sel = str(selectors.get("raise_confirm") or "")
    raise_sel = str(selectors.get("btn_raise") or "")

    input_loc = _first_actionable(page, input_sel) if input_sel and amount is not None else None
    confirm_loc = _first_actionable(page, confirm_sel) if confirm_sel else None
    raise_loc = None

    if input_loc is not None and amount is not None:
        if confirm_loc is None:
            # Make sure there is something to submit before typing anything:
            # never touch the page when the whole raise flow cannot complete.
            raise_loc = _first_actionable(page, raise_sel, require_action_bar=True)
            if raise_loc is None:
                raise_loc = _find_action_by_text(page, "raise")
            if raise_loc is None:
                return False
        # Focus, fully clear any prefilled value, then type the exact
        # chip-denominated sizing and verify the field before submitting.
        try:
            amount_chips = float(amount)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(amount_chips) or amount_chips <= 0:
            return False
        if not pointer.click(input_loc):
            return False
        text = format_amount(amount_chips)
        if not _clear_raise_input(input_loc):
            return False
        if not _type_raise_amount(input_loc, text):
            return False
        if confirm_loc is not None:
            # Confirm button was already visible: click it now.
            return pointer.click(confirm_loc)
        if not pointer.click(raise_loc):
            return False
        # Two-step flow: a confirm button may appear after clicking Raise.
        if confirm_sel:
            try:
                page.locator(confirm_sel).first.wait_for(state="visible", timeout=1500)
            except Exception:  # noqa: BLE001 - one-step sites never show it
                pass
            new_confirm = _first_actionable(page, confirm_sel)
            if new_confirm is not None:
                return pointer.click(new_confirm)
        return True

    # No usable amount input: click Raise and let the site apply its default.
    raise_loc = _first_actionable(page, raise_sel, require_action_bar=True)
    if raise_loc is None:
        raise_loc = _find_action_by_text(page, "raise")
    if raise_loc is None:
        return False
    return pointer.click(raise_loc)


# ---------------------------------------------------------------------------
# Auto-player
# ---------------------------------------------------------------------------

class AutoPlayer:
    """Polling loop wiring browser snapshot -> parser -> decision -> action."""

    def __init__(
        self,
        args: argparse.Namespace,
        selectors: Mapping[str, Any] | None = None,
        printer: HudPrinter | None = None,
        rng: random.Random | None = None,
        iterations: int = DEFAULT_ITERATIONS,
        profiler: BotProfiler | None = None,
    ) -> None:
        self.args = args
        self.selectors = dict(selectors) if selectors is not None else browser_mod.load_selectors()
        self.printer = printer or HudPrinter()
        self.rng = rng if rng is not None else (random.Random(args.seed) if getattr(args, "seed", None) is not None else random.Random())
        self.iterations = int(iterations)
        self.guard = TurnGuard()
        self.stop = False
        self.page: Any = None
        self.pointer: HumanPointer | None = None
        self.poll_s = max(MIN_POLL_MS, int(getattr(args, "poll_ms", DEFAULT_POLL_MS))) / 1000.0
        self.rebuy_count = 0
        self._last_rebuy_at: float | None = None
        self._rebuy_dry_run_logged = False
        self._prev_handlers: dict[int, Any] = {}
        self.auto_profile = bool(getattr(args, "auto_profile", True))
        profiles_path = getattr(args, "profiles_path", None)
        self.profiler = profiler if profiler is not None else BotProfiler(profiles_path)
        self._hand_seq = 0
        self._hand_id: str | None = None
        self._last_hero_cards: tuple[str, ...] | None = None
        self._last_street_idx = -1
        self._last_board_len = 0
        try:
            bb = float(getattr(args, "big_blind", DEFAULT_BIG_BLIND))
        except (TypeError, ValueError):
            bb = DEFAULT_BIG_BLIND
        if not math.isfinite(bb) or bb <= 0:
            bb = DEFAULT_BIG_BLIND
        self.big_blind = bb
        self._showdown_log_guard = TurnGuard()
        self._see_result_guard = TurnGuard()
        self._next_hand_guard = TurnGuard()
        # Live learning session state: display names, per-seat previous meter
        # snapshot for [LEARN] deltas, and hand ids for the 25-hand table.
        self._session_seat_names: dict[str, str] = {}
        self._learn_last: dict[str, dict[str, Any]] = {}
        self._session_hand_ids: set[str] = set()
        self._last_table_hand_count = 0

    # -- opponent profiling ------------------------------------------------
    def _parse_state(self, raw: Mapping[str, Any]) -> GameState:
        return parse_game_state(raw, big_blind=self.big_blind)

    def _format_showdown_hands(self, state: GameState) -> str:
        parts: list[str] = []
        for seat in state.opponents:
            name, status, cards = self._seat_data(seat)
            if not name or not cards:
                continue
            text = f"{name} {' '.join(cards)}"
            if status:
                text += f" ({status})"
            parts.append(text)
        return " | ".join(parts)

    def _reveal_signature(self, state: GameState) -> tuple[Any, ...]:
        """Stable signature of visible board + opponent revealed cards."""
        seats = tuple(
            (name, status, tuple(cards))
            for name, status, cards in (self._seat_data(seat) for seat in state.opponents)
            if name
        )
        return (tuple(state.board_cards), seats)

    def _all_revealed(self, state: GameState) -> bool:
        """True when final board + every seated opponent's hole cards are visible."""
        seats = [
            cards for name, _status, cards in (self._seat_data(seat) for seat in state.opponents)
            if name
        ]
        if not seats:
            return True
        return all(len(cards) >= 2 for cards in seats) and len(state.board_cards) >= 3

    def _wait_for_reveal(self, state: GameState) -> tuple[GameState, bool]:
        """Poll briefly until all showdown cards render or the count stabilises.

        Returns ``(latest_state, interrupted)``.  Bounded by
        ``REVEAL_WAIT_TIMEOUT_S`` so a mucked/missing hand can never stall the
        auto-player forever.
        """
        latest = state
        if self._all_revealed(latest):
            return latest, False
        timeout = max(0.0, float(REVEAL_WAIT_TIMEOUT_S))
        deadline = time.monotonic() + timeout
        poll_s = max(0.05, min(float(self.poll_s), 0.5))
        max_polls = max(1, int(math.ceil(timeout / poll_s)) + 1)
        prev_sig = self._reveal_signature(latest)
        polls = 0
        while polls < max_polls:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if not self._sleep(min(poll_s, remaining)):
                return latest, True
            polls += 1
            try:
                raw = browser_mod.extract_snapshot(self.page, self.selectors)
            except Exception:  # noqa: BLE001 - transient DOM re-read failure
                raw = None
            if isinstance(raw, dict) and not raw.get("_error"):
                candidate = self._parse_state(raw)
                if candidate.opponents or candidate.board_cards:
                    latest = candidate
            sig = self._reveal_signature(latest)
            if self._all_revealed(latest):
                return latest, False
            opp_card_count = sum(
                len(cards) for _n, _s, cards in (self._seat_data(seat) for seat in latest.opponents)
            )
            if sig == prev_sig and opp_card_count > 0:
                # Opponent card count stabilised across two consecutive polls
                # (partial reveal or mucked hand): proceed with what the DOM shows.
                return latest, False
            prev_sig = sig
        self.printer.info(
            f"showdown reveal wait timed out after {timeout:.1f}s; using revealed cards captured so far"
        )
        return latest, False

    def _handle_post_hand(self, state: GameState) -> dict[str, Any] | None:
        """See Result -> wait for full reveal -> profile -> Next Hand."""
        hand_id = self._hand_id_for_state(state)
        live = bool(self.args.live)
        # Once Next Hand has been clicked for this hand, never re-enter the
        # 4.5s reveal wait on a transitioning frame that still shows the old
        # showdown/Next Hand controls.  Wait for the hand id/table to advance.
        if self._next_hand_guard.seen(hand_id):
            return {"status": "post_hand_held", "hand_id": hand_id}

        # 1. After Hero folds, click "See Result" before waiting/Next Hand.
        if state.see_result_available and not self._see_result_guard.seen(hand_id):
            if not live:
                self.printer.showdown_see_result_dry_run()
                self._see_result_guard.mark(hand_id)
                if getattr(self.args, "json_out", False):
                    self.printer.json_line({
                        "mode": "dry-run",
                        "event": "see_result",
                        "hand_id": hand_id,
                        "clicked": False,
                    })
                return {"status": "see_result_dry_run", "hand_id": hand_id}
            delay = self.rng.uniform(*SEE_RESULT_DELAY_RANGE)
            self.printer.status(f"post-hand See Result available; waiting {delay:.2f}s before clicking")
            if not self._sleep(delay):
                self.printer.info("interrupted during See Result delay; no click performed")
                return {"status": "interrupted"}
            try:
                raw2 = browser_mod.extract_snapshot(self.page, self.selectors)
            except Exception:  # noqa: BLE001
                raw2 = None
            state2 = self._parse_state(raw2) if isinstance(raw2, dict) and not raw2.get("_error") else None
            if state2 is None:
                self.printer.warn("table read failed during See Result delay; aborting click")
                return {"status": "changed"}
            state = state2
            if state.see_result_available:
                assert self.pointer is not None
                if not execute_see_result(self.page, self.selectors, self.pointer):
                    self.printer.warn("[SHOWDOWN] could not click See Result; retrying next poll")
                    return {"status": "see_result_click_failed"}
                self._see_result_guard.mark(hand_id)
                self.printer.reset_status()
                self.printer.see_result_acted()
                if getattr(self.args, "json_out", False):
                    self.printer.json_line({
                        "mode": "live",
                        "event": "see_result",
                        "hand_id": hand_id,
                        "clicked": True,
                    })
                # Refresh immediately so post-click card rendering is picked up.
                try:
                    raw_after = browser_mod.extract_snapshot(self.page, self.selectors)
                except Exception:  # noqa: BLE001
                    raw_after = None
                if isinstance(raw_after, dict) and not raw_after.get("_error"):
                    state = self._parse_state(raw_after)

        # 2. Wait for the final board + all seated opponents' hole cards.
        if live:
            state, interrupted = self._wait_for_reveal(state)
            if interrupted:
                self.printer.info("interrupted during showdown reveal wait; no Next Hand click performed")
                return {"status": "interrupted"}

        # 3. Feed the completed reveal into the persistent profiler + log once.
        self._observe_opponents(state)
        revealed = self._format_showdown_hands(state)
        if revealed and not self._showdown_log_guard.seen(hand_id):
            self.printer.showdown(revealed)
            self._showdown_log_guard.mark(hand_id)
            if getattr(self.args, "json_out", False):
                self.printer.json_line({
                    "mode": "live" if live else "dry-run",
                    "event": "showdown",
                    "hand_id": hand_id,
                    "revealed_hands": revealed,
                })

        if not state.next_hand_available:
            return None

        if not live:
            self.printer.showdown_next_hand_dry_run()
            self._next_hand_guard.mark(hand_id)
            if getattr(self.args, "json_out", False):
                self.printer.json_line({
                    "mode": "dry-run",
                    "event": "next_hand",
                    "hand_id": hand_id,
                    "clicked": False,
                })
            return {"status": "showdown_dry_run", "hand_id": hand_id, "revealed_hands": revealed}

        delay = self.rng.uniform(*SHOWDOWN_DELAY_RANGE)
        self.printer.status(f"showdown complete; waiting {delay:.2f}s before Next Hand")
        if not self._sleep(delay):
            self.printer.info("interrupted during post-hand delay; no Next Hand click performed")
            return {"status": "interrupted"}

        try:
            raw2 = browser_mod.extract_snapshot(self.page, self.selectors)
        except Exception:  # noqa: BLE001
            raw2 = None
        if not isinstance(raw2, dict) or raw2.get("_error"):
            self.printer.warn("table read failed during post-hand delay; aborting Next Hand click")
            return {"status": "changed"}
        state2 = self._parse_state(raw2)
        if state2.opponents:
            self._observe_opponents(state2)
        if not state2.post_hand or not state2.next_hand_available:
            self.printer.warn("Next Hand control disappeared during delay; aborting click")
            return {"status": "changed"}

        assert self.pointer is not None
        if not execute_next_hand(self.page, self.selectors, self.pointer):
            self.printer.warn("[SHOWDOWN] could not click Next Hand; retrying next poll")
            return {"status": "next_hand_click_failed"}
        self._next_hand_guard.mark(hand_id)
        self.printer.reset_status()
        self.printer.next_hand_acted(hand_id)
        if getattr(self.args, "json_out", False):
            self.printer.json_line({
                "mode": "live",
                "event": "next_hand",
                "hand_id": hand_id,
                "clicked": True,
                "revealed_hands": revealed,
            })
        return {"status": "next_hand_acted", "hand_id": hand_id, "revealed_hands": revealed}

    # -- opponent profiling ------------------------------------------------
    @staticmethod
    def _seat_data(seat: Any) -> tuple[str, str, list[str]]:
        if isinstance(seat, OpponentSeat):
            return seat.seat_name, seat.status, list(seat.revealed_cards)
        if isinstance(seat, Mapping):
            name = str(seat.get("seat_name") or seat.get("name") or "")
            status = str(seat.get("status") or "")
            cards = seat.get("revealed_cards") or seat.get("cards") or []
            return name, status, list(cards) if isinstance(cards, Iterable) else []
        return (
            str(getattr(seat, "seat_name", "") or ""),
            str(getattr(seat, "status", "") or ""),
            list(getattr(seat, "revealed_cards", []) or []),
        )

    def _hand_id_for_state(self, state: GameState) -> str:
        """Return a stable hand id across streets, rolling over on a new hand."""
        street_idx = {"Preflop": 0, "Flop": 1, "Turn": 2, "River": 3}.get(state.street, 0)
        hero = tuple(state.hero_cards)
        board_len = len(state.board_cards)
        new_hand = self._hand_id is None
        # Only a complete, different hero hand signals a new deal.  During a
        # showdown after Hero folded the site may temporarily hide Hero cards
        # (hero == empty); that must not split the same hand in two.
        if (
            self._last_hero_cards is not None
            and len(hero) == 2
            and len(self._last_hero_cards) == 2
            and hero != self._last_hero_cards
        ):
            new_hand = True
        if board_len == 0 and self._last_board_len > 0:
            new_hand = True
        if street_idx < self._last_street_idx:
            new_hand = True
        if new_hand:
            self._hand_seq += 1
            self._hand_id = f"h{self._hand_seq}"
        if len(hero) == 2 or self._last_hero_cards is None:
            self._last_hero_cards = hero
        self._last_street_idx = street_idx
        self._last_board_len = board_len
        return self._hand_id

    def _observe_opponents(self, state: GameState) -> None:
        """Feed every observed non-hero seat into the persistent profiler.

        Runs on every poll *before* the hero-turn gate, so showdown reveals
        are captured even when ``hero_turn`` is False or Hero folded earlier.
        Also tracks per-session bots and emits ``[LEARN]`` deltas / the
        periodic Session Learning Table.
        """
        if not state.opponents:
            return
        for seat in state.opponents:
            seat_name, _status, _cards = self._seat_data(seat)
            key = normalize_seat_name(seat_name)
            if key and key not in self._session_seat_names:
                self._session_seat_names[key] = seat_name
        if not self.auto_profile:
            return
        hand_id = self._hand_id_for_state(state)
        before = self.profiler.profiles
        observed_names: dict[str, str] = {}
        for seat in state.opponents:
            seat_name, status, cards = self._seat_data(seat)
            if not seat_name:
                continue
            key = normalize_seat_name(seat_name)
            if key:
                observed_names[key] = seat_name
            if cards:
                self.profiler.observe_showdown(
                    seat_name,
                    cards,
                    state.board_cards,
                    status,
                    hand_id=hand_id,
                    street=state.street,
                    facing_bet=state.to_call > 0,
                    save=False,
                )
            else:
                self.profiler.observe(
                    seat_name,
                    status,
                    hand_id=hand_id,
                    street=state.street,
                    facing_bet=state.to_call > 0,
                    save=False,
                )

        fallback = getattr(self.args, "bot_type", DEFAULT_BOT_TYPE)
        for key, seat_name in observed_names.items():
            new_profile = self.profiler.get(seat_name)
            prev = self._learn_last.get(key)
            if prev is None:
                baseline = before.get(key) or {}
            else:
                baseline = prev
            prev_hands = int(baseline.get("hands_seen", 0) or 0)
            prev_reveals = int(baseline.get("revealed_hands_count", 0) or 0)
            new_hands = int(new_profile.get("hands_seen", 0) or 0)
            new_reveals = int(new_profile.get("revealed_hands_count", 0) or 0)
            hand_delta = max(0, new_hands - prev_hands)
            reveal_delta = max(0, new_reveals - prev_reveals)
            new_metrics = learning_metrics(new_profile, min_hands=DEFAULT_MIN_HANDS)
            new_tier = str(new_metrics["tier"])
            archetype = classify_bot(new_profile, fallback, min_hands=DEFAULT_MIN_HANDS)
            if prev is not None:
                prev_tier = str(prev.get("tier", ""))
                prev_archetype = str(prev.get("archetype", ""))
            else:
                before_profile = before.get(key) or {}
                prev_tier = str(learning_metrics(before_profile, min_hands=DEFAULT_MIN_HANDS)["tier"])
                prev_archetype = classify_bot(before_profile, fallback, min_hands=DEFAULT_MIN_HANDS)
            level_up = new_tier != prev_tier or archetype != prev_archetype
            if reveal_delta > 0 or level_up:
                self.printer.learn(
                    seat_name,
                    new_profile,
                    archetype,
                    hand_delta=hand_delta,
                    reveal_delta=reveal_delta,
                    min_hands=DEFAULT_MIN_HANDS,
                )
            self._learn_last[key] = {
                "hands_seen": new_hands,
                "revealed_hands_count": new_reveals,
                "tier": new_tier,
                "archetype": archetype,
            }

        if self.profiler.auto_save and self.profiler.profiles != before:
            self.profiler.save()

        if hand_id and hand_id not in self._session_hand_ids:
            self._session_hand_ids.add(hand_id)
            hand_count = len(self._session_hand_ids)
            if hand_count > 0 and hand_count % 25 == 0 and hand_count != self._last_table_hand_count:
                self._last_table_hand_count = hand_count
                self._print_session_learning_table()

    def _session_profiles(self) -> dict[str, dict[str, int]]:
        profiles: dict[str, dict[str, int]] = {}
        for key, display_name in self._session_seat_names.items():
            profiles[display_name] = self.profiler.get(key)
        return profiles

    def _print_session_learning_table(self) -> None:
        profiles = self._session_profiles()
        if profiles:
            self.printer.session_learning_table(profiles)

    def _profile_target(self, state: GameState) -> tuple[Any | None, dict[str, int] | None, str, dict[str, Any] | None]:
        """Pick the most-observed active opponent and its playbook archetype.

        Returns ``(seat, profile, bot_type, profile_info)``.  ``profile_info``
        carries the selected opponent's seat name, live profile and learned
        archetype so the HUD can render the Learning Meter on every turn.
        """
        fallback = self.args.bot_type
        if not self.auto_profile:
            return None, None, fallback, None
        active = [
            seat for seat in state.opponents
            if self._seat_data(seat)[1].strip().upper() != "FOLD"
        ]
        if not active:
            return None, None, fallback, None
        best_seat: Any = None
        best_name = ""
        best_profile: dict[str, int] | None = None
        best_score: tuple[int, int] | None = None
        for seat in active:
            seat_name, _status, _cards = self._seat_data(seat)
            if not seat_name:
                continue
            profile = self.profiler.get(seat_name)
            learned = 1 if profile["hands_seen"] >= DEFAULT_MIN_HANDS else 0
            score = (profile["hands_seen"], learned)
            if best_score is None or score > best_score:
                best_seat, best_name, best_profile, best_score = seat, seat_name, profile, score
        if best_seat is None or best_profile is None:
            return None, None, fallback, None
        bot_type = classify_bot(best_profile, fallback, min_hands=DEFAULT_MIN_HANDS)
        profile_info: dict[str, Any] = {
            "seat_name": best_name,
            "profile": best_profile,
            "bot_type": bot_type,
        }
        return best_seat, best_profile, bot_type, profile_info

    # -- signals -----------------------------------------------------------
    def _handle_signal(self, signum: int, frame: Any) -> None:  # noqa: ARG002
        self.stop = True

    def _install_signals(self) -> None:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):  # not main thread
                pass

    def _restore_signals(self) -> None:
        for sig, handler in self._prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()

    # -- sleeping ----------------------------------------------------------
    def _sleep(self, seconds: float) -> bool:
        """Sleep in short slices; returns False if interrupted by a signal."""
        end = time.monotonic() + max(0.0, float(seconds))
        while True:
            if self.stop:
                return False
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))

    # -- bust / rebuy ------------------------------------------------------
    def _handle_rebuy(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        args = self.args
        live = bool(args.live)
        if not getattr(args, "auto_rebuy", True):
            self.printer.status("[REBUY] bust/rebuy prompt detected; auto-rebuy disabled (--no-auto-rebuy)")
            return {"status": "rebuy_disabled"}
        max_rebuys = int(getattr(args, "max_rebuys", DEFAULT_MAX_REBUYS))
        if max_rebuys > 0 and self.rebuy_count >= max_rebuys:
            self.printer.status(f"[REBUY] maximum rebuys reached ({self.rebuy_count}/{max_rebuys}); not clicking")
            return {"status": "rebuy_limit"}
        if not live:
            if not self._rebuy_dry_run_logged:
                self.printer.rebuy_dry_run()
                self._rebuy_dry_run_logged = True
            if getattr(args, "json_out", False):
                self.printer.json_line({
                    "mode": "dry-run", "event": "rebuy",
                    "rebuy_available": True, "rebuy_count": self.rebuy_count,
                    "max_rebuys": max_rebuys,
                })
            return {"status": "rebuy_dry_run"}

        now = time.monotonic()
        if self._last_rebuy_at is not None:
            remaining = REBUY_COOLDOWN_S - (now - self._last_rebuy_at)
            if remaining > 0:
                self.printer.status(f"[REBUY] cooling down {remaining:.1f}s before next rebuy")
                return {"status": "rebuy_cooldown"}

        delay = self.rng.uniform(*REBUY_DELAY_RANGE)
        self.printer.status(f"bust/rebuy prompt detected; waiting {delay:.2f}s before rebuy")
        if not self._sleep(delay):
            self.printer.info("interrupted during rebuy delay; no click performed")
            return {"status": "interrupted"}

        # Re-verify after the delay: never click if the prompt vanished or the
        # hand resumed while we were waiting.
        raw2 = browser_mod.extract_snapshot(self.page, self.selectors)
        if not isinstance(raw2, dict) or raw2.get("_error"):
            self.printer.warn("rebuy prompt disappeared during delay; aborting rebuy click")
            return {"status": "changed"}
        state2 = self._parse_state(raw2)
        if not state2.rebuy_available:
            self.printer.warn("rebuy prompt disappeared during delay; aborting rebuy click")
            return {"status": "changed"}

        assert self.pointer is not None
        if not execute_rebuy(self.page, self.selectors, self.pointer):
            self.printer.warn("[REBUY] could not click rebuy button/input; retrying next poll")
            return {"status": "rebuy_click_failed"}
        self.rebuy_count += 1
        self._last_rebuy_at = time.monotonic()
        self.printer.reset_status()
        self.printer.rebuy_acted(self.rebuy_count, max_rebuys)
        if getattr(args, "json_out", False):
            self.printer.json_line({
                "mode": "live", "event": "rebuy",
                "rebuy_count": self.rebuy_count, "max_rebuys": max_rebuys,
                "cooldown_s": REBUY_COOLDOWN_S,
            })
        return {"status": "rebuy_acted", "rebuy_count": self.rebuy_count}

    # -- one poll cycle ----------------------------------------------------
    def _cycle(self) -> dict[str, Any]:
        args = self.args
        if self.page is not None:
            dismiss_profile_modal(self.page)
        raw = browser_mod.extract_snapshot(self.page, self.selectors)
        if not isinstance(raw, dict) or raw.get("_error"):
            err = raw.get("_error") if isinstance(raw, dict) else "empty snapshot"
            self.printer.status(f"DOM read issue ({err}); retrying")
            return {"status": "error"}

        state = self._parse_state(raw)
        if state.rebuy_available:
            return self._handle_rebuy(raw)
        self._rebuy_dry_run_logged = False

        if state.post_hand:
            post_result = self._handle_post_hand(state)
            if post_result is not None:
                return post_result
        else:
            self._observe_opponents(state)
        if not state.is_hero_turn:
            self.printer.status(
                f"waiting for hero turn (indicator={state.turn_indicator_active}, "
                f"buttons={state.available_buttons or 'none'}, street={state.street})"
            )
            return {"status": "waiting"}
        if not state.valid:
            self.printer.status("table state incomplete: " + "; ".join(state.issues))
            return {"status": "invalid"}
        if self.guard.seen(state.fingerprint):
            if self.guard.release_if_stale(state.fingerprint):
                self.printer.warn("turn unchanged after click; retrying action")
            else:
                self.printer.status(f"holding turn {state.fingerprint}: already handled, waiting for the table to update")
                return {"status": "held"}

        _target_seat, _target_profile, bot_type, profile_info = self._profile_target(state)
        active_opponents = active_opponent_count(state, fallback=args.opponents)
        decision = decide(
            state,
            bot_type=bot_type,
            opponents=active_opponents,
            iterations=self.iterations,
            rng=self.rng,
        )
        live = bool(args.live)
        self.printer.hud(state, decision, live=live, profile_info=profile_info)
        if getattr(args, "json_out", False):
            self.printer.json_line({"mode": "live" if live else "dry-run", "state": state.as_dict(), "decision": dict(decision)})

        if not live:
            self.guard.mark(state.fingerprint)
            return {"status": "decided", "decision": decision, "state": state}

        if decision["action"] == ACTION_NONE:
            raw_buttons: list[str] = []
            seen_labels: set[str] = set()
            candidates = raw.get("visible_buttons") if isinstance(raw, Mapping) else None
            if isinstance(candidates, Iterable) and not isinstance(candidates, (str, bytes)):
                for candidate in candidates:
                    if isinstance(candidate, Mapping):
                        if candidate.get("visible") is False:
                            continue
                        text = str(candidate.get("text") or candidate.get("label") or "").strip()
                    else:
                        text = str(candidate or "").strip()
                    if text and text not in seen_labels:
                        seen_labels.add(text)
                        raw_buttons.append(text)
            self.printer.warn(
                "no safe action for this state; skipping without clicking "
                f"(raw buttons: {raw_buttons})"
            )
            return {"status": "decided", "decision": decision, "state": state}

        # ---- LIVE: human-like pause, then re-verify before clicking -------
        delay = random.uniform(*HUMAN_DELAY_RANGE)
        self.printer.status(f"thinking… {delay:.2f}s before clicking")
        if not self._sleep(delay):
            self.printer.info("interrupted during thinking delay; no click performed")
            return {"status": "interrupted"}

        raw2 = browser_mod.extract_snapshot(self.page, self.selectors)
        state2 = self._parse_state(raw2) if isinstance(raw2, dict) and not raw2.get("_error") else None
        if state2 is not None:
            self._observe_opponents(state2)
        if state2 is None or not state2.is_hero_turn or state2.fingerprint != state.fingerprint:
            self.printer.warn("table changed during the thinking delay; aborting click and re-evaluating")
            return {"status": "changed"}
        if decision["action"] not in state2.available_buttons:
            self.printer.warn(f"action '{decision['action']}' is no longer available; aborting click")
            return {"status": "changed"}

        assert self.pointer is not None
        ok = execute_action(self.page, decision, self.selectors, self.pointer)
        if not ok:
            self.printer.click_failed(state.fingerprint)
            return {"status": "click_failed"}
        self.guard.mark(state.fingerprint)
        self.printer.acted(decision)
        return {"status": "acted", "decision": decision, "state": state}

    # -- main loop ---------------------------------------------------------
    def run(self) -> int:
        from playwright.sync_api import sync_playwright

        args = self.args
        if not (1 <= int(args.opponents) <= 8):
            self.printer.warn(f"--opponents must be between 1 and 8 (got {args.opponents})")
            return 2
        if not math.isfinite(self.big_blind) or self.big_blind <= 0:
            self.printer.warn(f"--big-blind must be greater than 0 (got {self.big_blind})")
            return 2
        if args.bot_type not in BOT_TYPES:
            self.printer.warn(f"unknown --bot-type {args.bot_type!r}; expected one of {', '.join(BOT_TYPES)}")
            return 2

        target = browser_mod.resolve_url(args.url)
        self._install_signals()
        exit_code = 0
        interrupted = False
        try:
            with sync_playwright() as p:
                try:
                    context = browser_mod.launch_context(
                        p,
                        headless=True if getattr(args, "headless", False) else None,
                        profile_dir=getattr(args, "profile_dir", None),
                        browser_path=getattr(args, "browser_path", None),
                    )
                except (FileNotFoundError, RuntimeError) as exc:
                    self.printer.warn(f"browser launch failed: {exc}")
                    return 2
                try:
                    page = browser_mod.first_page(context)
                    self.page = page
                    self.pointer = HumanPointer(page)
                    try:
                        page.goto(target, wait_until="domcontentloaded", timeout=30000)
                    except Exception as exc:  # noqa: BLE001
                        self.printer.warn(f"navigation to {target} failed: {type(exc).__name__}: {exc}")
                    self.printer.banner(
                        live=bool(args.live),
                        bot_type=args.bot_type,
                        opponents=int(args.opponents),
                        url=target,
                        poll_ms=int(self.poll_s * 1000),
                        once=bool(args.once),
                        seed=getattr(args, "seed", None),
                    )
                    if target == "about:blank":
                        self.printer.info("No --url supplied: log in and open a Play Bots table in this Brave window; the bot will pick it up automatically.")
                    while not self.stop:
                        cycle_start = time.monotonic()
                        try:
                            result = self._cycle()
                        except KeyboardInterrupt:
                            self.stop = True
                            interrupted = True
                            break
                        except Exception as exc:  # noqa: BLE001 - transient DOM re-renders never crash the loop
                            self.printer.warn(f"poll error (will retry): {type(exc).__name__}: {exc}")
                            result = {"status": "error"}
                        if bool(args.once) and result.get("status") in (
                            "decided", "acted", "rebuy_dry_run", "rebuy_acted", "rebuy_limit", "rebuy_disabled",
                            "see_result_dry_run", "showdown_dry_run", "next_hand_acted",
                        ):
                            break
                        wait = self.poll_s - (time.monotonic() - cycle_start)
                        if not self._sleep(wait):
                            break
                finally:
                    try:
                        context.close()
                    except Exception:  # noqa: BLE001
                        pass
        except KeyboardInterrupt:
            interrupted = True
        finally:
            self._restore_signals()

        if interrupted or self.stop:
            self.printer.info("interrupted; browser closed and profile saved cleanly")
        else:
            self.printer.info("auto-player finished; browser closed")
        self._print_session_learning_table()
        return exit_code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m bot.autoplayer",
        description="Gambit Play Bots auto-player (equity + exploit driven).",
    )
    ap.add_argument("--inspect", action="store_true", help="open the table; ENTER dumps a fresh bot/dom_snapshot.html + bot/dom_summary.json, q + ENTER or Ctrl+C quits")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="live", action="store_false", help="log states and intended actions without clicking (default)")
    mode.add_argument("--live", dest="live", action="store_true", help="execute real clicks after a human-like delay")
    ap.set_defaults(live=False)
    ap.add_argument("--bot-type", default=DEFAULT_BOT_TYPE, choices=list(BOT_TYPES), help=f"target archetype (default: {DEFAULT_BOT_TYPE})")
    ap.add_argument("--opponents", type=int, default=DEFAULT_OPPONENTS, help="number of opponents at the table (default: 1)")
    ap.add_argument(
        "--big-blind", type=float, default=DEFAULT_BIG_BLIND,
        help=f"big blind size in table chips/dollars for stack/raise math (default: {DEFAULT_BIG_BLIND:g})",
    )
    ap.add_argument("--poll-ms", type=int, default=DEFAULT_POLL_MS, help=f"poll interval in ms (default: {DEFAULT_POLL_MS})")
    ap.add_argument("--url", default="", help="table URL or local HTML path (default: blank tab, navigate manually)")
    ap.add_argument("--once", action="store_true", help="exit after the first decision is made (useful for scripts and tests)")
    ap.add_argument("--seed", type=int, default=None, help="seed the equity RNG for reproducible decisions")
    ap.add_argument("--profile-dir", default=None, help="persistent Brave profile directory (default: ./brave_profile)")
    ap.add_argument("--browser-path", default=None, help="browser executable override (default: auto-detected Brave)")
    ap.add_argument("--headless", action="store_true", help="launch headless (automated tests; falls back to bundled Chromium if Brave is absent)")
    ap.add_argument("--json", dest="json_out", action="store_true", help="also print one 'JSON {...}' line per decision")
    rebuy = ap.add_mutually_exclusive_group()
    rebuy.add_argument("--auto-rebuy", dest="auto_rebuy", action="store_true", help="automatically rebuy when Hero busts (default)")
    rebuy.add_argument("--no-auto-rebuy", dest="auto_rebuy", action="store_false", help="disable automatic rebuy on bust")
    ap.set_defaults(auto_rebuy=True)
    ap.add_argument(
        "--max-rebuys", type=int, default=DEFAULT_MAX_REBUYS,
        help=f"maximum automatic rebuys per run; 0 = unlimited (default: {DEFAULT_MAX_REBUYS})",
    )
    profiling = ap.add_mutually_exclusive_group()
    profiling.add_argument(
        "--auto-profile", dest="auto_profile", action="store_true",
        help="learn each bot's style from observed play and auto-pick the counter-archetype (default)",
    )
    profiling.add_argument(
        "--no-auto-profile", dest="auto_profile", action="store_false",
        help="disable opponent profiling; always use the static --bot-type",
    )
    ap.set_defaults(auto_profile=True)
    ap.add_argument(
        "--profiles-path", default=None,
        help="bot profile JSON path (default: storage/bot_profiles.json or GAMBIT_BOT_PROFILES_PATH)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.inspect:
        if args.live:
            ap.error("--inspect cannot be combined with --live/--dry-run")
        result = browser_mod.inspect_mode(
            args.url,
            headless=True if args.headless else None,
            profile_dir=args.profile_dir,
            browser_path=args.browser_path,
        )
        return 1 if result.get("cancelled") else 0
    if args.opponents < 1 or args.opponents > 8:
        ap.error("--opponents must be between 1 and 8")
    if args.max_rebuys < 0:
        ap.error("--max-rebuys must be 0 (unlimited) or greater")
    if not math.isfinite(args.big_blind) or args.big_blind <= 0:
        ap.error("--big-blind must be greater than 0")
    if args.poll_ms < MIN_POLL_MS:
        args.poll_ms = MIN_POLL_MS
    return AutoPlayer(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
