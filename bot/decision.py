"""Deterministic bridge from the Gambit engines to concrete table actions.

Given a parsed table state, ``decide`` runs the existing Monte Carlo equity
engine (``engine/equity.py``) and the deterministic exploit matrix
(``engine/exploits.py``), then maps the playbook + EV verdict onto one of the
four legal UI actions: ``fold``, ``check``, ``call`` or ``raise`` (+ amount).

Mapping rules
-------------
* Exploit intent is read from the playbook action text:
  value bets / raises / stabs / steals -> raise, check-lines -> check,
  calls/overlimps -> call, folds/give-ups -> fold.
* A zero-bluff archetype (``bluff_frequency`` starts with "Zero") is never
  given a bluff raise: non-value raises are downgraded to a passive line.
* ``-EV Fold`` with ``to_call > 0`` always folds.
* Stabs / steals only fire when checked to (``to_call == 0``); facing a bet
  they convert to the verdict-appropriate call.
* A free check (``to_call == 0``) is never folded: if the fold button is the
  only one present the bot returns ``action="none"`` and simply does not act.
* The returned action is always one of ``available_buttons`` (or ``"none"``
  when no safe action exists).  Raise falls back raise -> call -> check ->
  fold.
* Raise size = midpoint of the playbook's pot-percentage range times the pot,
  clamped to ``[max(1.0, to_call), max(that, 1.5 * pot)]`` and rounded to 0.1.
"""

from __future__ import annotations

import random
import re
from typing import Any, Mapping

from engine.equity import (
    call_ev_bb,
    classify_verdict,
    monte_carlo_equity,
    r2,
    required_equity_pct,
    street_for_board,
)
from engine.exploits import BOT_TYPES, equity_tier, get_exploit

DEFAULT_ITERATIONS = 2500
DEFAULT_BOT_TYPE = "calling_station"
DEFAULT_OPPONENTS = 1

ACTION_NONE = "none"
ACTIONS = ("fold", "check", "call", "raise")

# Raise sizing bounds (in big blinds, relative to the current pot).
MIN_RAISE_BB = 1.0
MAX_RAISE_POT_MULTIPLE = 1.5

# Fallback pot fractions when the playbook action carries no explicit %.
_SIZING_FRACTION_BY_LABEL = {"small": 0.35, "medium": 0.55, "large": 0.75, "overbet": 1.10}
_DEFAULT_SIZING_FRACTION = 0.50
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Which actions the bot may take for each intent, in order of preference.
_FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    "raise": ("raise", "call", "check", "fold"),
    "call": ("call", "check", "fold"),
    "check": ("check", "call", "fold"),
    "fold": ("fold",),
    "none": ("check", "call", "fold"),
}

# Phrases that mark a raise as value-driven (never a bluff).  "Open-Raise for
# Value" / "Open-Raise / 3-Bet for Value" all contain "for value"; a bare
# "Steal Open-Raise" does not and is treated as a bluff-style raise.
_VALUE_MARKERS = (
    "value bet",
    "overbet value",
    "thin value bet",
    "raise for value",
    "3-bet for value",
    "for value",
)
_AGGRESSIVE_PREFIXES = (
    "open-raise",
    "raise for value",
    "value bet",
    "thin value bet",
    "overbet value",
    "bet ",
    "stab ",
    "steal ",
    "3-bet ",
)
_CHECKED_TO_ONLY_MARKERS = ("stab", "steal", "when checked to")


def classify_intent(action: str, bluff_frequency: str = "") -> str:
    """Map a playbook action string to a coarse intent.

    Returns ``raise`` | ``call`` | ``check`` | ``fold``.  The playbook is
    written as "<primary line>; <adjustment>", so the leading phrase decides.
    """
    a = (action or "").strip().lower()
    if not a:
        return "check"

    if a.startswith(_AGGRESSIVE_PREFIXES):
        intent = "raise"
    elif a.startswith(("check", "slow-play")):
        intent = "check"
    elif a.startswith(("call", "limp-trap", "flat")):
        intent = "call"
    elif a.startswith(("fold", "give up")):
        intent = "fold"
    else:
        # Unknown wording: scan for the strongest unambiguous marker.
        if any(m in a for m in _VALUE_MARKERS) or "stab" in a or "steal" in a:
            intent = "raise"
        elif "call" in a:
            intent = "call"
        elif "check" in a:
            intent = "check"
        elif "fold" in a:
            intent = "fold"
        else:
            intent = "check"

    # Zero-bluff archetypes (calling stations) never bluff-raise: only
    # value bets / value raises survive; stab/steal/bluff raises become checks.
    zero_bluff = "zero" in (bluff_frequency or "").strip().lower()
    is_bluff_raise = any(k in a for k in ("stab", "steal")) or ("bluff" in a and "value" not in a)
    if intent == "raise" and zero_bluff and is_bluff_raise and not any(m in a for m in _VALUE_MARKERS):
        return "check"
    return intent


def _is_checked_to_only(action: str) -> bool:
    a = (action or "").lower()
    if any(m in a for m in _VALUE_MARKERS):
        return False
    return any(marker in a for marker in _CHECKED_TO_ONLY_MARKERS)


def sizing_fraction(exploit: Mapping[str, Any]) -> float:
    """Pot fraction implied by a playbook cell.

    Uses the midpoint of an explicit range such as "Value Bet 65%–75% Pot"
    (-> 0.70); falls back to the sizing label (Small/Medium/Large/Overbet).
    """
    action = str(exploit.get("action") or "")
    pcts = [float(p) for p in _PERCENT_RE.findall(action)]
    if pcts:
        used = pcts[:2]
        fraction = (sum(used) / len(used)) / 100.0
    else:
        label = str(exploit.get("sizing") or "").strip().lower()
        fraction = _SIZING_FRACTION_BY_LABEL.get(label, _DEFAULT_SIZING_FRACTION)
    return round(max(0.0, fraction), 4)


def clamp_raise_amount(raw_amount: float, pot: float, to_call: float) -> float:
    """Clamp a raw raise size (bb) into legal/sane bounds, rounded to 0.1."""
    pot = max(0.0, float(pot))
    to_call = max(0.0, float(to_call))
    low = max(MIN_RAISE_BB, to_call)
    high = max(low, pot * MAX_RAISE_POT_MULTIPLE)
    amount = min(high, max(low, float(raw_amount)))
    return round(amount, 1)


def raise_amount(pot: float, to_call: float, exploit: Mapping[str, Any]) -> tuple[float, float, bool]:
    """Return ``(amount, fraction, was_clamped)`` for a raise intent."""
    fraction = sizing_fraction(exploit)
    raw = max(0.0, float(pot)) * fraction
    amount = clamp_raise_amount(raw, pot, to_call)
    # Rounding to 0.1 bb is not "clamping"; only a bound being hit is.
    was_clamped = abs(round(raw, 1) - amount) > 1e-9
    return amount, fraction, was_clamped


def _coerce_state(state: Any) -> dict[str, Any]:
    """Accept a GameState, a dict from GameState.as_dict(), or a raw mapping."""
    if state is None:
        raise ValueError("state is required")
    if hasattr(state, "as_dict"):
        data = state.as_dict()
    elif isinstance(state, Mapping):
        data = dict(state)
    else:
        raise TypeError(f"Unsupported state type: {type(state).__name__}")
    return {
        "hero_cards": list(data.get("hero_cards") or []),
        "board_cards": list(data.get("board_cards") or []),
        "pot": float(data.get("pot") or 0.0),
        "to_call": float(data.get("to_call") or 0.0),
        "available_buttons": [str(b).lower() for b in (data.get("available_buttons") or [])],
        "fingerprint": str(data.get("fingerprint") or ""),
    }


def decide(
    state: Any,
    bot_type: str = DEFAULT_BOT_TYPE,
    opponents: int = DEFAULT_OPPONENTS,
    iterations: int = DEFAULT_ITERATIONS,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Compute the concrete UI action for a parsed table state.

    ``state`` may be a ``bot.parser.GameState`` or an equivalent dict with
    ``hero_cards``, ``board_cards``, ``pot``, ``to_call`` and
    ``available_buttons``.  Raises ``ValueError`` for invalid inputs (bad
    bot_type, incomplete cards, duplicate cards, impossible board length).
    """
    st = _coerce_state(state)
    hero: list[str] = st["hero_cards"]
    board: list[str] = st["board_cards"]
    pot: float = max(0.0, st["pot"])
    to_call: float = max(0.0, st["to_call"])
    offered_buttons: list[str] = [b for b in st["available_buttons"] if b in ACTIONS]
    # Checking is impossible when facing a bet: ignore a stray/dual "check"
    # button so the bot never tries to check into a bet.
    buttons: list[str] = [b for b in offered_buttons if not (b == "check" and to_call > 0)]
    bot_type = (bot_type or DEFAULT_BOT_TYPE).strip()
    if bot_type not in BOT_TYPES:
        raise ValueError(f"Unknown bot_type: {bot_type!r} (expected one of {', '.join(BOT_TYPES)})")
    if len(hero) != 2:
        raise ValueError(f"hero must contain exactly 2 cards, got {hero!r}")
    if len(board) not in (0, 3, 4, 5):
        raise ValueError(f"board must contain 0, 3, 4 or 5 cards, got {len(board)}")
    all_cards = hero + board
    if len(set(all_cards)) != len(all_cards):
        raise ValueError("duplicate cards across hero and board")
    try:
        opponents = int(opponents)
    except (TypeError, ValueError):
        opponents = DEFAULT_OPPONENTS
    if opponents < 1 or opponents > 8:
        raise ValueError(f"opponents must be between 1 and 8, got {opponents!r}")
    iterations = int(iterations)
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    # ---- engines ---------------------------------------------------------
    sim = monte_carlo_equity(hero, board, opponents, iterations, rng=rng)
    equity_raw = float(sim["equity_pct"])
    equity = r2(equity_raw)
    street = street_for_board(board)
    required_raw = required_equity_pct(pot, to_call)
    required = r2(required_raw)
    ev = r2(call_ev_bb(equity_raw, pot, to_call))
    verdict, tone = classify_verdict(equity_raw, required_raw, to_call)
    exploit = get_exploit(bot_type, street, equity)
    tier = equity_tier(equity)

    # ---- intent + verdict reconciliation ----------------------------------
    notes: list[str] = []
    action_text = str(exploit["action"])
    intent = classify_intent(action_text, str(exploit.get("bluff_frequency") or ""))
    exploit_intent = intent

    if to_call > 0 and verdict == "-EV Fold":
        if intent != "fold":
            notes.append(f"verdict -EV Fold facing a bet overrides '{action_text}' -> fold")
        intent = "fold"
    elif intent == "raise" and to_call > 0 and _is_checked_to_only(action_text):
        notes.append(f"'{action_text}' only applies when checked to; facing a bet -> call")
        intent = "call"

    # ---- choose an available button --------------------------------------
    chosen: str | None = None
    for candidate in _FALLBACK_CHAINS.get(intent, _FALLBACK_CHAINS["none"]):
        if candidate in buttons:
            chosen = candidate
            break
    free_fold_guard = to_call <= 0 and chosen == "fold"
    if chosen is None:
        chosen = ACTION_NONE
        notes.append(f"no safe action available for intent '{intent}' (buttons: {buttons or 'none'})")
    elif chosen != intent and not free_fold_guard:
        if intent == "raise" and chosen == "call":
            notes.append("raise button unavailable -> call")
        elif intent == "raise" and chosen == "check":
            notes.append("raise/call unavailable -> check")
        elif chosen == "fold":
            notes.append(f"intent '{intent}' unavailable -> fold")
        elif chosen == "check":
            notes.append(f"intent '{intent}' unavailable -> check")
        elif chosen == "call":
            notes.append(f"intent '{intent}' unavailable -> call")

    # Free check is never folded.
    if to_call <= 0 and chosen == "fold":
        if "check" in buttons:
            chosen = "check"
            notes.append("free check kept (never fold when check is free)")
        else:
            chosen = ACTION_NONE
            notes.append("free check but no check button present; refusing to fold")

    # ---- raise sizing -----------------------------------------------------
    amount: float | None = None
    fraction: float | None = None
    if chosen == "raise":
        amount, fraction, was_clamped = raise_amount(pot, to_call, exploit)
        if was_clamped:
            notes.append(f"raise size clamped into [{max(MIN_RAISE_BB, to_call):.1f}, {max(max(MIN_RAISE_BB, to_call), pot * MAX_RAISE_POT_MULTIPLE):.1f}] bb")

    fingerprint = st["fingerprint"] or (
        f"{','.join(hero)}|{','.join(board)}|{pot:.2f}|{to_call:.2f}"
    )
    return {
        "action": chosen,
        "amount": amount,
        "intent": intent,
        "exploit_intent": exploit_intent,
        "equity_pct": equity,
        "win_pct": r2(sim["win_pct"]),
        "tie_pct": r2(sim["tie_pct"]),
        "required_equity_pct": required,
        "ev_bb": ev,
        "verdict": verdict,
        "verdict_tone": tone,
        "street": street,
        "tier": tier,
        "bot_type": bot_type,
        "opponents": opponents,
        "iterations": int(sim["iterations"]),
        "hero_cards": hero,
        "board_cards": board,
        "pot": pot,
        "to_call": to_call,
        "available_buttons": offered_buttons,
        "sizing_fraction": fraction,
        "exploit": exploit,
        "reasoning": exploit["reasoning"],
        "notes": notes,
        "fingerprint": fingerprint,
    }
