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
  when no safe action exists).  Intended raises fall back raise -> call ->
  check and intended calls fall back call -> check, never to fold; if the
  needed buttons are temporarily missing the bot returns ``"none"`` and waits
  for the next poll instead of folding a playable/+EV hand.
* Raise size = midpoint of the playbook's pot-percentage range times the pot,
  clamped to ``[max(1 bb, to_call), max(that, 1.5 * pot)]`` and to the hero's
  live stack, rounded to 0.1 chip.  Raises at >= 75% of the stack (or leaving
  <= 4 bb behind) are rounded up to an all-in shove.  ``decision["amount"]`` is
  always in table chips; BB constants are converted once using
  ``1 bb = big_blind`` chips (typically 2 chips on Gambit $1/$2 tables).

Strategy leak guards
--------------------
* Preflop weak offsuit trash is folded instead of open-limping.
* Facing a preflop raise (>= 4 bb) or 3-bet/all-in (>= 12 bb) the required
  equity gets a range-tightness penalty (+10% / +18%) and only genuinely
  strong hands (pairs, broadways, suited aces/connectors) continue.  Deep
  call-offs of 50-180 bb additionally require a premium holding.
* Turn/river bets of >= 60% pot (or all-in) get a +12% polarized-range
  penalty so weak single-pair hands do not stack off.
* Short stacks (<= 20 bb) use preflop push/fold and commit cleanly postflop
  at SPR <= 2.0 with true two pair+/overpair or better.  Deep stacks (>= 80
  bb) tighten one-pair stack-off thresholds at SPR >= 5.0.
* Zero-punt guardrails: non-premium hands are locked to call/fold facing a
  preflop 3-bet; paired-board/underpair "two pair" is not stack-off strong;
  single pairs never re-raise tight flop/turn raises; one-pair and pure
  high-card hands are capped against nit/trapper/tag; river 4-flush boards
  cap non-flush hands at check/fold.
"""

from __future__ import annotations

import math
import random
import re
from itertools import combinations
from typing import Any, Iterable, Mapping

from bot.parser import DEFAULT_BIG_BLIND_BB, normalize_opponent_status
from engine.equity import (
    call_ev_bb,
    classify_verdict,
    monte_carlo_equity,
    r2,
    required_equity_pct,
    street_for_board,
)
from engine.exploits import BOT_TYPES, equity_tier, get_exploit
from engine.profiler import evaluate_revealed_hand

DEFAULT_ITERATIONS = 2500
DEFAULT_BOT_TYPE = "calling_station"
DEFAULT_OPPONENTS = 1

ACTION_NONE = "none"
ACTIONS = ("fold", "check", "call", "raise")

# Raise sizing bounds (in big blinds, relative to the current pot).
MIN_RAISE_BB = 1.0
MAX_RAISE_POT_MULTIPLE = 1.5
SHOVE_STACK_FRACTION = 0.75
MIN_LEFT_BEHIND_SHOVE_BB = 4.0

# Strategy leak guards (all in bb / percent equity).
TRASH_OFFSUIT = frozenset({"J5o", "Q6o", "95o", "82o", "73o", "K3o", "54o", "Q4o"})
PLAYABLE_SUITED_CONNECTORS = frozenset({"T9s", "98s", "87s"})
PREFLOP_OPEN_RAISE_MIN_BB = 2.5
PREFLOP_OPEN_RAISE_MAX_BB = 3.0
PREFLOP_OPEN_RAISE_DEFAULT_BB = 2.75
PREFLOP_RAISE_TO_CALL_BB = 4.0
PREFLOP_3BET_TO_CALL_BB = 12.0
PREFLOP_RAISE_REQUIRED_PENALTY = 10.0
PREFLOP_3BET_REQUIRED_PENALTY = 18.0
PREFLOP_3BET_REQUIRED_PENALTIES: dict[str, float] = {
    "nit": 18.0,
    "trapper": 18.0,
    "calling_station": 18.0,
    "tag": 12.0,
    "lag": 8.0,
}
DEEP_CALL_OFF_TO_CALL_BB = 50.0
LARGE_BET_POT_FRACTION = 0.60
LARGE_BET_REQUIRED_PENALTY = 12.0
SHORT_STACK_BB = 20.0
SHORT_STACK_COMMIT_SPR = 2.0
DEEP_STACK_BB = 80.0
DEEP_SPR = 5.0
DEEP_ONE_PAIR_REQUIRED_PENALTY = 8.0
DEFAULT_ACTIVE_OPPONENTS_MAX = 5

# Zero-punt / max-winrate guardrails.
TIGHT_BOTS = frozenset({"nit", "trapper", "tag"})
PREFLOP_4BET_PREMIUM = frozenset({"AA", "KK", "QQ", "AKs", "AKo"})
PREFLOP_4BET_LAG_PREMIUM = "JJ"
ONE_PAIR_STACK_OFF_MAX_TO_CALL_BB = 35.0
ONE_PAIR_TOTAL_POT_COMMIT_MAX_BB = 40.0
PURE_HIGH_CARD_TURN_RIVER_BET_POT_FRACTION = 0.40
PURE_HIGH_CARD_TURN_RIVER_BET_MIN_BB = 10.0
FOUR_FLUSH_RIVER_BET_POT_FRACTION = 0.30

_RANKS = "23456789TJQKA"

# Fallback pot fractions when the playbook action carries no explicit %.
_SIZING_FRACTION_BY_LABEL = {"small": 0.35, "medium": 0.55, "large": 0.75, "overbet": 1.10}
_DEFAULT_SIZING_FRACTION = 0.50
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Which actions the bot may take for each intent, in order of preference.
_FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    # Never fall back to folding an intended call/raise/check line: if the
    # needed button is temporarily missing the safe action is a no-op wait.
    "raise": ("raise", "call", "check"),
    "call": ("call", "check"),
    "check": ("check", "call"),
    "fold": ("fold",),
    "none": ("check", "call"),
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


def _normalize_big_blind(big_blind: float | None) -> float:
    """Return a valid positive big-blind chip value (1.0 fallback)."""
    try:
        bb = float(big_blind) if big_blind is not None else DEFAULT_BIG_BLIND_BB
    except (TypeError, ValueError):
        bb = DEFAULT_BIG_BLIND_BB
    if not math.isfinite(bb) or bb <= 0:
        bb = DEFAULT_BIG_BLIND_BB
    return bb


def clamp_raise_amount(
    raw_amount: float,
    pot: float,
    to_call: float,
    hero_stack: float | None = None,
    big_blind: float = DEFAULT_BIG_BLIND_BB,
    *,
    max_pot_multiple: float | None = MAX_RAISE_POT_MULTIPLE,
) -> float:
    """Clamp a raw raise size in **chips** into legal/sane/stack bounds.

    ``raw_amount``, ``pot``, ``to_call`` and ``hero_stack`` are all table
    chips.  Big-blind constants are converted exactly once with
    ``chips = bb * big_blind`` (never multiplied twice).

    When ``hero_stack`` is supplied the raise can never exceed the live stack,
    and an intended bet of at least 75% of the stack (or one that would leave
    only 1-4 bb behind) becomes a clean all-in shove.
    """
    pot = max(0.0, float(pot))
    to_call = max(0.0, float(to_call))
    bb = _normalize_big_blind(big_blind)
    min_raise_chips = MIN_RAISE_BB * bb
    low = max(min_raise_chips, to_call)
    if max_pot_multiple is None:
        high = float("inf")
    else:
        high = max(low, pot * float(max_pot_multiple))
    stack = 0.0
    if hero_stack is not None:
        try:
            candidate = float(hero_stack)
            if math.isfinite(candidate) and candidate > 0:
                stack = candidate
        except (TypeError, ValueError):
            stack = 0.0
    raw = float(raw_amount)
    left_behind_chips = MIN_LEFT_BEHIND_SHOVE_BB * bb
    if stack > 0:
        if stack <= low:
            return round(stack, 1)
        if raw >= stack * SHOVE_STACK_FRACTION:
            return round(stack, 1)
        high = min(high, stack)
        amount = min(high, max(low, raw))
        if amount >= stack * SHOVE_STACK_FRACTION or (0.0 < stack - amount <= left_behind_chips):
            amount = stack
        return round(amount, 1)
    amount = min(high, max(low, raw))
    return round(amount, 1)


def raise_amount(
    pot: float,
    to_call: float,
    exploit: Mapping[str, Any],
    hero_stack: float | None = None,
    big_blind: float = DEFAULT_BIG_BLIND_BB,
) -> tuple[float, float, bool]:
    """Return ``(amount_chips, fraction, was_clamped)`` for a raise intent."""
    fraction = sizing_fraction(exploit)
    raw = max(0.0, float(pot)) * fraction
    amount = clamp_raise_amount(
        raw, pot, to_call, hero_stack=hero_stack, big_blind=big_blind
    )
    # Rounding to 0.1 chip is not "clamping"; only a bound being hit is.
    was_clamped = abs(round(raw, 1) - amount) > 1e-9
    return amount, fraction, was_clamped


# ---------------------------------------------------------------------------
# Hole-card / stack / opponent helpers
# ---------------------------------------------------------------------------

def _rank_value(rank: str) -> int:
    return _RANKS.index(rank.upper()) if rank and rank.upper() in _RANKS else -1


def preflop_hand_info(hero_cards: Any) -> dict[str, Any]:
    """Classify two hero cards for preflop leak gates.

    Returns a feature dict with ``code`` (e.g. ``AKs`` / ``Q6o`` / ``AA``),
    pair/broadway/suited/ace/connector flags and normalized rank indices.
    Malformed input yields conservative all-false flags.
    """
    info: dict[str, Any] = {
        "valid": False,
        "code": "",
        "high": "",
        "low": "",
        "high_idx": -1,
        "low_idx": -1,
        "is_pair": False,
        "is_suited": False,
        "is_broadway": False,
        "has_ace": False,
        "is_suited_ace": False,
        "is_suited_connector": False,
        "gap": 99,
    }
    try:
        cards = list(hero_cards or [])
    except TypeError:
        return info
    if len(cards) != 2 or not all(isinstance(c, str) and len(c) >= 2 for c in cards):
        return info
    r1, s1 = cards[0][0].upper(), cards[0][1].lower()
    r2, s2 = cards[1][0].upper(), cards[1][1].lower()
    i1, i2 = _rank_value(r1), _rank_value(r2)
    if i1 < 0 or i2 < 0:
        return info
    high_idx, low_idx = (i1, i2) if i1 >= i2 else (i2, i1)
    high, low = _RANKS[high_idx], _RANKS[low_idx]
    is_pair = high_idx == low_idx
    is_suited = s1 == s2
    if is_pair:
        code = high + low
    else:
        code = high + low + ("s" if is_suited else "o")
    is_broadway = high_idx >= _RANKS.index("T") and low_idx >= _RANKS.index("T")
    has_ace = high_idx == _RANKS.index("A")
    is_suited_ace = is_suited and has_ace and not is_pair
    gap = high_idx - low_idx
    is_suited_connector = is_suited and not is_pair and gap == 1
    info.update(
        valid=True,
        code=code,
        high=high,
        low=low,
        high_idx=high_idx,
        low_idx=low_idx,
        is_pair=is_pair,
        is_suited=is_suited,
        is_broadway=is_broadway,
        has_ace=has_ace,
        is_suited_ace=is_suited_ace,
        is_suited_connector=is_suited_connector,
        gap=gap,
    )
    return info


def is_weak_offsuit_trash(info: Mapping[str, Any]) -> bool:
    """True for weak offsuit trash hands that should never open-limp."""
    if not info.get("valid") or info.get("is_pair") or info.get("is_suited"):
        return False
    code = str(info.get("code") or "")
    if code in TRASH_OFFSUIT:
        return True
    if info.get("is_broadway") or info.get("has_ace"):
        return False
    return True


def is_open_raise_preflop_hand(info: Mapping[str, Any]) -> bool:
    """Strong/medium hands opened to 2.5-3 bb in unopened or limped pots.

    Range: 66+, ATs+, AJo+, KQs, KQo, QJs and JTs.
    """
    if not info.get("valid"):
        return False
    high_idx = int(info.get("high_idx", -1))
    low_idx = int(info.get("low_idx", -1))
    is_suited = bool(info.get("is_suited"))
    if info.get("is_pair"):
        return low_idx >= _RANKS.index("6")
    # ATs+ / AJo+ (suited aces with T+ kicker, offsuit aces with J+ kicker).
    if info.get("has_ace"):
        if is_suited:
            return low_idx >= _RANKS.index("T")
        return low_idx >= _RANKS.index("J")
    if high_idx == _RANKS.index("K") and low_idx == _RANKS.index("Q"):
        return True
    if high_idx == _RANKS.index("Q") and low_idx == _RANKS.index("J") and is_suited:
        return True
    if high_idx == _RANKS.index("J") and low_idx == _RANKS.index("T") and is_suited:
        return True
    return False


def is_playable_preflop_hand(info: Mapping[str, Any]) -> bool:
    """Playable hands that must not be folded purely on 6-way raw equity.

    Range: 22+, A2s+, ATo+, KTs+, KJo+, QTs+, JTs, T9s, 98s, 87s.
    """
    if not info.get("valid"):
        return False
    if info.get("is_pair") or info.get("is_suited_ace"):
        return True
    high_idx = int(info.get("high_idx", -1))
    low_idx = int(info.get("low_idx", -1))
    is_suited = bool(info.get("is_suited"))
    if info.get("has_ace") and low_idx >= _RANKS.index("T"):
        return True
    if high_idx == _RANKS.index("K"):
        if is_suited and low_idx >= _RANKS.index("T"):  # KTs+
            return True
        if not is_suited and low_idx >= _RANKS.index("J"):  # KJo+
            return True
    if high_idx == _RANKS.index("Q") and is_suited and low_idx >= _RANKS.index("T"):  # QTs+
        return True
    if info.get("code") in PLAYABLE_SUITED_CONNECTORS:
        return True
    if high_idx == _RANKS.index("J") and low_idx == _RANKS.index("T") and is_suited:
        return True
    return False


def is_strong_preflop_hand(info: Mapping[str, Any]) -> bool:
    """Genuinely strong continue range vs a raise: pairs/broadways/aces/connectors."""
    if not info.get("valid"):
        return False
    return bool(
        info.get("is_pair")
        or info.get("is_broadway")
        or info.get("is_suited_ace")
        or info.get("is_suited_connector")
    )


def is_premium_preflop_hand(info: Mapping[str, Any]) -> bool:
    """Premium continue range for huge 50-180 bb preflop call-offs."""
    if not info.get("valid"):
        return False
    return bool(info.get("is_pair") or info.get("is_broadway") or info.get("is_suited_ace"))


def is_preflop_4bet_lock_premium(info: Mapping[str, Any], bot_type: str = "") -> bool:
    """True only for hands allowed to 4-bet a preflop 3-bet.

    Premiums are AA/KK/QQ/AKs/AKo; JJ is allowed strictly versus ``lag``.
    Everything else is locked to call/fold facing a 3-bet.
    """
    if not info.get("valid"):
        return False
    code = str(info.get("code") or "")
    if code in PREFLOP_4BET_PREMIUM:
        return True
    return code == PREFLOP_4BET_LAG_PREMIUM and (bot_type or "").lower() == "lag"


def is_short_stack_push_hand(info: Mapping[str, Any]) -> bool:
    """Strong hands shoved at <= 20 bb preflop (no min-raise/limp)."""
    if not info.get("valid"):
        return False
    return bool(info.get("is_pair") or info.get("is_broadway") or info.get("is_suited_ace"))


def active_opponent_count(state: Any, fallback: int = DEFAULT_OPPONENTS) -> int:
    """Count non-folded opponents clamped to ``1..5`` for equity simulation.

    Uses parsed opponent seats when available; otherwise falls back to the
    configured ``--opponents`` value.  Always returns a value in ``1..5``.
    """
    opponents = None
    if hasattr(state, "opponents"):
        opponents = getattr(state, "opponents", None)
    elif isinstance(state, Mapping):
        opponents = state.get("opponents")
    try:
        fallback_n = int(fallback)
    except (TypeError, ValueError):
        fallback_n = DEFAULT_OPPONENTS
    count = 0
    if isinstance(opponents, (list, tuple)) and opponents:
        for seat in opponents:
            if isinstance(seat, Mapping):
                raw_status = seat.get("status") or ""
                name = str(seat.get("seat_name") or seat.get("name") or "")
            elif isinstance(seat, str):
                raw_status = ""
                name = seat
            else:
                raw_status = getattr(seat, "status", "") or ""
                name = str(getattr(seat, "seat_name", "") or "")
            status = normalize_opponent_status(raw_status) or str(raw_status)
            if not status and not name and not isinstance(seat, (Mapping, str)):
                continue
            if status.strip().upper() in ("FOLD", "FOLDS", "FOLDED"):
                continue
            if not name and not status:
                continue
            count += 1
        if count == 0:
            count = 1
    else:
        count = fallback_n
    return max(1, min(DEFAULT_ACTIVE_OPPONENTS_MAX, count))


def _coerce_state(state: Any) -> dict[str, Any]:
    """Accept a GameState, a dict from GameState.as_dict(), or a raw mapping."""
    if state is None:
        raise ValueError("state is required")
    opponents: Any = None
    if hasattr(state, "as_dict"):
        data = state.as_dict()
        opponents = getattr(state, "opponents", None)
    elif isinstance(state, Mapping):
        data = dict(state)
        opponents = data.get("opponents")
    else:
        raise TypeError(f"Unsupported state type: {type(state).__name__}")
    raw_stack = data.get("hero_stack")
    if raw_stack is None and hasattr(state, "hero_stack"):
        raw_stack = getattr(state, "hero_stack", 0.0)
    try:
        hero_stack = max(0.0, float(raw_stack or 0.0))
    except (TypeError, ValueError):
        hero_stack = 0.0
    if not math.isfinite(hero_stack):
        hero_stack = 0.0
    raw_bb = data.get("big_blind")
    try:
        big_blind = float(raw_bb) if raw_bb is not None else DEFAULT_BIG_BLIND_BB
    except (TypeError, ValueError):
        big_blind = DEFAULT_BIG_BLIND_BB
    if not math.isfinite(big_blind) or big_blind <= 0:
        big_blind = DEFAULT_BIG_BLIND_BB
    return {
        "hero_cards": list(data.get("hero_cards") or []),
        "board_cards": list(data.get("board_cards") or []),
        "pot": float(data.get("pot") or 0.0),
        "to_call": float(data.get("to_call") or 0.0),
        "available_buttons": [str(b).lower() for b in (data.get("available_buttons") or [])],
        "fingerprint": str(data.get("fingerprint") or ""),
        "hero_stack": hero_stack,
        "big_blind": big_blind,
        "opponents": opponents,
    }


def _facing_all_in(st: Mapping[str, Any], to_call: float) -> bool:
    opponents = st.get("opponents")
    if isinstance(opponents, (list, tuple)):
        for seat in opponents:
            if isinstance(seat, Mapping):
                status = str(seat.get("status") or "")
            else:
                status = str(getattr(seat, "status", "") or "")
            if status.strip().upper() == "ALL-IN":
                return True
    hero_stack = float(st.get("hero_stack") or 0.0)
    if hero_stack > 0 and to_call >= hero_stack - 1e-9:
        return True
    return False


def _card_rank(card: str) -> str:
    return card[0].upper() if isinstance(card, str) and len(card) >= 1 else ""


def _card_suit(card: str) -> str:
    return card[1].lower() if isinstance(card, str) and len(card) >= 2 else ""


def _board_has_four_straight(board_ranks: Iterable[str]) -> bool:
    """True when four distinct board ranks fit inside a 5-card straight."""
    values = sorted({_rank_value(r) for r in board_ranks if _rank_value(r) >= 0})
    if len(values) < 4:
        return False
    windows = [set(range(start, start + 5)) for start in range(0, 9)]
    windows.append({12, 0, 1, 2, 3})  # A-2-3-4-5 wheel
    for combo in combinations(values, 4):
        combo_set = set(combo)
        if any(combo_set <= window for window in windows):
            return True
    return False


def _board_features(hero: list[str], board: list[str]) -> dict[str, Any]:
    """Board texture facts used by the zero-punt hand-strength gates."""
    hero_suits = [_card_suit(c) for c in hero]
    board_suits = [_card_suit(c) for c in board]
    suit_counts: dict[str, int] = {}
    for suit in board_suits:
        if suit:
            suit_counts[suit] = suit_counts.get(suit, 0) + 1
    max_suit_count = max(suit_counts.values(), default=0)
    # Three or more of one suit on the board is treated as monotone/flushy.
    monotone = len(board) >= 3 and max_suit_count >= 3
    four_flush_suit = next(
        (suit for suit, count in suit_counts.items() if count >= 4), ""
    )
    board_ranks = [_card_rank(c) for c in board]
    four_straight = _board_has_four_straight(board_ranks)
    return {
        "monotone": monotone,
        "four_straight": four_straight,
        "four_flush_suit": four_flush_suit,
        "hero_has_four_flush_suit": bool(
            four_flush_suit and four_flush_suit in hero_suits
        ),
        "suit_counts": suit_counts,
    }


def _made_hand_features(
    hero: list[str],
    board: list[str],
    board_features: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify Hero's made hand, with strict stack-off strength semantics.

    A paired-board underpair / single-hole-card two pair (e.g. 77 on 9-4-J-4)
    is NOT two-pair-plus or top-pair-plus: ``two_pair_plus`` requires a true
    two pair using both hole cards, trips/straight/flush/full house/quads/SF,
    or an AA/KK/QQ overpair on a non-monotone, non-4-straight board.
    """
    empty: dict[str, Any] = {
        "valid": False,
        "rank_class": None,
        "is_one_pair": False,
        "is_two_pair_plus": False,
        "two_pair_plus": False,
        "is_two_pair": False,
        "is_top_pair_plus": False,
        "top_pair_plus": False,
        "is_top_pair": False,
        "is_true_two_pair": False,
        "is_overpair": False,
        "is_pure_high_card": False,
        "has_hole_pair": False,
        "monotone_board": False,
        "four_straight_board": False,
        "four_flush_suit": "",
        "hero_has_four_flush_suit": False,
    }
    if len(board) < 3 or len(hero) != 2:
        return empty
    verdict = evaluate_revealed_hand(hero, board)
    rank_class = verdict.get("rank_class")
    if not verdict.get("valid") or rank_class is None:
        return empty
    features = dict(board_features) if board_features is not None else _board_features(hero, board)

    hole_ranks = [_card_rank(c) for c in hero]
    board_ranks = [_card_rank(c) for c in board]
    board_vals = [_rank_value(r) for r in board_ranks if _rank_value(r) >= 0]
    hole_vals = [_rank_value(r) for r in hole_ranks if _rank_value(r) >= 0]
    top_board_val = max(board_vals) if board_vals else -1
    is_pocket_pair = len(hole_ranks) == 2 and hole_ranks[0] == hole_ranks[1] and hole_ranks[0] != ""
    has_hole_pair = bool(
        is_pocket_pair or any(rank and rank in board_ranks for rank in hole_ranks)
    )
    # True two pair uses BOTH hole cards to pair two board ranks (not a
    # pocket pair + board pair and not a single-hole-card pair on a paired board).
    is_true_two_pair = bool(
        rank_class == 7
        and not is_pocket_pair
        and hole_ranks[0]
        and hole_ranks[1]
        and hole_ranks[0] != hole_ranks[1]
        and hole_ranks[0] in board_ranks
        and hole_ranks[1] in board_ranks
    )
    is_overpair = bool(
        is_pocket_pair
        and hole_vals
        and hole_vals[0] > top_board_val
    )
    overpair_premium = bool(
        is_overpair
        and hole_ranks[0] in ("A", "K", "Q")
        and not features.get("monotone")
        and not features.get("four_straight")
    )
    is_two_pair_plus = bool(
        rank_class <= 6
        or (rank_class == 7 and is_true_two_pair)
        or overpair_premium
    )
    is_one_pair = bool(
        rank_class == 8 or (rank_class == 7 and not is_true_two_pair)
    )
    is_top_pair = bool(
        rank_class == 8
        and not is_pocket_pair
        and not is_overpair
        and any(rank and _rank_value(rank) == top_board_val for rank in hole_ranks)
    )
    is_pure_high_card = bool(not has_hole_pair and rank_class >= 8)
    return {
        "valid": True,
        "rank_class": int(rank_class),
        "is_one_pair": is_one_pair,
        "is_two_pair_plus": is_two_pair_plus,
        "two_pair_plus": is_two_pair_plus,
        "is_two_pair": is_true_two_pair,
        # Stack-off strong flag: paired-board false two pair is NOT here.
        "is_top_pair_plus": is_two_pair_plus,
        "top_pair_plus": is_two_pair_plus,
        "is_top_pair": is_top_pair,
        "is_true_two_pair": is_true_two_pair,
        "is_overpair": is_overpair,
        "is_pure_high_card": is_pure_high_card,
        "has_hole_pair": has_hole_pair,
        "monotone_board": bool(features.get("monotone")),
        "four_straight_board": bool(features.get("four_straight")),
        "four_flush_suit": str(features.get("four_flush_suit") or ""),
        "hero_has_four_flush_suit": bool(features.get("hero_has_four_flush_suit")),
    }


def decide(
    state: Any,
    bot_type: str = DEFAULT_BOT_TYPE,
    opponents: int | None = None,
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
    hero_stack: float = st["hero_stack"]
    big_blind: float = st["big_blind"]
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
    if opponents is None:
        # Derive the live count from parsed non-folded seats (clamped 1..5)
        # when the caller does not pass an explicit override.
        opponents = active_opponent_count(state)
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
    stack_bb = (hero_stack / big_blind) if hero_stack > 0 else 0.0
    to_call_bb = (to_call / big_blind) if big_blind > 0 else to_call
    spr = (hero_stack / max(pot, 1.0)) if hero_stack > 0 else 0.0
    is_short_stack = 0.0 < stack_bb <= SHORT_STACK_BB
    is_deep_stack = stack_bb >= DEEP_STACK_BB
    facing_all_in = _facing_all_in(st, to_call)
    hand_info = preflop_hand_info(hero)
    board_features = _board_features(hero, board)
    made = _made_hand_features(hero, board, board_features)

    # ---- strategy leak guards / required-equity penalties ----------------
    notes: list[str] = []
    required_penalty = 0.0
    force_fold_reason: str | None = None
    short_push = False
    commit_allin = False
    preflop_unopened_or_limped = False
    preflop_open_raise_override = False

    if street == "Preflop":
        preflop_unopened_or_limped = to_call_bb <= 1.0 + 1e-9 and not facing_all_in
        if is_weak_offsuit_trash(hand_info):
            force_fold_reason = f"preflop trash hand {hand_info.get('code') or 'offsuit'} folds (never open-limp)"

        if to_call_bb >= PREFLOP_RAISE_TO_CALL_BB or (facing_all_in and to_call > 0):
            if to_call_bb >= PREFLOP_3BET_TO_CALL_BB or facing_all_in:
                penalty_3bet = PREFLOP_3BET_REQUIRED_PENALTIES.get(
                    bot_type, PREFLOP_3BET_REQUIRED_PENALTY
                )
                required_penalty += penalty_3bet
                notes.append(
                    f"preflop 3-bet/all-in range-tightness penalty +{penalty_3bet:.0f}% "
                    f"required equity (archetype: {bot_type})"
                )
            else:
                required_penalty += PREFLOP_RAISE_REQUIRED_PENALTY
                notes.append(
                    f"preflop raise range-tightness penalty +{PREFLOP_RAISE_REQUIRED_PENALTY:.0f}% required equity"
                )
            deep_call_off = to_call_bb >= DEEP_CALL_OFF_TO_CALL_BB
            strong_enough = is_strong_preflop_hand(hand_info)
            if deep_call_off and not is_premium_preflop_hand(hand_info):
                strong_enough = False
            if not strong_enough:
                force_fold_reason = (
                    f"preflop raise defense folds {hand_info.get('code') or 'weak hand'}"
                    + (" vs 50-180 bb call-off" if deep_call_off else "")
                )

        if is_short_stack:
            if is_short_stack_push_hand(hand_info):
                short_push = True
            else:
                force_fold_reason = "short-stack preflop push/fold: junk folds"
    else:
        large_bet = to_call > 0 and (
            facing_all_in
            or (street in ("Turn", "River") and to_call >= LARGE_BET_POT_FRACTION * max(pot, 1e-9))
        )
        if large_bet and street in ("Turn", "River"):
            required_penalty += LARGE_BET_REQUIRED_PENALTY
            notes.append(
                f"{street.lower()} large bet/all-in polarized-range penalty +{LARGE_BET_REQUIRED_PENALTY:.0f}% required equity"
            )
        if is_deep_stack and spr >= DEEP_SPR and to_call > 0 and made["is_one_pair"]:
            required_penalty += DEEP_ONE_PAIR_REQUIRED_PENALTY
            notes.append(
                f"deep stack (SPR {spr:.1f}) one-pair stack-off threshold +{DEEP_ONE_PAIR_REQUIRED_PENALTY:.0f}% required equity"
            )
        if is_short_stack and spr <= SHORT_STACK_COMMIT_SPR and made["is_top_pair_plus"]:
            commit_allin = True
            notes.append(
                "short-stack postflop commit: SPR <= 2.0 with two pair+/overpair -> commit cleanly"
            )

    effective_required_raw = min(100.0, required_raw + required_penalty)
    required = r2(effective_required_raw)
    ev = r2(call_ev_bb(equity_raw, pot, to_call))
    verdict, tone = classify_verdict(equity_raw, effective_required_raw, to_call)
    exploit = get_exploit(bot_type, street, equity)
    tier = equity_tier(equity)

    # ---- intent + verdict reconciliation ----------------------------------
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

    # Strategy gates override the playbook where a leak was detected.
    if force_fold_reason:
        if intent != "fold":
            notes.append(f"{force_fold_reason}")
        elif force_fold_reason not in notes:
            notes.append(force_fold_reason)
        intent = "fold"
    elif short_push:
        # Preflop <= 20 bb: shove strong hands, never min-raise/limp.
        if to_call >= hero_stack > 0 and "call" in buttons:
            intent = "call"
            notes.append("short-stack preflop push/fold: call all-in with strong hand")
        else:
            intent = "raise"
            notes.append("short-stack preflop push/fold: shove all-in (no min-raise/limp)")
    elif commit_allin:
        if to_call >= hero_stack > 0 and "call" in buttons:
            intent = "call"
            notes.append("short-stack commit: call all-in with two pair+/overpair")
        else:
            intent = "raise"
            notes.append("short-stack commit: shove all-in with two pair+/overpair")
    elif street == "Preflop" and preflop_unopened_or_limped:
        code = str(hand_info.get("code") or "playable")
        if is_open_raise_preflop_hand(hand_info):
            if intent != "raise":
                intent = "raise"
                preflop_open_raise_override = True
                notes.append(
                    f"playable preflop hand {code} open-raises to "
                    f"{PREFLOP_OPEN_RAISE_MIN_BB:g}-{PREFLOP_OPEN_RAISE_MAX_BB:g} bb"
                )
        elif is_playable_preflop_hand(hand_info):
            if intent == "fold" or (to_call > 0 and intent == "check"):
                if to_call > 0:
                    intent = "call"
                    notes.append(
                        f"playable preflop hand {code} calls/iso-raises instead of folding on raw multiway equity"
                    )
                else:
                    intent = "check"
                    notes.append(
                        f"playable preflop hand {code} checks instead of folding on raw multiway equity"
                    )

    # A playable hand with a positive call expectation must not be folded just
    # because raw 6-way equity lands in the <35% "Weak" bucket (e.g. QJs/KQo).
    if (
        not force_fold_reason
        and not short_push
        and street == "Preflop"
        and intent == "fold"
        and verdict in ("+EV Call", "Marginal Call")
        and ev > 0
        and is_playable_preflop_hand(hand_info)
    ):
        intent = "call"
        notes.append(
            f"playable preflop hand {hand_info.get('code') or 'hand'} stays in with +EV call "
            "(raw multiway equity bucket ignored)"
        )

    if (
        not commit_allin
        and not short_push
        and is_deep_stack
        and spr >= DEEP_SPR
        and to_call > 0
        and made["is_one_pair"]
        and intent == "raise"
    ):
        intent = "call" if "call" in buttons else "check"
        notes.append("deep-stack one-pair pot control: do not raise/stack off at SPR >= 5.0")

    # ---- zero-punt / max-winrate guardrails ------------------------------
    tight_bot = bot_type in TIGHT_BOTS
    facing_preflop_3bet = street == "Preflop" and to_call_bb >= PREFLOP_3BET_TO_CALL_BB
    to_call_pct = (to_call / max(pot, 1e-9)) if to_call > 0 else 0.0
    total_pot_commit_bb = ((pot + to_call) / big_blind) if big_blind > 0 else 0.0

    # A. Preflop 4-bet lock: only true premiums may re-raise a 3-bet.
    if facing_preflop_3bet and not is_preflop_4bet_lock_premium(hand_info, bot_type):
        code = str(hand_info.get("code") or "non-premium")
        had_raise_intent = intent == "raise"
        if intent == "raise" or intent == "call":
            if equity_raw >= effective_required_raw and "call" in buttons:
                intent = "call"
            else:
                intent = "fold"
        elif intent == "check":
            intent = "fold"
        if had_raise_intent or intent in ("call", "fold"):
            lock_note = (
                f"preflop 4-bet lock: non-premium {code} capped at call/fold vs 3-bet"
            )
            if lock_note not in notes:
                notes.append(lock_note)

    # C1. Tight-bot flop/turn raise respect: never re-raise with one pair.
    if (
        tight_bot
        and street in ("Flop", "Turn")
        and to_call > 0
        and made["is_one_pair"]
        and intent == "raise"
    ):
        if equity_raw >= effective_required_raw and "call" in buttons:
            intent = "call"
        else:
            intent = "fold"
        notes.append(
            f"tight-bot one-pair raise cap: never re-raise {bot_type} flop/turn "
            "raise with a single pair -> call/fold"
        )

    # C2. One-pair / pure high-card stack-off cap versus tight archetypes.
    if tight_bot and to_call > 0 and not made["is_two_pair_plus"]:
        if (
            street in ("Turn", "River")
            and made["is_pure_high_card"]
            and (
                to_call_pct >= PURE_HIGH_CARD_TURN_RIVER_BET_POT_FRACTION
                or to_call_bb >= PURE_HIGH_CARD_TURN_RIVER_BET_MIN_BB
            )
        ):
            intent = "fold"
            notes.append(
                f"pure high card turn/river stack-off cap vs {bot_type}: "
                f"bet {to_call_pct:.0%} pot / {to_call_bb:.1f} bb -> fold"
            )
        elif to_call_bb > ONE_PAIR_STACK_OFF_MAX_TO_CALL_BB or (
            street in ("Turn", "River")
            and total_pot_commit_bb > ONE_PAIR_TOTAL_POT_COMMIT_MAX_BB
        ):
            intent = "fold"
            hand_label = "one-pair" if made["is_one_pair"] else "non-strong"
            notes.append(
                f"one-pair stack-off cap vs {bot_type}: {hand_label} hand "
                f"to_call {to_call_bb:.1f} bb / total pot commitment "
                f"{total_pot_commit_bb:.1f} bb -> fold"
            )

    # C3. River 4-flush guard: non-flush hands check/fold versus >=30% pot bets.
    if (
        street == "River"
        and made["four_flush_suit"]
        and not made["hero_has_four_flush_suit"]
    ):
        if to_call > 0 and to_call_pct >= FOUR_FLUSH_RIVER_BET_POT_FRACTION:
            intent = "fold"
            notes.append(
                "river 4-flush guard: board has four cards to a flush and Hero "
                f"does not hold that suit; {to_call_pct:.0%} pot bet -> fold"
            )
        else:
            if intent == "raise":
                if to_call > 0 and equity_raw >= effective_required_raw and "call" in buttons:
                    intent = "call"
                elif to_call > 0:
                    intent = "fold"
                else:
                    intent = "check"
            notes.append(
                "river 4-flush guard: board has four cards to a flush and Hero "
                "does not hold that suit -> cap at check/fold"
            )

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
        if to_call <= 0 and "fold" in buttons:
            notes.append("free check but no check button present; refusing to fold")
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

    # A raise that would exceed the live stack is simply an all-in call.
    if chosen == "raise" and hero_stack > 0 and to_call >= hero_stack - 1e-9 and "call" in buttons:
        chosen = "call"
        notes.append("raise exceeds live stack -> call all-in")

    # ---- raise sizing (all amounts in table chips) ------------------------
    amount: float | None = None
    fraction: float | None = None
    if chosen == "raise":
        if (short_push or commit_allin) and hero_stack > 0:
            amount = round(hero_stack, 1)
            fraction = None
        elif preflop_open_raise_override:
            target_bb = PREFLOP_OPEN_RAISE_DEFAULT_BB
            target_chips = target_bb * big_blind
            amount = clamp_raise_amount(
                target_chips,
                pot,
                to_call,
                hero_stack=hero_stack if hero_stack > 0 else None,
                big_blind=big_blind,
                max_pot_multiple=None,
            )
            fraction = None
            notes.append(
                f"open-raise sized to {amount:.1f} chips "
                f"({amount / big_blind:.1f} bb)"
            )
            if hero_stack > 0 and amount >= hero_stack - 1e-9:
                notes.append(
                    f"raise sized to all-in shove ({hero_stack:.1f} chips, "
                    f"{hero_stack / big_blind:.1f} bb)"
                )
        else:
            amount, fraction, was_clamped = raise_amount(
                pot,
                to_call,
                exploit,
                hero_stack=hero_stack if hero_stack > 0 else None,
                big_blind=big_blind,
            )
            if was_clamped:
                min_bound = max(MIN_RAISE_BB * big_blind, to_call)
                high_bound = max(min_bound, pot * MAX_RAISE_POT_MULTIPLE)
                if hero_stack > 0:
                    high_bound = max(min(hero_stack, high_bound), min_bound)
                notes.append(
                    f"raise size clamped into [{min_bound:.1f}, {high_bound:.1f}] chips "
                    f"({min_bound / big_blind:.1f}-{high_bound / big_blind:.1f} bb)"
                )
            if hero_stack > 0 and amount >= hero_stack - 1e-9:
                notes.append(
                    f"raise sized to all-in shove ({hero_stack:.1f} chips, "
                    f"{hero_stack / big_blind:.1f} bb)"
                )

    fingerprint = st["fingerprint"] or (
        f"{','.join(hero)}|{','.join(board)}|{pot:.2f}|{to_call:.2f}"
    )
    return {
        "action": chosen,
        "amount": amount,
        "amount_bb": r2(amount / big_blind) if amount is not None else None,
        "intent": intent,
        "exploit_intent": exploit_intent,
        "equity_pct": equity,
        "win_pct": r2(sim["win_pct"]),
        "tie_pct": r2(sim["tie_pct"]),
        "required_equity_pct": required,
        "base_required_equity_pct": r2(required_raw),
        "required_equity_penalty_pct": r2(required_penalty),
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
        "to_call_bb": r2(to_call_bb),
        "hero_stack": hero_stack,
        "big_blind": big_blind,
        "stack_bb": r2(stack_bb),
        "spr": r2(spr),
        "available_buttons": offered_buttons,
        "sizing_fraction": fraction,
        "exploit": exploit,
        "reasoning": exploit["reasoning"],
        "notes": notes,
        "fingerprint": fingerprint,
    }
