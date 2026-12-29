"""Thread-safe Monte Carlo equity and pot-odds engine built on ``treys``.

Design notes
------------
* ``treys``' ``Evaluator`` is read-only once constructed, so a single
  module-level instance is shared safely across request threads.  The
  lazy ``Deck.GetFullDeck`` class cache is pre-warmed at import time so
  concurrent requests never race on its first initialisation.
* Every simulation call owns its own ``random.Random`` instance (no
  shared global RNG state) and dequeues from a private copy of the
  remaining deck via a partial Fisher-Yates shuffle.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Iterable

from treys import Card, Deck, Evaluator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CARD_RE = re.compile(r"^[2-9TJQKA][shdc]$", re.IGNORECASE)

RANK_CHARS = frozenset("23456789TJQKA")
SUIT_CHARS = frozenset("shdc")

DEFAULT_ITERATIONS = 4000
MIN_ITERATIONS = 200
MAX_ITERATIONS = 20000

# Edge (equity % minus required equity %) inside which a call is "marginal".
MARGINAL_EDGE = 2.0

STREET_BY_BOARD_LEN = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}
ALLOWED_BOARD_LENS = tuple(sorted(STREET_BY_BOARD_LEN))

# Pre-warm treys' lazy caches once, single-threaded, at import time.
_FULL_DECK: tuple[int, ...] = tuple(Deck.GetFullDeck())
_EVALUATOR = Evaluator()

# treys ranks hands from 1 (royal flush) to 7462 (worst high card).
_WORST_RANK_SENTINEL = 7463


class EquityValidationError(ValueError):
    """Raised when an equity request payload fails validation."""


# ---------------------------------------------------------------------------
# Card / payload validation
# ---------------------------------------------------------------------------

def normalize_card(raw: Any) -> str:
    """Validate a single card string and return it canonically (e.g. ``Ah``).

    Accepts mixed case input (``ah``, ``AH``) as required by the API spec.
    """
    if not isinstance(raw, str):
        raise EquityValidationError(
            f"Invalid card {raw!r}: each card must be a string like 'Ah'."
        )
    card = raw.strip()
    if not CARD_RE.match(card):
        raise EquityValidationError(
            f"Invalid card syntax {raw!r}: expected rank [2-9TJQKA] followed by "
            f"suit [shdc], e.g. 'Ah'."
        )
    return card[0].upper() + card[1].lower()


def _normalize_card_list(raw: Any, label: str, allowed_lengths: Iterable[int]) -> list[str]:
    if not isinstance(raw, list):
        raise EquityValidationError(f"'{label}' must be a list of card strings.")
    cards = [normalize_card(item) for item in raw]
    if len(cards) not in allowed_lengths:
        allowed = ", ".join(str(n) for n in allowed_lengths)
        raise EquityValidationError(
            f"'{label}' must contain {allowed} card(s); received {len(cards)}."
        )
    seen: set[str] = set()
    for card in cards:
        key = card.lower()
        if key in seen:
            raise EquityValidationError(f"Duplicate card detected: '{card}'.")
        seen.add(key)
    return cards


def _require_number(raw: Any, label: str, *, minimum: float = 0.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise EquityValidationError(f"'{label}' must be a number.")
    value = float(raw)
    if not math.isfinite(value):
        raise EquityValidationError(f"'{label}' must be a finite number.")
    if value < minimum:
        raise EquityValidationError(f"'{label}' must be >= {minimum:g}.")
    return value


def _require_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool):
        raise EquityValidationError(f"'{label}' must be an integer.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    raise EquityValidationError(f"'{label}' must be an integer.")


def validate_equity_request(payload: Any, valid_bot_types: Iterable[str]) -> dict[str, Any]:
    """Validate and normalize a ``POST /api/equity`` JSON body.

    Raises ``EquityValidationError`` with a human-readable message on any
    invalid input.  Returns a dict with canonical ``hero``/``board`` cards,
    ``opponents``, ``pot``, ``to_call``, ``bot_type`` and ``iterations``.
    """
    if not isinstance(payload, dict):
        raise EquityValidationError("Request body must be a JSON object.")

    if "hero" not in payload:
        raise EquityValidationError("'hero' is required: exactly 2 cards, e.g. ['Ah', 'Kd'].")
    if "board" not in payload:
        raise EquityValidationError("'board' is required: 0, 3, 4 or 5 community cards.")

    hero = _normalize_card_list(payload.get("hero"), "hero", (2,))
    board = _normalize_card_list(payload.get("board"), "board", ALLOWED_BOARD_LENS)

    # Duplicate cards across the whole known-card pool (hero + board).
    seen: dict[str, str] = {}
    for card in hero + board:
        key = card.lower()
        if key in seen:
            raise EquityValidationError(
                f"Duplicate card '{card}' found across hero and board."
            )
        seen[key] = card

    if "opponents" not in payload:
        raise EquityValidationError("'opponents' is required (integer from 1 to 8).")
    opponents = _require_int(payload.get("opponents"), "opponents")
    if opponents < 1 or opponents > 8:
        raise EquityValidationError("'opponents' must be between 1 and 8.")

    pot = _require_number(payload.get("pot", 0.0), "pot", minimum=0.0)
    to_call = _require_number(payload.get("to_call", 0.0), "to_call", minimum=0.0)

    valid_types = tuple(valid_bot_types)
    raw_bot_type = payload.get("bot_type")
    if raw_bot_type is None or raw_bot_type == "":
        bot_type = "tag"
    elif not isinstance(raw_bot_type, str) or raw_bot_type not in valid_types:
        raise EquityValidationError(
            f"Unknown bot_type {raw_bot_type!r}. Valid types: {', '.join(valid_types)}."
        )
    else:
        bot_type = raw_bot_type

    iterations = DEFAULT_ITERATIONS
    if payload.get("iterations") is not None:
        iterations = _require_int(payload.get("iterations"), "iterations")
        if iterations < 1:
            raise EquityValidationError("'iterations' must be >= 1.")
        iterations = max(MIN_ITERATIONS, min(MAX_ITERATIONS, iterations))

    return {
        "hero": hero,
        "board": board,
        "opponents": opponents,
        "pot": pot,
        "to_call": to_call,
        "bot_type": bot_type,
        "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# Equity / pot-odds math
# ---------------------------------------------------------------------------

def street_for_board(board: Iterable[str]) -> str:
    """Map a validated board to its street name."""
    return STREET_BY_BOARD_LEN[len(list(board))]


def required_equity_pct(pot: float, to_call: float) -> float:
    """Minimum equity needed for a break-even call: call / (pot + call)."""
    if to_call <= 0:
        return 0.0
    total = pot + to_call
    if total <= 0:
        return 0.0
    return (to_call / total) * 100.0


def call_ev_bb(equity_pct: float, pot: float, to_call: float) -> float:
    """Expected value of calling in big blinds.

    ``EV = equity * (pot + to_call) - to_call``.  When ``to_call`` is zero
    this reduces to ``equity * pot`` (a free check).
    """
    equity = equity_pct / 100.0
    return equity * (pot + to_call) - to_call


def classify_verdict(equity_pct: float, required_pct: float, to_call: float) -> tuple[str, str]:
    """Return ``(verdict, tone)`` where tone is one of free/plus_ev/marginal/minus_ev."""
    if to_call <= 0:
        return "Free Check / Value Bet Opportunity", "free"
    edge = equity_pct - required_pct
    if edge >= MARGINAL_EDGE:
        return "+EV Call", "plus_ev"
    if edge > -MARGINAL_EDGE:
        return "Marginal Call", "marginal"
    return "-EV Fold", "minus_ev"


def monte_carlo_equity(
    hero: list[str],
    board: list[str],
    opponents: int,
    iterations: int,
    rng: random.Random | None = None,
) -> dict[str, float | int]:
    """Run a Monte Carlo simulation and return win/tie/equity percentages.

    Thread-safe: uses a private RNG (unless supplied) and a private deck
    copy per call.  Ranks are compared using treys (lower is better).
    """
    rng = rng if rng is not None else random.Random()
    evaluator = _EVALUATOR

    hero_ints = [Card.new(c) for c in hero]
    board_ints = [Card.new(c) for c in board]
    used = set(hero_ints) | set(board_ints)
    deck = [c for c in _FULL_DECK if c not in used]
    deck_n = len(deck)

    board_missing = 5 - len(board_ints)
    draw_count = board_missing + 2 * opponents
    if draw_count > deck_n:  # pragma: no cover - validation makes this unreachable
        raise EquityValidationError("Not enough cards remain in the deck.")

    wins = 0
    ties = 0

    for _ in range(iterations):
        # Partial Fisher-Yates: only shuffle as many cards as we deal.
        d = deck.copy()
        for i in range(draw_count):
            j = rng.randrange(i, deck_n)
            d[i], d[j] = d[j], d[i]

        full_board = board_ints + d[:board_missing] if board_missing else board_ints
        hero_rank = evaluator.evaluate(hero_ints, full_board)

        best_opp = _WORST_RANK_SENTINEL
        beaten = False
        offset = board_missing
        for o in range(opponents):
            opp_hand = [d[offset + 2 * o], d[offset + 2 * o + 1]]
            opp_rank = evaluator.evaluate(opp_hand, full_board)
            if opp_rank < hero_rank:
                beaten = True
                break
            if opp_rank < best_opp:
                best_opp = opp_rank
        if beaten:
            continue
        if hero_rank < best_opp:
            wins += 1
        else:  # hero_rank == best_opp with nobody beating hero
            ties += 1

    losses = iterations - wins - ties
    win_pct = wins / iterations * 100.0
    tie_pct = ties / iterations * 100.0
    equity_pct = (wins + 0.5 * ties) / iterations * 100.0
    return {
        "iterations": iterations,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_pct": win_pct,
        "tie_pct": tie_pct,
        "equity_pct": equity_pct,
    }


def r2(value: float) -> float:
    """Round to 2 decimals (avoids -0.0 in JSON output)."""
    rounded = round(float(value), 2)
    return 0.0 if rounded == 0 else rounded


def evaluate_equity_request(params: dict[str, Any]) -> dict[str, Any]:
    """Full equity + pot-odds calculation for validated parameters."""
    sim = monte_carlo_equity(
        hero=params["hero"],
        board=params["board"],
        opponents=params["opponents"],
        iterations=params["iterations"],
    )
    pot = params["pot"]
    to_call = params["to_call"]
    equity_pct = float(sim["equity_pct"])
    required_pct = required_equity_pct(pot, to_call)
    ev = call_ev_bb(equity_pct, pot, to_call)
    verdict, tone = classify_verdict(equity_pct, required_pct, to_call)
    return {
        "street": street_for_board(params["board"]),
        "win_pct": r2(sim["win_pct"]),
        "tie_pct": r2(sim["tie_pct"]),
        "equity_pct": r2(equity_pct),
        "required_equity_pct": r2(required_pct),
        "ev_bb": r2(ev),
        "verdict": verdict,
        "verdict_tone": tone,
        "iterations": int(sim["iterations"]),
    }
