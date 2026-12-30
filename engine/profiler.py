"""Persistent opponent profiling and learned-archetype classification.

The auto-player observes each non-hero seat on every poll and feeds the
observations into a :class:`BotProfiler`.  Profiles are keyed by the normalised
seat name (trimmed, whitespace-collapsed, case-folded) and persisted atomically
to ``storage/bot_profiles.json`` so learned reads survive across sessions.

Tracked counters (per bot)
--------------------------
``hands_seen``            hands in which the seat was observed
``vpip_hands``            hands where the bot voluntarily entered the pot preflop
``pfr_hands``             hands where the bot raised preflop
``bets_raises``           aggressive actions observed (bet / raise / all-in)
``calls``                 call actions observed
``folds_to_bet``          folds while facing a bet (or after betting)
``revealed_bluffs``       weak revealed hands shown after aggression
``revealed_traps``        strong revealed hands shown after passive play
``revealed_values``       strong revealed hands shown after aggression
``revealed_hands_count``  hands where cards were actually shown face-up

``classify_bot(profile, default_bot_type, min_hands=10)`` returns the learned
archetype once ``hands_seen >= min_hands``; otherwise it falls back to
``default_bot_type`` (normally the CLI ``--bot-type``).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from engine.exploits import BOT_TYPES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILES_PATH = PROJECT_ROOT / "storage" / "bot_profiles.json"

DEFAULT_MIN_HANDS = 10
DEFAULT_FALLBACK_BOT_TYPE = "calling_station"

PROFILE_FIELDS: tuple[str, ...] = (
    "hands_seen",
    "vpip_hands",
    "pfr_hands",
    "bets_raises",
    "calls",
    "folds_to_bet",
    "revealed_bluffs",
    "revealed_traps",
    "revealed_values",
    "revealed_hands_count",
)

# Classification thresholds (documented so tests and the README can point at
# one source of truth).
TRAP_RATE_HIGH = 0.30     # >= 30% of revealed hands are slow-played monsters
BLUFF_RATE_HIGH = 0.30    # >= 30% of revealed hands are bluffs
BLUFF_RATE_LOW = 0.20     # < 20% -> "low bluff rate"
VPIP_CALLING_STATION = 45.0
VPIP_LAG = 40.0
VPIP_NIT = 22.0
AF_CALLING_STATION_LOW = 1.2
AF_LAG_HIGH = 2.0
AF_NIT_LOW = 1.5

_RANKS = "23456789TJQKA"
_SUITS = "shdc"
_STATUS_ALIASES = {
    "FOLD": "FOLD",
    "FOLDS": "FOLD",
    "FOLDED": "FOLD",
    "CHECK": "CHECK",
    "CHECKS": "CHECK",
    "CHECKED": "CHECK",
    "CALL": "CALL",
    "CALLS": "CALL",
    "CALLED": "CALL",
    "BET": "BET",
    "BETS": "BET",
    "RAISE": "RAISE",
    "RAISES": "RAISE",
    "ALL-IN": "ALL-IN",
    "ALL IN": "ALL-IN",
    "ALLIN": "ALL-IN",
    "ALL_IN": "ALL-IN",
    "WINNER": "WINNER",
    "WINNERS": "WINNER",
    "WON": "WINNER",
    "SPLIT": "SPLIT",
    "SPLITS": "SPLIT",
    "SPLIT POT": "SPLIT",
    "SPLIT-POT": "SPLIT",
}
# Seat statuses/badges that can leak from the DOM as pseudo seat names.  They
# must never become persistent bot profiles (notably chopped-pot "SPLIT").
_IGNORED_PROFILE_NAMES = frozenset({"split", "split pot", "split-pot"})
AGGRESSIVE_STATUSES = frozenset({"BET", "RAISE", "ALL-IN"})
VOLUNTARY_PREFLOP_STATUSES = frozenset({"CALL", "BET", "RAISE", "ALL-IN"})


# ---------------------------------------------------------------------------
# Small coercion helpers
# ---------------------------------------------------------------------------

def normalize_seat_name(name: Any) -> str:
    """Normalise a seat name into the profile key (empty string if invalid)."""
    if not isinstance(name, str):
        return ""
    collapsed = " ".join(name.strip().split())
    return collapsed.casefold()


def _profile_key(name: Any) -> str:
    """Profile key for a real bot name; empty for status badges like SPLIT."""
    key = normalize_seat_name(name)
    return "" if key in _IGNORED_PROFILE_NAMES else key


def empty_profile() -> dict[str, int]:
    """Return a fresh profile dict with every tracked counter at zero."""
    return {field: 0 for field in PROFILE_FIELDS}


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _coerce_profile(raw: Mapping[str, Any] | None) -> dict[str, int]:
    profile = empty_profile()
    if not isinstance(raw, Mapping):
        return profile
    for field in PROFILE_FIELDS:
        profile[field] = _safe_int(raw.get(field, 0))
    return profile


def normalize_status(raw: Any) -> str:
    """Normalise a seat action label to FOLD/CHECK/CALL/BET/RAISE/ALL-IN."""
    if not isinstance(raw, str):
        return ""
    text = " ".join(raw.strip().upper().split())
    if not text:
        return ""
    if text in _STATUS_ALIASES:
        return _STATUS_ALIASES[text]
    # Labels such as "FOLD 200", "CALL 50", "ALL-IN 1000" are common.
    for needle in ("ALL-IN", "ALL IN", "ALLIN", "SPLIT POT", "SPLIT", "RAISE", "CALL", "CHECK", "BET", "FOLD"):
        start = 0
        while True:
            idx = text.find(needle, start)
            if idx < 0:
                break
            before_ok = idx == 0 or not text[idx - 1].isalpha()
            end = idx + len(needle)
            after_ok = end == len(text) or not text[end].isalpha()
            if before_ok and after_ok:
                return _STATUS_ALIASES.get(needle, needle)
            start = idx + 1
    return ""


# ---------------------------------------------------------------------------
# Revealed-card evaluation (used for bluff / trap detection)
# ---------------------------------------------------------------------------

def _normalize_card_code(raw: Any) -> str | None:
    """Return canonical card code ('Ah', 'Td') or None."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if len(s) >= 3 and s[:2] == "10":
        s = "T" + s[2:]
    if len(s) != 2:
        return None
    rank = s[0].upper()
    suit = s[1].lower()
    if rank not in _RANKS or suit not in _SUITS:
        return None
    return rank + suit


def _rank_value(rank: str) -> int:
    return _RANKS.index(rank)


def _card_rank(card: str) -> str:
    return card[0].upper()


def evaluate_revealed_hand(
    hole_cards: Iterable[Any] | None,
    board_cards: Iterable[Any] | None,
) -> dict[str, Any]:
    """Classify a revealed holding as strong / weak for bluff/trap detection.

    * ``is_weak`` is a high-card hand (a classic showdown bluff).
    * ``is_strong`` is two pair or better, or a top pair / overpair when the
      board is at least a flop.

    Never raises; malformed/incomplete cards simply return both flags False.
    """
    result: dict[str, Any] = {
        "valid": False,
        "category": "",
        "rank_class": None,
        "is_strong": False,
        "is_weak": False,
    }
    hole: list[str] = []
    for raw in hole_cards or []:
        card = _normalize_card_code(raw)
        if card:
            hole.append(card)
    board: list[str] = []
    for raw in board_cards or []:
        card = _normalize_card_code(raw)
        if card:
            board.append(card)
    if not hole:
        return result

    all_cards = hole + board
    if len(set(all_cards)) != len(all_cards) or len(all_cards) < 5:
        return result

    try:
        from treys import Card as TreysCard, Evaluator

        rank = Evaluator().evaluate(
            [TreysCard.new(card) for card in board],
            [TreysCard.new(card) for card in hole],
        )
        rank_class = Evaluator().get_rank_class(rank)
        category = Evaluator().class_to_string(rank_class)
    except Exception:  # noqa: BLE001 - malformed/unsupported cards never crash
        return result

    # treys rank classes: 1 straight flush, 2 quads, 3 full house, 4 flush,
    # 5 straight, 6 trips, 7 two pair, 8 one pair, 9 high card.
    is_strong = rank_class <= 7
    is_weak = rank_class == 9
    if rank_class == 8 and len(board) >= 3:
        hole_ranks = [_card_rank(c) for c in hole]
        board_ranks = [_card_rank(c) for c in board]
        top_board = max(board_ranks, key=_rank_value)
        if len(hole_ranks) == 2 and hole_ranks[0] == hole_ranks[1]:
            # Pocket pair that is an overpair to the board.
            if _rank_value(hole_ranks[0]) >= _rank_value(top_board):
                is_strong = True
        elif any(r == top_board for r in hole_ranks):
            # Top pair (or better kicker pairing the top board rank).
            is_strong = True

    result.update(
        valid=True,
        category=str(category),
        rank_class=int(rank_class),
        is_strong=bool(is_strong),
        is_weak=bool(is_weak),
    )
    return result


# ---------------------------------------------------------------------------
# Classification + summaries
# ---------------------------------------------------------------------------

def profile_summary(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return derived rates used by classification and the HUD."""
    p = _coerce_profile(profile)
    hands = p["hands_seen"]
    revealed = p["revealed_hands_count"]
    vpip_pct = (100.0 * p["vpip_hands"] / hands) if hands else 0.0
    if p["calls"] > 0:
        af = p["bets_raises"] / p["calls"]
    else:
        af = float(p["bets_raises"])
    bluff_pct = (100.0 * p["revealed_bluffs"] / revealed) if revealed else 0.0
    trap_pct = (100.0 * p["revealed_traps"] / revealed) if revealed else 0.0
    value_pct = (100.0 * p["revealed_values"] / revealed) if revealed else 0.0
    return {
        "hands_seen": hands,
        "vpip_hands": p["vpip_hands"],
        "pfr_hands": p["pfr_hands"],
        "bets_raises": p["bets_raises"],
        "calls": p["calls"],
        "folds_to_bet": p["folds_to_bet"],
        "revealed_hands_count": revealed,
        "revealed_bluffs": p["revealed_bluffs"],
        "revealed_traps": p["revealed_traps"],
        "revealed_values": p["revealed_values"],
        "vpip_pct": vpip_pct,
        "af": af,
        "bluff_pct": bluff_pct,
        "trap_pct": trap_pct,
        "value_pct": value_pct,
        "bluff_rate": bluff_pct / 100.0,
        "trap_rate": trap_pct / 100.0,
        "value_rate": value_pct / 100.0,
    }


def classify_bot(
    profile: Mapping[str, Any] | None,
    default_bot_type: str = DEFAULT_FALLBACK_BOT_TYPE,
    min_hands: int = DEFAULT_MIN_HANDS,
) -> str:
    """Return the learned archetype once enough hands were observed.

    Decision order (explicit, deterministic):

    1. High revealed-trap rate (>= 30%) -> ``trapper``
    2. VPIP >= 45% + AF < 1.2 + low bluff rate (< 20%) -> ``calling_station``
    3. (VPIP >= 40% + AF >= 2.0) or high bluff rate (>= 30%) -> ``lag``
    4. VPIP < 22% + AF < 1.5 -> ``nit``
    5. Otherwise -> ``tag``

    Returns ``default_bot_type`` while ``hands_seen < min_hands`` (or when the
    profile is missing/malformed).
    """
    fallback = default_bot_type if default_bot_type in BOT_TYPES else DEFAULT_FALLBACK_BOT_TYPE
    if not isinstance(profile, Mapping):
        return fallback
    try:
        threshold = max(0, int(min_hands))
    except (TypeError, ValueError):
        threshold = DEFAULT_MIN_HANDS
    p = _coerce_profile(profile)
    if p["hands_seen"] < threshold:
        return fallback

    summary = profile_summary(p)
    vpip = summary["vpip_pct"]
    af = summary["af"]
    bluff_rate = summary["bluff_rate"]
    trap_rate = summary["trap_rate"]
    revealed = summary["revealed_hands_count"]

    if revealed > 0 and trap_rate >= TRAP_RATE_HIGH:
        return "trapper"
    if (
        vpip >= VPIP_CALLING_STATION
        and af < AF_CALLING_STATION_LOW
        and bluff_rate < BLUFF_RATE_LOW
    ):
        return "calling_station"
    if (vpip >= VPIP_LAG and af >= AF_LAG_HIGH) or (
        revealed > 0 and bluff_rate >= BLUFF_RATE_HIGH
    ):
        return "lag"
    if vpip < VPIP_NIT and af < AF_NIT_LOW:
        return "nit"
    return "tag"


def format_learned_stats(profile: Mapping[str, Any] | None) -> str:
    """Render ``24h | VPIP 54% AF 2.8 Bluff 38%`` for the terminal HUD."""
    s = profile_summary(profile)
    return (
        f"{s['hands_seen']}h | VPIP {s['vpip_pct']:.0f}% "
        f"AF {s['af']:.1f} Bluff {s['bluff_pct']:.0f}%"
    )


def learning_metrics(
    profile: Mapping[str, Any] | None,
    min_hands: int = DEFAULT_MIN_HANDS,
) -> dict[str, Any]:
    """Return the live opponent-learning confidence meter metrics.

    Confidence blends hands observed (up to 70%, saturating at 50 hands) with
    showdown reveals (up to 30%, saturating at 15 reveals).  Tiers are:
    ``Cold`` (below ``min_hands`` or <20%), ``Warming`` (20-49%), ``Solid``
    (50-79%) and ``Locked`` (>=80%).  ``bar`` is a 10-slot Unicode meter.
    """
    p = _coerce_profile(profile)
    hands = p["hands_seen"]
    reveals = p["revealed_hands_count"]
    hands_component = 70.0 * min(hands, 50) / 50.0
    reveal_component = 30.0 * min(reveals, 15) / 15.0
    confidence = int(round(hands_component + reveal_component))
    confidence = max(0, min(100, confidence))
    try:
        threshold = max(0, int(min_hands))
    except (TypeError, ValueError):
        threshold = DEFAULT_MIN_HANDS
    if hands < threshold or confidence < 20:
        tier = "Cold"
    elif confidence < 50:
        tier = "Warming"
    elif confidence < 80:
        tier = "Solid"
    else:
        tier = "Locked"
    filled = max(0, min(10, (confidence + 5) // 10))
    bar = "\u2588" * filled + "\u2591" * (10 - filled)
    return {"confidence_pct": confidence, "tier": tier, "bar": bar}


def format_learning_meter(
    profile: Mapping[str, Any] | None,
    min_hands: int = DEFAULT_MIN_HANDS,
) -> str:
    """Render ``████████░░ 82% Locked`` for the HUD / session table."""
    m = learning_metrics(profile, min_hands=min_hands)
    return f"{m['bar']} {m['confidence_pct']}% {m['tier']}"


def format_learning_stats(profile: Mapping[str, Any] | None) -> str:
    """Render ``102h, 18 rev | VPIP 17% AF 2.6 Bluff 0%`` for the HUD."""
    s = profile_summary(profile)
    return (
        f"{s['hands_seen']}h, {s['revealed_hands_count']} rev | "
        f"VPIP {s['vpip_pct']:.0f}% AF {s['af']:.1f} Bluff {s['bluff_pct']:.0f}%"
    )


def format_session_learning_table(
    profiles: Mapping[str, Mapping[str, Any]],
    min_hands: int = DEFAULT_MIN_HANDS,
) -> str:
    """Render the compact Session Learning Table for observed bots."""
    from engine.exploits import ARCHETYPES

    header = (
        f"{'Name':<14} {'Meter':<20} {'Tier':<8} {'Archetype':<16} "
        f"{'Hands':>5} {'Rev':>4} {'VPIP/AF/Bluff':>14}"
    )
    rows = [header, "-" * len(header)]
    for name in sorted(
        profiles,
        key=lambda n: (-int(profiles[n].get("hands_seen", 0)), normalize_seat_name(n)),
    ):
        profile = profiles[name]
        s = profile_summary(profile)
        m = learning_metrics(profile, min_hands=min_hands)
        archetype = classify_bot(profile, DEFAULT_FALLBACK_BOT_TYPE, min_hands=min_hands)
        label = ARCHETYPES.get(archetype, {}).get("label", archetype)
        meter = f"{m['bar']} {m['confidence_pct']}%"
        stats = f"{s['vpip_pct']:.0f}%/{s['af']:.1f}/{s['bluff_pct']:.0f}%"
        rows.append(
            f"{name[:14]:<14} {meter:<20} {m['tier']:<8} {label[:16]:<16} "
            f"{s['hands_seen']:>5} {s['revealed_hands_count']:>4} {stats:>14}"
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Persistent profiler
# ---------------------------------------------------------------------------

def default_profiles_path() -> Path:
    """Profile storage path (``GAMBIT_BOT_PROFILES_PATH`` overrides default)."""
    env_path = os.environ.get("GAMBIT_BOT_PROFILES_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_PROFILES_PATH


class BotProfiler:
    """Load/update/save per-bot profiles with atomic JSON persistence."""

    def __init__(self, path: str | os.PathLike[str] | None = None, *, auto_save: bool = True) -> None:
        self.path = Path(path).expanduser() if path else default_profiles_path()
        self.auto_save = bool(auto_save)
        self._lock = threading.RLock()
        self._profiles: dict[str, dict[str, int]] = {}
        # Ephemeral per-hand dedupe state: (normalised seat, hand_id) -> flags.
        self._hand_acc: dict[tuple[str, str], dict[str, Any]] = {}
        self.load()

    # -- persistence -------------------------------------------------------
    def load(self) -> dict[str, dict[str, int]]:
        with self._lock:
            loaded: dict[str, dict[str, int]] = {}
            removed_ignored = False
            try:
                text = self.path.read_text(encoding="utf-8")
                data = json.loads(text) if text.strip() else {}
            except FileNotFoundError:
                data = {}
            except (OSError, ValueError, UnicodeDecodeError):
                data = {}
            if isinstance(data, Mapping) and isinstance(data.get("profiles"), Mapping):
                data = data["profiles"]
            if isinstance(data, Mapping):
                for raw_name, raw_profile in data.items():
                    if normalize_seat_name(raw_name) in _IGNORED_PROFILE_NAMES:
                        removed_ignored = True
                        continue
                    key = _profile_key(raw_name)
                    if not key or not isinstance(raw_profile, Mapping):
                        continue
                    stats = _coerce_profile(raw_profile)
                    if key in loaded:
                        for field in PROFILE_FIELDS:
                            loaded[key][field] += stats[field]
                    else:
                        loaded[key] = stats
            self._profiles = loaded
            # Prune stale pseudo-bot entries such as "split" from disk too.
            if removed_ignored and self.auto_save:
                self.save()
            return self.profiles

    def save(self) -> None:
        with self._lock:
            payload = {
                name: {field: int(profile.get(field, 0)) for field in PROFILE_FIELDS}
                for name, profile in sorted(self._profiles.items())
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=self.path.name + ".",
                suffix=".tmp",
                dir=str(self.path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                    fh.write("\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, self.path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    # -- access ------------------------------------------------------------
    @property
    def profiles(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {name: dict(stats) for name, stats in self._profiles.items()}

    def get(self, seat_name: str) -> dict[str, int]:
        key = _profile_key(seat_name)
        if not key:
            return empty_profile()
        with self._lock:
            return dict(self._profiles.get(key, empty_profile()))

    def _ensure(self, key: str) -> dict[str, int]:
        return self._profiles.setdefault(key, empty_profile())

    def _maybe_save(self, save: bool) -> None:
        if save and self.auto_save:
            self.save()

    # -- updates -----------------------------------------------------------
    def record_hand(
        self,
        seat_name: str,
        *,
        vpip: bool = False,
        pfr: bool = False,
        aggressive: bool = False,
        bets_raises: int = 0,
        calls: int = 0,
        folds_to_bet: int = 0,
        revealed_cards: Iterable[Any] | None = None,
        board_cards: Iterable[Any] | None = None,
        revealed_bluff: bool | None = None,
        revealed_trap: bool | None = None,
        save: bool = True,
    ) -> dict[str, int]:
        """Record one completed hand summary for ``seat_name``.

        When ``revealed_cards`` are supplied, the hand is evaluated against
        ``board_cards``: an aggressive player showing a high-card hand counts
        as a revealed bluff, and a passive player showing a strong hand counts
        as a revealed trap.  ``revealed_bluff`` / ``revealed_trap`` can force
        the verdict explicitly for callers that already know it.
        """
        key = _profile_key(seat_name)
        if not key:
            return empty_profile()
        with self._lock:
            profile = self._ensure(key)
            profile["hands_seen"] += 1
            if vpip:
                profile["vpip_hands"] += 1
            if pfr:
                profile["pfr_hands"] += 1
            profile["bets_raises"] += _safe_int(bets_raises)
            profile["calls"] += _safe_int(calls)
            profile["folds_to_bet"] += _safe_int(folds_to_bet)

            revealed = [str(c) for c in (revealed_cards or []) if c]
            has_explicit_verdict = revealed_bluff is not None or revealed_trap is not None
            if revealed or has_explicit_verdict:
                profile["revealed_hands_count"] += 1
                if has_explicit_verdict:
                    if revealed_bluff:
                        profile["revealed_bluffs"] += 1
                    if revealed_trap:
                        profile["revealed_traps"] += 1
                else:
                    was_aggressive = bool(aggressive or _safe_int(bets_raises) > 0)
                    verdict = evaluate_revealed_hand(revealed, board_cards or [])
                    if verdict["is_weak"] and was_aggressive:
                        profile["revealed_bluffs"] += 1
                    elif verdict["is_strong"] and not was_aggressive:
                        profile["revealed_traps"] += 1
                    elif verdict["is_strong"] and was_aggressive:
                        profile["revealed_values"] += 1
            self._maybe_save(save)
            return dict(profile)

    def observe(
        self,
        seat_name: str,
        status: Any = None,
        *,
        hand_id: Any = None,
        street: str = "Preflop",
        facing_bet: bool = False,
        revealed_cards: Iterable[Any] | None = None,
        board_cards: Iterable[Any] | None = None,
        save: bool = True,
    ) -> dict[str, int]:
        """Incrementally record a seat observation within a hand.

        Repeated polls with the same status are deduplicated, so the bot can
        call this on every cycle without inflating stats.  ``hands_seen`` is
        counted once per ``(seat_name, hand_id)``.
        """
        key = _profile_key(seat_name)
        if not key:
            return empty_profile()
        norm_status = normalize_status(status)
        hid = str(hand_id) if hand_id is not None else "default"
        street_upper = str(street or "Preflop").strip().title()
        if street_upper not in ("Preflop", "Flop", "Turn", "River"):
            street_upper = "Preflop"

        with self._lock:
            profile = self._ensure(key)
            acc = self._hand_acc.get((key, hid))
            if acc is None:
                acc = {
                    "counted": False,
                    "last_status": None,
                    "aggressive": False,
                    "fold_counted": False,
                    "revealed_done": False,
                    "vpip_counted": False,
                    "pfr_counted": False,
                }
                self._hand_acc[(key, hid)] = acc
                if len(self._hand_acc) > 4000:
                    self._hand_acc.pop(next(iter(self._hand_acc)))

            changed = False
            if not acc["counted"]:
                profile["hands_seen"] += 1
                acc["counted"] = True
                changed = True

            status_key = (street_upper, norm_status)
            if norm_status and status_key != acc["last_status"]:
                acc["last_status"] = status_key
                changed = True
                if street_upper == "Preflop":
                    if norm_status in VOLUNTARY_PREFLOP_STATUSES and not acc["vpip_counted"]:
                        profile["vpip_hands"] += 1
                        acc["vpip_counted"] = True
                    if norm_status in AGGRESSIVE_STATUSES and not acc["pfr_counted"]:
                        profile["pfr_hands"] += 1
                        acc["pfr_counted"] = True
                if norm_status in AGGRESSIVE_STATUSES:
                    profile["bets_raises"] += 1
                    acc["aggressive"] = True
                elif norm_status == "CALL":
                    profile["calls"] += 1
                elif norm_status == "FOLD":
                    if not acc["fold_counted"] and (facing_bet or acc["aggressive"]):
                        profile["folds_to_bet"] += 1
                        acc["fold_counted"] = True

            revealed = [str(c) for c in (revealed_cards or []) if c]
            if revealed and not acc["revealed_done"]:
                profile["revealed_hands_count"] += 1
                acc["revealed_done"] = True
                changed = True
                verdict = evaluate_revealed_hand(revealed, board_cards or [])
                if verdict["is_weak"] and acc["aggressive"]:
                    profile["revealed_bluffs"] += 1
                elif verdict["is_strong"] and not acc["aggressive"]:
                    profile["revealed_traps"] += 1
                elif verdict["is_strong"] and acc["aggressive"]:
                    profile["revealed_values"] += 1

            self._maybe_save(save)
            return dict(profile)

    def observe_showdown(
        self,
        seat_name: str,
        revealed_cards: Iterable[Any] | None,
        board_cards: Iterable[Any] | None,
        seat_action: Any = None,
        *,
        hand_id: Any = None,
        street: str = "River",
        facing_bet: bool = False,
        save: bool = True,
    ) -> dict[str, int]:
        """Record a showdown reveal using ``(seat, cards, board, action)``.

        Even when Hero is not acting (or already folded) the auto-player keeps
        polling the table and feeds any face-up opponent SVG cards through this
        helper so the persistent bluff / trap / value profile keeps learning.
        """
        return self.observe(
            seat_name,
            seat_action,
            hand_id=hand_id,
            street=street,
            facing_bet=facing_bet,
            revealed_cards=revealed_cards,
            board_cards=board_cards,
            save=save,
        )

    # Friendly alias used by callers/tests that think in terms of actions.
    def record_action(self, seat_name: str, status: Any = None, **kwargs: Any) -> dict[str, int]:
        return self.observe(seat_name, status, **kwargs)

    # -- classification ----------------------------------------------------
    def classify(
        self,
        seat_name: str,
        default_bot_type: str = DEFAULT_FALLBACK_BOT_TYPE,
        min_hands: int = DEFAULT_MIN_HANDS,
    ) -> str:
        return classify_bot(self.get(seat_name), default_bot_type, min_hands=min_hands)

    def summary(self, seat_name: str) -> dict[str, Any]:
        return profile_summary(self.get(seat_name))

    def is_learned(self, seat_name: str, min_hands: int = DEFAULT_MIN_HANDS) -> bool:
        profile = self.get(seat_name)
        return profile["hands_seen"] >= max(0, int(min_hands))


# ---------------------------------------------------------------------------
# PokerStars / Gambit hand-history import
# ---------------------------------------------------------------------------

_SEAT_RE = re.compile(r"^Seat\s+\d+:\s+(.*?)\s+\([^)]*\bin chips\)\s*$", re.I)
_DEALT_RE = re.compile(r"^Dealt to\s+(.*?)\s+\[([^\]]+)\]\s*$")
_POST_RE = re.compile(r"^(.+?):\s+posts\s+(small blind|big blind|dead blind|ante)\s+([\d.]+)", re.I)
_ACTION_LINE_RE = re.compile(r"^([^:]+):\s+(.+)$")
_SHOW_RE = re.compile(r"\bshows\s+\[([^\]]+)\]", re.I)
_SUMMARY_SHOW_RE = re.compile(r"^Seat\s+\d+:\s+(.+?)\s+(?:\([^)]*\)\s+)?showed\s+\[([^\]]+)\]", re.I)
_BOARD_RE = re.compile(r"^Board\s+\[([^\]]+)\]", re.I)
_CARD_TOKEN_RE = re.compile(r"(?:10|[2-9tjqka])[shdc]", re.I)


def _cards_from_bracket(text: str) -> list[str]:
    cards: list[str] = []
    for token in _CARD_TOKEN_RE.findall(text or ""):
        card = _normalize_card_code(token)
        if card and card not in cards:
            cards.append(card)
    return cards


def _street_from_header(line: str) -> str | None:
    upper = line.upper()
    if upper.startswith("*** HOLE CARDS ***"):
        return "Preflop"
    if upper.startswith("*** FLOP ***"):
        return "Flop"
    if upper.startswith("*** TURN ***"):
        return "Turn"
    if upper.startswith("*** RIVER ***"):
        return "River"
    return None


def parse_hand_history(text: str) -> list[dict[str, Any]]:
    """Parse PokerStars-format Gambit hand histories into per-hand records.

    Each returned record has ``hero``, ``seats`` (display names), ``board``,
    ``revealed`` (name -> cards) and ``stats`` (per-seat counter dict with
    ``vpip``, ``pfr``, ``aggressive``, ``bets_raises``, ``calls`` and
    ``folds_to_bet``).  Malformed lines are ignored; never raises on text.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    chunks = re.split(r"(?=^PokerStars Hand #)", text, flags=re.M)
    hands: list[dict[str, Any]] = []
    for chunk in chunks:
        if "PokerStars Hand #" not in chunk:
            continue
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            continue
        seats: list[str] = []
        hero = ""
        revealed: dict[str, list[str]] = {}
        stats: dict[str, dict[str, Any]] = {}
        board: list[str] = []
        street = "Preflop"
        current_bet = 0.0
        in_summary = False

        def ensure(name: str) -> dict[str, Any]:
            if name not in stats:
                stats[name] = {
                    "vpip": False,
                    "pfr": False,
                    "aggressive": False,
                    "bets_raises": 0,
                    "calls": 0,
                    "folds_to_bet": 0,
                }
            return stats[name]

        for line in lines:
            if line.startswith("PokerStars Hand #") or line.startswith("Table "):
                continue
            if line.upper().startswith("*** SUMMARY ***"):
                in_summary = True
                continue
            if line.startswith("***"):
                header_street = _street_from_header(line)
                if header_street:
                    street = header_street
                    if street != "Preflop":
                        current_bet = 0.0
                    brackets = re.findall(r"\[([^\]]+)\]", line)
                    if header_street == "Flop" and brackets:
                        board = _cards_from_bracket(brackets[0])
                    elif header_street in ("Turn", "River") and brackets:
                        if len(brackets) >= 2:
                            board = board + _cards_from_bracket(brackets[-1])
                        elif brackets:
                            board = _cards_from_bracket(brackets[0])
                continue

            m = _SEAT_RE.match(line)
            if m:
                name = m.group(1).strip()
                if name and name not in seats:
                    seats.append(name)
                    ensure(name)
                continue
            m = _DEALT_RE.match(line)
            if m:
                hero = m.group(1).strip()
                continue
            m = _BOARD_RE.match(line)
            if m:
                parsed_board = _cards_from_bracket(m.group(1))
                if parsed_board:
                    board = parsed_board
                continue
            m = _SUMMARY_SHOW_RE.match(line)
            if m:
                name = m.group(1).strip()
                cards = _cards_from_bracket(m.group(2))
                if name and cards:
                    revealed.setdefault(name, cards)
                continue
            if in_summary:
                # Summary lines only contribute revealed cards (handled above).
                continue
            m = _POST_RE.match(line)
            if m:
                name = m.group(1).strip()
                amount = _safe_float(m.group(3))
                if m.group(2).lower() != "ante" or current_bet == 0:
                    current_bet = max(current_bet, amount)
                ensure(name)
                continue
            m = _ACTION_LINE_RE.match(line)
            if not m:
                continue
            name = m.group(1).strip()
            action = m.group(2).strip()
            if not name or name in ("Uncalled bet", "Board", "Total pot"):
                continue
            low = action.lower()
            if low.startswith("shows"):
                cards_match = _SHOW_RE.search(action)
                if cards_match:
                    cards = _cards_from_bracket(cards_match.group(1))
                    if cards:
                        revealed.setdefault(name, cards)
                continue
            if low.startswith("posts "):
                # Defensive fallback for post lines without the captured group.
                if "small blind" in low or "big blind" in low or "dead blind" in low:
                    nums = re.findall(r"\d+(?:\.\d+)?", action)
                    if nums:
                        current_bet = max(current_bet, _safe_float(nums[0]))
                continue
            if low.startswith("shows") or low.startswith("mucks"):
                continue
            rec = ensure(name)
            if low.startswith("folds"):
                if current_bet > 0:
                    rec["folds_to_bet"] += 1
                continue
            if low.startswith("checks"):
                continue
            if low.startswith("calls"):
                rec["calls"] += 1
                if street == "Preflop":
                    rec["vpip"] = True
                continue
            if low.startswith("bets"):
                rec["bets_raises"] += 1
                rec["aggressive"] = True
                if street == "Preflop":
                    rec["vpip"] = True
                    rec["pfr"] = True
                nums = re.findall(r"\d+(?:\.\d+)?", action)
                if nums:
                    current_bet = max(current_bet, _safe_float(nums[0]))
                continue
            if low.startswith("raises"):
                rec["bets_raises"] += 1
                rec["aggressive"] = True
                if street == "Preflop":
                    rec["vpip"] = True
                    rec["pfr"] = True
                to_match = re.search(r"\bto\s+(\d+(?:\.\d+)?)", action)
                nums = re.findall(r"\d+(?:\.\d+)?", action)
                if to_match:
                    current_bet = max(current_bet, _safe_float(to_match.group(1)))
                elif nums:
                    current_bet = max(current_bet, _safe_float(nums[-1]))
                continue
            if low.startswith("collected"):
                continue

        bots = [name for name in seats if name != hero]
        if not bots and seats:
            # Missing Dealt line: keep any non-empty seat rather than dropping hands.
            bots = list(seats)
        if not bots:
            continue
        for name in bots:
            ensure(name)
        hands.append({
            "hero": hero,
            "bots": bots,
            "seats": seats,
            "board": board,
            "revealed": revealed,
            "stats": stats,
            "in_summary": in_summary,
        })
    return hands


def _safe_float(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if value >= 0 else 0.0


def import_hand_history(
    path_or_text: str | os.PathLike[str],
    profiler: BotProfiler | None = None,
    *,
    profiles_path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Import a PokerStars-format Gambit history and update profiles.

    ``path_or_text`` may be a filesystem path or the raw history text.  Every
    non-hero bot seen is updated in the persistent :class:`BotProfiler`
    (``storage/bot_profiles.json`` by default).  Returns ``{display_name:
    updated_profile}`` for all bots seen.
    """
    if hasattr(path_or_text, "read_text"):
        text = Path(path_or_text).read_text(encoding="utf-8", errors="replace")
    elif isinstance(path_or_text, str) and "PokerStars Hand #" in path_or_text:
        text = path_or_text
    else:
        text = Path(path_or_text).expanduser().read_text(encoding="utf-8", errors="replace")

    prof = profiler if profiler is not None else BotProfiler(profiles_path)
    hands = parse_hand_history(text)
    display_names: dict[str, str] = {}
    for hand in hands:
        board = hand["board"]
        revealed = hand["revealed"]
        for name in hand["bots"]:
            key = _profile_key(name)
            if not key:
                continue
            if key not in display_names:
                display_names[key] = name
            rec = hand["stats"].get(name) or {}
            prof.record_hand(
                name,
                vpip=bool(rec.get("vpip")),
                pfr=bool(rec.get("pfr")),
                aggressive=bool(rec.get("aggressive")),
                bets_raises=int(rec.get("bets_raises", 0)),
                calls=int(rec.get("calls", 0)),
                folds_to_bet=int(rec.get("folds_to_bet", 0)),
                revealed_cards=revealed.get(name),
                board_cards=board,
                save=False,
            )
    if hands:
        prof.save()

    result: dict[str, dict[str, int]] = {}
    for key, display in sorted(display_names.items(), key=lambda kv: normalize_seat_name(kv[1])):
        result[display] = prof.get(key)
    return result


# Backwards/forwards friendly aliases for callers/tests.
parse_pokerstars_hand_history = parse_hand_history
import_pokerstars_history = import_hand_history


def format_profile_table(profiles: Mapping[str, Mapping[str, Any]]) -> str:
    """Render a fixed-width summary table of learned archetypes and stats."""
    from engine.exploits import ARCHETYPES

    header = (
        f"{'Bot':<14} {'Hands':>5} {'VPIP':>6} {'PFR':>6} {'AF':>5} "
        f"{'Bluff':>6} {'Trap':>6} {'Value':>6}  Archetype"
    )
    rows = [header, "-" * len(header)]
    for name in sorted(profiles, key=lambda n: (-int(profiles[n].get("hands_seen", 0)), normalize_seat_name(n))):
        profile = profiles[name]
        s = profile_summary(profile)
        archetype = classify_bot(profile, DEFAULT_FALLBACK_BOT_TYPE, min_hands=DEFAULT_MIN_HANDS)
        label = ARCHETYPES.get(archetype, {}).get("label", archetype)
        rows.append(
            f"{name[:14]:<14} {s['hands_seen']:>5} {s['vpip_pct']:>5.0f}% "
            f"{100.0 * s['pfr_hands'] / s['hands_seen'] if s['hands_seen'] else 0.0:>5.0f}% "
            f"{s['af']:>5.1f} {s['bluff_pct']:>5.0f}% {s['trap_pct']:>5.0f}% "
            f"{s['value_pct']:>5.0f}%  {archetype} ({label})"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m engine.profiler",
        description="Gambit opponent profiler utilities (PokerStars hand-history import).",
    )
    ap.add_argument(
        "--import-hh", dest="import_hh", metavar="PATH", default=None,
        help="import a PokerStars-format Gambit hand history file into the profile store",
    )
    ap.add_argument(
        "--profiles-path", default=None,
        help="bot profile JSON path (default: storage/bot_profiles.json or GAMBIT_BOT_PROFILES_PATH)",
    )
    args = ap.parse_args(argv)
    if not args.import_hh:
        ap.print_help()
        return 2
    profiler = BotProfiler(args.profiles_path)
    profiles = import_hand_history(args.import_hh, profiler=profiler)
    print(f"Imported hand history: {args.import_hh}")
    print(f"Updated profiles: {profiler.path} ({len(profiles)} bots seen)")
    print(format_profile_table(profiles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
