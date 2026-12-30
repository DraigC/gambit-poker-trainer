"""Pure, fault-tolerant DOM -> game-state parsing for Gambit tables.

Nothing in this module touches a browser: every function takes plain strings,
dicts or lists and returns plain Python values.  That keeps the parser fully
unit-testable and lets the Playwright layer stay a thin extraction shim.

Public API
----------
parse_card(raw)               -> "As" | None          (single card, any notation)
parse_cards(text)             -> ["As", "Kd"]         (several cards in one string)
parse_svg_card(raw)           -> "Qh" | None          (Gambit SVG data-URI face)
cards_from_element_info(info) -> ["As"]               (text/attrs/src/classes of one DOM node)
parse_number(raw)             -> float                (lenient numeric coercion)
parse_pot(text)               -> float
parse_to_call(text)           -> float
turn_fingerprint(...)         -> str                  (16-char state hash)
parse_game_state(snapshot)    -> GameState            (pure snapshot -> state)
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------------------
# Card vocabulary
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
SUITS = "shdc"
STREETS = ("Preflop", "Flop", "Turn", "River")
BOARD_LENGTH_TO_STREET = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}
VALID_BOARD_LENGTHS = (0, 3, 4, 5)

_RANK_WORDS: dict[str, str] = {
    "two": "2", "deuce": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "T",
    "jack": "J", "jockey": "J", "queen": "Q", "king": "K", "ace": "A",
}
_SUIT_WORDS: dict[str, str] = {
    "spade": "s", "spades": "s", "heart": "h", "hearts": "h",
    "diamond": "d", "diamonds": "d", "club": "c", "clubs": "c",
}
_SUIT_SYMBOLS: dict[str, str] = {
    "♠": "s", "♤": "s", "♥": "h", "♡": "h",
    "♦": "d", "♢": "d", "♣": "c", "♧": "c",
}
_SYMBOL_RE = re.compile("|".join(map(re.escape, _SUIT_SYMBOLS)))

# NOTE: lookarounds instead of \b so words separated by underscores
# ("ace_of_spades", "10_of_diamonds") are normalised too.
_RANK_WORD_RE = re.compile(r"(?<![a-z])(" + "|".join(sorted(_RANK_WORDS, key=len, reverse=True)) + r")(?![a-z])", re.I)
_SUIT_WORD_RE = re.compile(r"(?<![a-z])(" + "|".join(sorted(_SUIT_WORDS, key=len, reverse=True)) + r")(?![a-z])", re.I)
_OF_RE = re.compile(r"(?<![a-z])of(?![a-z])", re.I)
_COMPACT_CARD_RE = re.compile(r"(10|[2-9tjqka])([shdc])", re.I)
_GLUED_CARDS_RE = re.compile(r"(?:(?:10|[2-9tjqka])[shdc]){2,}", re.I)
_SINGLE_CARD_RE = re.compile(r"(10|[2-9tjqka])([shdc])", re.I)

# Gambit renders card faces as unlabelled ``data:image/svg+xml`` images.  Its
# web bundle contains a fixed 52-entry map from card code to the exact SVG data
# URI; hashing each URI (first 16 hex chars of SHA-1) gives a compact, stable
# lookup table.  Captured 2026-12 from the Gambit Play Bots bundle (module 3505).
_CARD_SVG_SHA1: dict[str, str] = {
    "84ab975ce6d3d799": "2c", "f23a40c186760a6d": "2d",
    "7ad8463070451d5a": "2h", "095a73f3163254b0": "2s",
    "15f7e437a0426bd0": "3c", "26652a32db5c8b96": "3d",
    "122178d7bee8e409": "3h", "e7dc784f58540dbe": "3s",
    "0db352bfa7d7e199": "4c", "f179163394c1d919": "4d",
    "f4ad965851a61301": "4h", "d0fb55fa08e80b6f": "4s",
    "62b5126eb56f4172": "5c", "7db1e8812e10e56e": "5d",
    "30dfef1a21686d49": "5h", "e268770d96b3a541": "5s",
    "545f59df7759c272": "6c", "91621254fa4770d3": "6d",
    "4f9b52555c6f86a0": "6h", "c639229733547707": "6s",
    "5e314b933c095d97": "7c", "0a0fd39b3b7061ae": "7d",
    "6c7a8a61c0f973ef": "7h", "41b1f81db458cf7a": "7s",
    "fc1bb8f447f0d9da": "8c", "0dff4d2e3e05aae8": "8d",
    "ac8b055304e652e7": "8h", "026f6c0da03fd26f": "8s",
    "85f189e548e13596": "9c", "1868fc34ee5efd45": "9d",
    "60229401cce99d06": "9h", "bbec4be3402b64c5": "9s",
    "e887f85d74796138": "Ac", "39908c9e1948419c": "Ad",
    "cd38a8b24f2116e4": "Ah", "6c25625906970fbf": "As",
    "7526a38b10e7a426": "Jc", "ee7942bd8c825dd9": "Jd",
    "d5a086e314c810ab": "Jh", "b894ad5d222e2e2c": "Js",
    "80f38d021ae52872": "Kc", "c5091b483b232ee2": "Kd",
    "6a6c32ed6e118c01": "Kh", "9ce4d084c9597cca": "Ks",
    "ec101765b60d5c9e": "Qc", "55c0e83c91b9381b": "Qd",
    "81889b75786fc8c9": "Qh", "db0b2dca16f58f1f": "Qs",
    "9818421aeb40e4e0": "Tc", "2064f164b949fcfb": "Td",
    "437ef221986cd968": "Th", "9d2b964c48c4185e": "Ts",
}


def parse_svg_card(raw: Any) -> str | None:
    """Decode a Gambit ``data:image/svg+xml`` face image URI into a card code.

    Non-SVG sources (for example the plain ``card-back.png`` paths Gambit also
    renders) and unknown/changed SVGs return None.  Never raises.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s.startswith("data:image/svg+xml"):
        return None
    digest = hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]
    return _CARD_SVG_SHA1.get(digest)


def _norm_rank(token: str) -> str | None:
    """Normalise a rank token ('10', 'a', 'ace', 'T') to one char, or None."""
    if not isinstance(token, str):
        return None
    t = token.strip().lower()
    if not t:
        return None
    if t == "10":
        return "T"
    if len(t) == 1 and t in "23456789tjqka":
        return t.upper()
    return _RANK_WORDS.get(t)


def _norm_suit(token: str) -> str | None:
    """Normalise a suit token ('s', '♠', 'spades') to s/h/d/c, or None."""
    if not isinstance(token, str):
        return None
    t = token.strip()
    if not t:
        return None
    if t in _SUIT_SYMBOLS:
        return _SUIT_SYMBOLS[t]
    t = t.lower()
    if t in SUITS:
        return t
    return _SUIT_WORDS.get(t)


def _attach_symbols(text: str) -> str:
    """Turn 'A♠' / '10 ♥' / 'Q♦' into 'As' / '10 h' / 'Qd' so ranks and suits pair up."""
    def repl(match: re.Match[str]) -> str:
        rank = match.group(1)
        return rank + _SUIT_SYMBOLS[match.group(2)]
    # A suit symbol binds to the rank immediately before it (allowing spaces).
    return re.sub(r"(10|[2-9tjqkaTJQKA])\s*([♠♤♥♡♦♢♣♧])", repl, text)


def _wordify(text: str) -> str:
    """Replace rank/suit words with compact letters and drop the word 'of'."""
    text = _RANK_WORD_RE.sub(lambda m: _RANK_WORDS[m.group(1).lower()], text)
    text = _SUIT_WORD_RE.sub(lambda m: _SUIT_WORDS[m.group(1).lower()], text)
    return _OF_RE.sub(" ", text)


def parse_card(raw: Any) -> str | None:
    """Parse exactly one card from any common notation.

    Accepts 'Ah', 'ah', 'A♥', 'A h', '10d', '10♦', 'Td', 'ace_of_spades',
    'ace of spades', 'card-ace-hearts', '10_of_diamonds', 'Ace♠', etc.
    Returns the canonical two-character code ('Ah', 'Td', ...) or None.
    Never raises.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    low = _attach_symbols(_wordify(_attach_symbols(s))).lower()

    # 1. Whole string is one compact card: "ah", "10h", "a h", "a_h", "t d".
    m = re.fullmatch(r"\s*(10|[2-9tjqka])[\s_-]*([shdc])\s*", low)
    if m:
        return _norm_rank(m.group(1)) + m.group(2)

    # 2. Tokenised forms: ["ace", "spades"], ["spades", "ace"], ["a", "s"], ...
    tokens = [t for t in re.split(r"[^a-z0-9]+", low) if t]
    tokens = [t for t in tokens if t not in ("card", "cards", "poker", "playing", "the", "suit")]
    if len(tokens) == 2:
        rank, suit = _norm_rank(tokens[0]), _norm_suit(tokens[1])
        if rank and suit:
            return rank + suit
        rank, suit = _norm_rank(tokens[1]), _norm_suit(tokens[0])
        if rank and suit:
            return rank + suit
        return None
    if len(tokens) == 1:
        t = tokens[0]
        # "aceofspades", "acespades", "10hearts", "cardah", "ah"
        if t.startswith("10") and len(t) > 2:
            rest = t[2:]
            suit = _norm_suit(rest[2:] if rest.startswith("of") else rest)
            if suit:
                return "T" + suit
        for word, rank in sorted(_RANK_WORDS.items(), key=lambda kv: len(kv[0]), reverse=True):
            if t.startswith(word) and len(t) > len(word):
                rest = t[len(word):]
                if rest.startswith("of"):
                    rest = rest[2:]
                suit = _norm_suit(rest)
                if suit:
                    return rank + suit
                break
        m = re.fullmatch(r"(?:card|cards|poker)?(10|[2-9tjqka])([shdc])", t)
        if m:
            return _norm_rank(m.group(1)) + m.group(2)
    return None


def parse_cards(raw: Any) -> list[str]:
    """Extract every valid card from a free-form string, preserving order.

    'Ah Kd + Qs Jh 2c' -> ['Ah', 'Kd', 'Qs', 'Jh', '2c']
    'A♠ 10♥'           -> ['As', 'Th']
    'AhKdQs'           -> ['Ah', 'Kd', 'Qs']
    Junk tokens are skipped; duplicates are preserved (use dedupe_cards).
    Never raises.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            out.extend(parse_cards(item))
        return out
    if not isinstance(raw, str):
        return []
    s = raw.strip()
    if not s:
        return []
    low = _attach_symbols(_wordify(_attach_symbols(s))).lower()

    cards: list[str] = []
    tokens = [t for t in re.split(r"[^a-z0-9]+", low) if t]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("card", "cards", "poker", "playing", "the", "suit"):
            i += 1
            continue
        if _SINGLE_CARD_RE.fullmatch(tok):
            # "ah", "10h" (or glued "ahkd" handled below)
            cards.append(_norm_rank(tok[:-1]) + tok[-1])
            i += 1
            continue
        if _GLUED_CARDS_RE.fullmatch(tok) and len(tok) > 2:
            for m in _SINGLE_CARD_RE.finditer(tok):
                cards.append(_norm_rank(m.group(1)) + m.group(2))
            i += 1
            continue
        rank = _norm_rank(tok)
        if rank:
            if i + 1 < len(tokens):
                suit = _norm_suit(tokens[i + 1])
                if suit:
                    cards.append(rank + suit)
                    i += 2
                    continue
            # "10" followed by nothing valid, or a stray rank word: skip
            i += 1
            continue
        suit = _norm_suit(tok)
        if suit and i + 1 < len(tokens):
            # suit-first order: "spades ace"
            rank = _norm_rank(tokens[i + 1])
            if rank:
                cards.append(rank + suit)
                i += 2
                continue
        i += 1
    return cards


def dedupe_cards(cards: Iterable[str]) -> list[str]:
    """Drop duplicate cards, preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for c in cards:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def cards_from_element_info(info: Any) -> list[str]:
    """Extract cards from one DOM element descriptor.

    ``info`` is either a string or a mapping like::

        {"text": "A♠", "attrs": {"data-card": "Ah", "aria-label": "Ace of Spades"},
         "classes": ["card", "ace_of_spades"]}

    Sources are tried in order of reliability and the first source that yields
    at least one card wins: data-cards, data-card, data-rank+data-suit,
    data-value, aria-label, alt, title, text, CSS class names.
    """
    if info is None:
        return []
    if isinstance(info, str):
        svg_card = parse_svg_card(info)
        return [svg_card] if svg_card else parse_cards(info)
    if isinstance(info, (list, tuple)):
        out: list[str] = []
        for item in info:
            out.extend(cards_from_element_info(item))
        return out
    if not isinstance(info, Mapping):
        return parse_cards(str(info))

    raw_attrs = info.get("attrs") or info.get("attributes") or {}
    attrs: dict[str, str] = {}
    if isinstance(raw_attrs, Mapping):
        for k, v in raw_attrs.items():
            attrs[str(k).lower()] = _as_text(v)
    classes = info.get("classes") or []

    def try_sources() -> list[str]:
        yield parse_cards(attrs.get("data-cards"))
        yield parse_cards(attrs.get("data-card"))
        rank = _norm_rank(attrs.get("data-rank", ""))
        suit = _norm_suit(attrs.get("data-suit", ""))
        yield [rank + suit] if rank and suit else []
        yield parse_cards(attrs.get("data-value"))
        svg_card = parse_svg_card(attrs.get("src"))
        yield [svg_card] if svg_card else []
        yield parse_cards(attrs.get("aria-label"))
        yield parse_cards(attrs.get("alt"))
        yield parse_cards(attrs.get("title"))
        yield parse_cards(_as_text(info.get("text")))
        class_cards: list[str] = []
        class_list: list[Any] = classes.split() if isinstance(classes, str) else (list(classes) if isinstance(classes, Iterable) else [])
        for cls in class_list:
            card = parse_card(str(cls))
            if card:
                class_cards.append(card)
        yield class_cards

    for candidate in try_sources():
        if candidate:
            return candidate
    return []


# ---------------------------------------------------------------------------
# Numeric parsing
# ---------------------------------------------------------------------------

_NOISE_RE = re.compile(r"\b(bb|bbs|big\s+blinds?|usd|eur|gbp|chips?)\b", re.I)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def parse_number(raw: Any, default: float = 0.0, *, non_negative: bool = False) -> float:
    """Leniently coerce a pot / bet string to float.

    Strips currency symbols, thousands separators, 'BB', 'Pot:', 'Call ',
    'To call:', etc.  Returns ``default`` when no finite number is present.
    Never raises.
    """
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value):
            return default
        return max(0.0, value) if non_negative else value
    if not isinstance(raw, str):
        return default
    s = raw.replace("\u00a0", " ").replace("\u2212", "-").strip()
    if not s:
        return default
    s = _NOISE_RE.sub(" ", s)
    s = s.replace(",", "").replace("_", "")
    m = _NUMBER_RE.search(s)
    if not m:
        return default
    try:
        value = float(m.group(0))
    except (TypeError, ValueError):  # pragma: no cover - regex guarantees a float
        return default
    if not math.isfinite(value):
        return default
    if non_negative:
        value = max(0.0, value)
    return value


def parse_pot(text: Any, default: float = 0.0) -> float:
    """Extract the pot size from text such as 'Pot: 1,250.50 BB' or '$420'."""
    return parse_number(text, default, non_negative=True)


def parse_to_call(text: Any, default: float = 0.0) -> float:
    """Extract the amount to call from 'Call 50', 'To call: 2.5 BB', '$12', ..."""
    return parse_number(text, default, non_negative=True)


# ---------------------------------------------------------------------------
# Game state + fingerprint
# ---------------------------------------------------------------------------

def street_for_board(board: Iterable[str]) -> str:
    """Street name for a board length; 'Unknown' for impossible lengths."""
    return BOARD_LENGTH_TO_STREET.get(len(list(board)), "Unknown")


def turn_fingerprint(
    hero_cards: Iterable[str], board_cards: Iterable[str], pot: float, to_call: float
) -> str:
    """Stable 16-hex digest of (hero, board, pot, to_call).

    Used by the auto-player to make sure the same decision state is never
    clicked twice while the site is still re-rendering.
    """
    hero_key = ",".join(hero_cards)
    board_key = ",".join(board_cards)
    payload = f"{hero_key}|{board_key}|{format(float(pot), '.2f')}|{format(float(to_call), '.2f')}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


OPPONENT_STATUSES = ("FOLD", "CHECK", "CALL", "BET", "RAISE", "ALL-IN", "WINNER", "SPLIT")
_STATUS_ALIASES: dict[str, str] = {
    "FOLD": "FOLD", "FOLDS": "FOLD", "FOLDED": "FOLD",
    "CHECK": "CHECK", "CHECKS": "CHECK", "CHECKED": "CHECK",
    "CALL": "CALL", "CALLS": "CALL", "CALLED": "CALL",
    "BET": "BET", "BETS": "BET",
    "RAISE": "RAISE", "RAISES": "RAISE",
    "WINNER": "WINNER", "WINNERS": "WINNER", "WON": "WINNER",
    "SPLIT": "SPLIT", "SPLITS": "SPLIT", "SPLIT POT": "SPLIT", "SPLIT-POT": "SPLIT",
    "ALL-IN": "ALL-IN", "ALL IN": "ALL-IN", "ALLIN": "ALL-IN", "ALL_IN": "ALL-IN",
}


def normalize_opponent_status(raw: Any) -> str:
    """Normalise a seat action label to FOLD/CHECK/CALL/BET/RAISE/ALL-IN."""
    if not isinstance(raw, str):
        return ""
    text = " ".join(raw.strip().upper().split())
    if not text:
        return ""
    if text in _STATUS_ALIASES:
        return _STATUS_ALIASES[text]
    for needle in ("ALL-IN", "ALL IN", "ALLIN", "WINNER", "SPLIT POT", "SPLIT", "RAISE", "CALL", "CHECK", "BET", "FOLD"):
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


@dataclass
class OpponentSeat:
    """One non-hero seat observed in the DOM snapshot."""

    seat_name: str = ""
    status: str = ""
    revealed_cards: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "seat_name": self.seat_name,
            "status": self.status,
            "revealed_cards": list(self.revealed_cards),
        }


def parse_opponents(snapshot: Mapping[str, Any] | None) -> list[OpponentSeat]:
    """Parse non-hero seats (name, action status, revealed face-up cards).

    Cards are decoded from element descriptors via ``cards_from_element_info``
    (which handles Gambit's unlabelled SVG face ``src`` data URIs through
    ``parse_svg_card``).  Card backs yield an empty ``revealed_cards`` list.
    Never raises on malformed snapshots.
    """
    if not isinstance(snapshot, Mapping):
        return []
    raw_opponents = snapshot.get("opponents")
    if not isinstance(raw_opponents, (list, tuple)):
        return []
    out: list[OpponentSeat] = []
    for item in raw_opponents:
        if not isinstance(item, Mapping):
            continue
        if _flag(item, "is_hero", False):
            continue
        seat_name = _as_text(item.get("seat_name") or item.get("name") or "").strip()
        if not seat_name or seat_name.strip().lower() in ("hero", "you"):
            continue
        # A "SPLIT"/"SPLIT POT" pot badge is a seat status, never a bot name.
        if normalize_opponent_status(seat_name) == "SPLIT":
            continue
        status = normalize_opponent_status(item.get("status") or item.get("raw_status") or "")
        raw_cards: Any = None
        for key in ("card_infos", "revealed_card_infos", "revealed_cards", "cards"):
            if key in item and item.get(key) is not None:
                raw_cards = item.get(key)
                break
        cards: list[str] = []
        if raw_cards is not None:
            if isinstance(raw_cards, (str, bytes)):
                cards = cards_from_element_info(raw_cards.decode() if isinstance(raw_cards, bytes) else raw_cards)
            elif isinstance(raw_cards, Iterable):
                for card_info in raw_cards:
                    cards.extend(cards_from_element_info(card_info))
        cards = dedupe_cards(cards)[:2]
        out.append(OpponentSeat(seat_name=seat_name, status=status, revealed_cards=cards))
    return out


DEFAULT_BIG_BLIND_BB = 1.0


@dataclass
class GameState:
    hero_cards: list[str] = field(default_factory=list)
    board_cards: list[str] = field(default_factory=list)
    pot: float = 0.0
    to_call: float = 0.0
    available_buttons: list[str] = field(default_factory=list)
    turn_indicator_active: bool = False
    is_hero_turn: bool = False
    street: str = "Unknown"
    fingerprint: str = ""
    issues: list[str] = field(default_factory=list)
    opponents: list[OpponentSeat] = field(default_factory=list)
    hero_stack: float = 0.0
    big_blind: float = DEFAULT_BIG_BLIND_BB
    post_hand: bool = False
    showdown: bool = False
    next_hand_available: bool = False
    see_result_available: bool = False
    rebuy_prompt_visible: bool = False
    rebuy_available: bool = False

    @property
    def valid(self) -> bool:
        """True when the state is complete enough to query the equity engine."""
        return (
            len(self.hero_cards) == 2
            and len(self.board_cards) in VALID_BOARD_LENGTHS
            and self.pot >= 0.0
            and self.to_call >= 0.0
            and not any("duplicate" in issue for issue in self.issues)
        )

    @property
    def spr(self) -> float:
        """Stack-to-pot ratio using the hero's live stack (bb units)."""
        if self.hero_stack <= 0:
            return 0.0
        return self.hero_stack / max(float(self.pot), 1.0)

    @property
    def stack_bb(self) -> float:
        """Hero stack measured in big blinds."""
        if self.hero_stack <= 0:
            return 0.0
        bb = self.big_blind if self.big_blind > 0 else DEFAULT_BIG_BLIND_BB
        return self.hero_stack / bb

    def as_dict(self) -> dict[str, Any]:
        return {
            "hero_cards": list(self.hero_cards),
            "board_cards": list(self.board_cards),
            "pot": self.pot,
            "to_call": self.to_call,
            "hero_stack": self.hero_stack,
            "big_blind": self.big_blind,
            "post_hand": self.post_hand,
            "showdown": self.showdown,
            "next_hand_available": self.next_hand_available,
            "see_result_available": self.see_result_available,
            "rebuy_prompt_visible": self.rebuy_prompt_visible,
            "rebuy_available": self.rebuy_available,
            "available_buttons": list(self.available_buttons),
            "turn_indicator_active": self.turn_indicator_active,
            "is_hero_turn": self.is_hero_turn,
            "street": self.street,
            "fingerprint": self.fingerprint,
            "issues": list(self.issues),
            "valid": self.valid,
        }


BUTTON_ACTIONS = ("fold", "check", "call", "raise")

# Text heuristics used only when a configured button selector finds nothing.
_BUTTON_TEXT_PATTERNS: dict[str, re.Pattern[str]] = {
    "fold": re.compile(r"\bfold\b", re.I),
    "check": re.compile(r"\bcheck\b", re.I),
    "call": re.compile(r"\bcall\b", re.I),
    "raise": re.compile(r"\b(raise|bet|all[\s-]?in)\b", re.I),
}
# Gambit's call button reads "Call: 50" (colon); the older bare "Call 50"
# notation is intentionally not used here so legacy snapshots keep reporting
# a missing to-call field when no explicit amount was supplied.
_CALL_COLON_RE = re.compile(r"(?<![a-z])call\s*:\s*([0-9][0-9,]*(?:\.[0-9]+)?)", re.I)


def _looks_like_odometer_text(text: str) -> bool:
    """True for Gambit's animated pot counter text ('0 1 2 ... 9')."""
    tokens = text.split()
    return len(tokens) >= 8 and all(len(tok) == 1 and tok.isdigit() for tok in tokens)


def _derive_to_call(buttons: Mapping[str, Any], visible_buttons: Iterable[Any]) -> float | None:
    """Read the amount from a Gambit-style 'Call: 50' action label."""
    texts: list[str] = []
    for info in buttons.values():
        if isinstance(info, Mapping) and _flag(info, "found", True):
            texts.append(_info_text(info))
    for candidate in visible_buttons:
        if isinstance(candidate, Mapping) and _button_available(candidate):
            texts.append(_info_text(candidate))
    for text in texts:
        match = _CALL_COLON_RE.search(text)
        if match:
            value = parse_number(match.group(1), default=-1.0, non_negative=True)
            if value != -1.0:
                return float(value)
    return None


def _optional_amount(text_raw: Any, attr_raw: Any) -> float | None:
    """Like the snapshot amount logic but returns None when nothing parses."""
    if isinstance(text_raw, str) and text_raw.strip() and not _looks_like_odometer_text(text_raw):
        parsed = parse_number(text_raw, default=-1.0, non_negative=True)
        if parsed != -1.0:
            return float(parsed)
    if attr_raw is not None and str(attr_raw).strip() != "":
        parsed = parse_number(attr_raw, default=-1.0, non_negative=True)
        if parsed != -1.0:
            return float(parsed)
    return None


def _flag(info: Any, key: str, default: bool = True) -> bool:
    if not isinstance(info, Mapping) or key not in info:
        return default
    value = info.get(key)
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _info_text(info: Any) -> str:
    if isinstance(info, Mapping):
        return _as_text(info.get("text") or info.get("label") or info.get("aria") or "")
    return _as_text(info)


def _normalize_button_text(text: Any) -> str:
    """Collapse whitespace and split letter/digit run-ons in action labels."""
    collapsed = " ".join(str(text or "").split())
    return re.sub(r"([A-Za-z])(\d)", r"\1 \2", collapsed)


def _button_available(info: Any) -> bool:
    """A configured button is available when found, visible and enabled."""
    if not isinstance(info, Mapping):
        return False
    if not _flag(info, "found", True):
        return False
    if not _flag(info, "visible", True):
        return False
    if not _flag(info, "enabled", True):
        return False
    return True


def _button_found(info: Any) -> bool:
    return isinstance(info, Mapping) and _flag(info, "found", True)


def parse_game_state(
    snapshot: Mapping[str, Any] | None,
    *,
    big_blind: float = DEFAULT_BIG_BLIND_BB,
) -> GameState:
    """Turn a raw DOM snapshot (plain dict) into a validated ``GameState``.

    The snapshot is expected to look like::

        {
          "hero_card_infos":  [{"text": "A♠", "attrs": {...}, "classes": [...]}, ...],
          "board_card_infos": [...],
          "pot_text": "Pot: 100 BB",  "pot_attr": "100",
          "to_call_text": "Call 50",  "to_call_attr": "50",
          "turn_indicator": {"found": true, "visible": true, "active": true, "text": "Your turn"},
          "buttons": {"fold": {"found": true, "visible": true, "enabled": true, "text": "Fold"}, ...},
          "visible_buttons": [{"text": "Fold", "visible": true, "enabled": true}, ...]
        }

    Every key is optional: a missing or malformed snapshot yields an empty,
    invalid ``GameState`` with explanatory ``issues`` instead of an exception.
    """
    issues: list[str] = []
    snap: Mapping[str, Any] = snapshot if isinstance(snapshot, Mapping) else {}
    if not isinstance(snapshot, Mapping):
        issues.append("snapshot missing or malformed")

    # -- cards ------------------------------------------------------------
    raw_hero = snap.get("hero_card_infos") or []
    raw_board = snap.get("board_card_infos") or []

    def _infos(raw: Any) -> list[Any]:
        if isinstance(raw, (str, bytes)):
            return parse_cards(raw) if isinstance(raw, str) else []
        if isinstance(raw, Iterable):
            return list(raw)
        return []

    hero: list[str] = []
    for info in _infos(raw_hero):
        hero.extend(cards_from_element_info(info))
    board: list[str] = []
    for info in _infos(raw_board):
        board.extend(cards_from_element_info(info))

    hero = dedupe_cards(hero)
    board = dedupe_cards(board)

    # Cross-zone duplicates are a DOM glitch: drop the board copy and flag it.
    dupes = [c for c in board if c in hero]
    if dupes:
        board = [c for c in board if c not in hero]
        issues.append(f"duplicate card(s) in hero and board: {', '.join(dupes)}")

    if len(hero) < 2:
        issues.append(f"hero cards incomplete ({len(hero)}/2 parsed)")
    elif len(hero) > 2:
        issues.append(f"more than 2 hero cards parsed ({len(hero)}); using first 2")
        hero = hero[:2]

    if len(board) not in VALID_BOARD_LENGTHS:
        issues.append(f"board has {len(board)} cards (expected 0, 3, 4 or 5)")
    elif len(board) > 5:
        board = board[:5]

    # -- buttons ----------------------------------------------------------
    buttons = snap.get("buttons") if isinstance(snap.get("buttons"), Mapping) else {}
    raw_fallback = snap.get("visible_buttons")
    visible_list: list[Any] = (
        list(raw_fallback)
        if isinstance(raw_fallback, Iterable) and not isinstance(raw_fallback, (str, bytes))
        else []
    )
    available: list[str] = []
    for action in BUTTON_ACTIONS:
        info = buttons.get(action)
        if _button_found(info):
            if _button_available(info):
                available.append(action)
            continue
        # Configured selector found nothing: fall back to visible button text.
        pattern = _BUTTON_TEXT_PATTERNS[action]
        for candidate in visible_list:
            if _button_available(candidate) and pattern.search(_normalize_button_text(_info_text(candidate))):
                available.append(action)
                break

    # -- numbers ----------------------------------------------------------
    pot = _optional_amount(snap.get("pot_text"), snap.get("pot_attr"))
    if pot is None:
        issues.append("pot not found; defaulting to 0.0")
        pot = 0.0

    to_call = _optional_amount(snap.get("to_call_text"), snap.get("to_call_attr"))
    if to_call is None:
        derived = _derive_to_call(buttons, visible_list)
        if derived is not None:
            to_call = derived
        elif "check" in available:
            # Checking is free: no explicit to-call label is needed.
            to_call = 0.0
    if to_call is None:
        issues.append("to-call amount not found; defaulting to 0.0")
        to_call = 0.0

    # -- hero stack -------------------------------------------------------
    hero_stack = 0.0
    hero_stack_known = False
    raw_stack = snap.get("hero_stack")
    if isinstance(raw_stack, str):
        if raw_stack.strip():
            hero_stack = parse_number(raw_stack, default=0.0, non_negative=True)
            hero_stack_known = True
    elif isinstance(raw_stack, (int, float)) and not isinstance(raw_stack, bool):
        try:
            candidate = float(raw_stack)
            if math.isfinite(candidate) and candidate >= 0.0:
                hero_stack = candidate
                hero_stack_known = True
        except (TypeError, ValueError):
            hero_stack = 0.0
    if not hero_stack_known:
        stack_text = snap.get("hero_stack_text")
        if isinstance(stack_text, str) and stack_text.strip():
            hero_stack = parse_number(stack_text, default=0.0, non_negative=True)
            hero_stack_known = True

    # -- turn indicator ---------------------------------------------------
    turn_info = snap.get("turn_indicator")
    indicator_found = isinstance(turn_info, Mapping) and _flag(turn_info, "found", True)
    indicator_active = False
    if indicator_found:
        visible = _flag(turn_info, "visible", True)
        active = _flag(turn_info, "active", True)
        # If the extractor supplied no explicit 'active' flag, fall back to text.
        text = _info_text(turn_info).lower()
        if "active" not in turn_info and text:
            active = any(word in text for word in ("your turn", "your_turn", "your-turn", "to act", "action"))
        indicator_active = bool(visible and active)

    is_hero_turn = (indicator_active and bool(available)) if indicator_found else bool(available)

    # -- rebuy prompt gating: only when actually busted and not acting ----
    raw_prompt = snap.get("rebuy_prompt_visible")
    if isinstance(raw_prompt, Mapping):
        rebuy_prompt_visible = _flag(raw_prompt, "visible", True)
    else:
        rebuy_prompt_visible = bool(raw_prompt)
    raw_rebuy = snap.get("rebuy")
    if isinstance(raw_rebuy, Mapping) and _button_available(raw_rebuy):
        rebuy_prompt_visible = True
    # Never treat a permanent Top Up / Add Chips / Rebuy control as a bust
    # prompt while Hero still has chips, and never trigger rebuy from a zero
    # stack alone (e.g. Hero all-in mid-hand while the board runs out).
    # Require a visible rebuy prompt/modal AND a known busted stack AND no turn.
    stack_busted = hero_stack_known and hero_stack <= 0.0
    rebuy_available = bool(rebuy_prompt_visible and stack_busted and not is_hero_turn)

    # -- post-hand / showdown controls + revealed cards -------------------
    opponents = parse_opponents(snap)
    control_texts: list[str] = []
    raw_controls = snap.get("post_hand_controls")
    if isinstance(raw_controls, (list, tuple)):
        for control in raw_controls:
            if not isinstance(control, Mapping):
                continue
            if not _flag(control, "visible", True):
                continue
            text = _info_text(control).strip().lower()
            if text in ("next hand", "share", "review"):
                control_texts.append(text)
    # The visible_buttons fallback may also carry post-hand controls.
    for candidate in visible_list:
        if _button_available(candidate):
            text = _info_text(candidate).strip().lower()
            if text in ("next hand", "share", "review"):
                control_texts.append(text)

    raw_next = snap.get("next_hand")
    next_hand_available = False
    if isinstance(raw_next, Mapping):
        if _flag(raw_next, "found", True):
            next_text = _info_text(raw_next).strip().lower()
            if (
                _flag(raw_next, "visible", True)
                and _flag(raw_next, "enabled", True)
                and (not next_text or next_text == "next hand")
            ):
                next_hand_available = True
    if "next hand" in control_texts:
        next_hand_available = True

    see_result_available = False
    raw_see = snap.get("see_result")
    if isinstance(raw_see, Mapping):
        if _flag(raw_see, "found", True):
            see_text = _info_text(raw_see).strip().lower()
            if (
                _flag(raw_see, "visible", True)
                and _flag(raw_see, "enabled", True)
                and (not see_text or re.fullmatch(r"(?:see|show)\s+results?", see_text))
            ):
                see_result_available = True
    if bool(snap.get("see_result_available")):
        see_result_available = True
    # visible_buttons fallback (native buttons may expose See Result text)
    for candidate in visible_list:
        if _button_available(candidate):
            if re.fullmatch(r"(?:see|show)\s+results?", _info_text(candidate).strip(), re.I):
                see_result_available = True
                break

    showdown_revealed = any(seat.revealed_cards for seat in opponents)
    post_hand = bool(control_texts or next_hand_available or see_result_available or showdown_revealed)
    showdown = post_hand

    try:
        bb = float(big_blind)
    except (TypeError, ValueError):
        bb = DEFAULT_BIG_BLIND_BB
    if not math.isfinite(bb) or bb <= 0:
        bb = DEFAULT_BIG_BLIND_BB

    return GameState(
        hero_cards=hero,
        board_cards=board,
        pot=pot,
        to_call=to_call,
        available_buttons=available,
        turn_indicator_active=indicator_active,
        is_hero_turn=is_hero_turn,
        street=street_for_board(board),
        fingerprint=turn_fingerprint(hero, board, pot, to_call),
        issues=issues,
        opponents=opponents,
        hero_stack=hero_stack,
        big_blind=bb,
        post_hand=post_hand,
        showdown=showdown,
        next_hand_available=next_hand_available,
        see_result_available=see_result_available,
        rebuy_prompt_visible=rebuy_prompt_visible,
        rebuy_available=rebuy_available,
    )
