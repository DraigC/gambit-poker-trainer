"""Unit tests for the pure DOM -> game-state parser (bot/parser.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bot.parser import (
    GameState,
    cards_from_element_info,
    dedupe_cards,
    parse_card,
    parse_cards,
    parse_game_state,
    normalize_opponent_status,
    parse_number,
    parse_opponents,
    parse_pot,
    parse_svg_card,
    parse_to_call,
    street_for_board,
    turn_fingerprint,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GAMBIT_FACES = json.loads((FIXTURES / "gambit_face_cards.json").read_text(encoding="utf-8"))
GAMBIT_SHOWDOWN = json.loads((FIXTURES / "gambit_showdown_snapshot.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Card normalisation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ah", "Ah"), ("ah", "Ah"), ("AS", "As"), ("As", "As"),
        ("A♠", "As"), ("A♥", "Ah"), ("Q♦", "Qd"), ("J♣", "Jc"),
        ("A♤", "As"), ("K♡", "Kh"), ("Q♢", "Qd"), ("J♧", "Jc"),
        ("10d", "Td"), ("10♦", "Td"), ("T♦", "Td"), ("Td", "Td"),
        ("10♥", "Th"), ("10h", "Th"), ("Th", "Th"),
        ("2c", "2c"), ("2C", "2c"), ("9 s", "9s"), ("9_s", "9s"), ("9-s", "9s"),
        ("ace_of_spades", "As"), ("ace of spades", "As"), ("Ace of Spades", "As"),
        ("king_of_hearts", "Kh"), ("queen_of_diamonds", "Qd"),
        ("jack_of_clubs", "Jc"), ("10_of_hearts", "Th"), ("10_of_diamonds", "Td"),
        ("card-ace-hearts", "Ah"), ("card_king_spades", "Ks"), ("cardah", "Ah"),
        ("Ace♠", "As"), ("ace ♠", "As"), ("spades ace", "As"),
        ("deuce of clubs", "2c"), ("acespades", "As"), ("aceofspades", "As"),
        ("t_of_diamonds", "Td"), ("10hearts", "Th"),
        ("  Ah  ", "Ah"), ("\tKd\n", "Kd"),
    ],
)
def test_parse_card_accepts_common_notations(raw: str, expected: str) -> None:
    assert parse_card(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "", "   ", None, 123, 4.5, True, [], {}, "Xx", "A", "1s", "11h", "Ahh",
        "AhKd", "ace_of", "of_spades", "♠", "🂡", "hello world", "Z9", "0h",
    ],
)
def test_parse_card_rejects_invalid_input_safely(raw) -> None:
    assert parse_card(raw) is None


def test_parse_cards_extracts_multiple_cards_and_ignores_junk() -> None:
    assert parse_cards("Ah Kd + Qs Jh 2c") == ["Ah", "Kd", "Qs", "Jh", "2c"]
    assert parse_cards("A♠ 10♥") == ["As", "Th"]
    assert parse_cards("AhKd") == ["Ah", "Kd"]
    assert parse_cards("AhKdQsJh2c") == ["Ah", "Kd", "Qs", "Jh", "2c"]
    assert parse_cards("ace_of_spades, 10_of_hearts") == ["As", "Th"]
    assert parse_cards("Hero: [Ah Kd] Board: Qs Jh 2c") == ["Ah", "Kd", "Qs", "Jh", "2c"]
    assert parse_cards("Q♦ J♣ 10♠") == ["Qd", "Jc", "Ts"]
    assert parse_cards("ah kd") == ["Ah", "Kd"]
    assert parse_cards("nothing to see") == []
    assert parse_cards("") == []
    assert parse_cards(None) == []
    assert parse_cards(12345) == []
    assert parse_cards(["Ah", "Kd"]) == ["Ah", "Kd"]
    # duplicates are preserved by parse_cards (dedupe is a separate concern)
    assert parse_cards("As As Kd") == ["As", "As", "Kd"]


def test_dedupe_cards_preserves_order() -> None:
    assert dedupe_cards(["As", "Kd", "As", "Qh", "Kd"]) == ["As", "Kd", "Qh"]


# ---------------------------------------------------------------------------
# Numeric parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Pot: 100 BB", 100.0),
        ("Pot: 1,250.50 BB", 1250.5),
        ("$420", 420.0),
        ("€75.25", 75.25),
        ("£40", 40.0),
        ("Call 50", 50.0),
        ("To call: 2.5 BB", 2.5),
        ("Bet to call 75 chips", 75.0),
        ("12bb", 12.0),
        ("2.5 bbs", 2.5),
        ("1,234,567.89", 1234567.89),
        ("100", 100.0),
        ("0", 0.0),
        ("+25", 25.0),
        ("total pot: 390.0 big blinds", 390.0),
        ("", 0.0),
        ("—", 0.0),
        ("Check", 0.0),
        ("no digits here", 0.0),
        ("nan", 0.0),
        ("inf", 0.0),
        (None, 0.0),
        (True, 0.0),
        (False, 0.0),
        (42, 42.0),
        (3.5, 3.5),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
    ],
)
def test_parse_number_strips_noise_and_defaults_safely(raw, expected: float) -> None:
    assert parse_number(raw) == pytest.approx(expected)


def test_parse_number_non_negative_and_custom_default() -> None:
    assert parse_number("-50", non_negative=True) == 0.0
    assert parse_number(-50, non_negative=True) == 0.0
    assert parse_number("-12.5") == -12.5
    assert parse_number("garbage", default=-1.0) == -1.0
    assert parse_number(None, default=-1.0) == -1.0


def test_parse_pot_and_to_call_helpers() -> None:
    assert parse_pot("Pot: 100 BB") == 100.0
    assert parse_pot("Total Pot: 1,234.5") == 1234.5
    assert parse_pot("$420") == 420.0
    assert parse_pot("—") == 0.0
    assert parse_pot(None, default=5.0) == 5.0
    assert parse_to_call("Call 50") == 50.0
    assert parse_to_call("To call: 2.5 BB") == 2.5
    assert parse_to_call("Check") == 0.0
    assert parse_to_call("-10") == 0.0
    assert parse_to_call("$50.25") == 50.25


# ---------------------------------------------------------------------------
# Element descriptors
# ---------------------------------------------------------------------------

def test_cards_from_element_info_source_priority() -> None:
    # data-card beats conflicting text and class
    info = {"text": "K♠", "attrs": {"data-card": "Ah"}, "classes": ["card", "king_of_spades"]}
    assert cards_from_element_info(info) == ["Ah"]
    # data-cards holds several cards
    assert cards_from_element_info({"attrs": {"data-cards": "Ah Kd"}}) == ["Ah", "Kd"]
    # data-rank + data-suit
    assert cards_from_element_info({"attrs": {"data-rank": "10", "data-suit": "hearts"}}) == ["Th"]
    assert cards_from_element_info({"attrs": {"data-rank": "q", "data-suit": "D"}}) == ["Qd"]
    # aria-label / alt / title
    assert cards_from_element_info({"attrs": {"aria-label": "Ace of Spades"}}) == ["As"]
    assert cards_from_element_info({"attrs": {"alt": "10 of Hearts"}}) == ["Th"]
    assert cards_from_element_info({"attrs": {"title": "Q♣"}}) == ["Qc"]
    # data-value
    assert cards_from_element_info({"attrs": {"data-value": "Kd"}}) == ["Kd"]
    # unicode text
    assert cards_from_element_info({"text": "A♠", "classes": ["card"], "attrs": {}}) == ["As"]
    assert cards_from_element_info({"text": "10♥"}) == ["Th"]
    # CSS class names
    assert cards_from_element_info({"classes": ["card", "ace_of_spades"]}) == ["As"]
    assert cards_from_element_info({"classes": "card ten_of_hearts"}) == ["Th"]
    # fullname aliases
    assert cards_from_element_info({"attributes": {"data-card": "2c"}}) == ["2c"]


def test_cards_from_element_info_malformed_inputs() -> None:
    assert cards_from_element_info(None) == []
    assert cards_from_element_info(42) == []
    assert cards_from_element_info({}) == []
    assert cards_from_element_info({"text": "no cards here", "classes": ["card", "back"]}) == []
    assert cards_from_element_info({"attrs": {"data-card": "ZZ"}}) == []
    # list of descriptors is merged
    assert cards_from_element_info([{"attrs": {"data-card": "Ah"}}, "Kd", {"classes": ["queen_of_hearts"]}]) == ["Ah", "Kd", "Qh"]


# ---------------------------------------------------------------------------
# Gambit captured DOM: unlabelled SVG card faces
# ---------------------------------------------------------------------------

def test_gambit_svg_face_cards_decode_from_captured_markup() -> None:
    # Snapshot faces: board Qh 6d 5s, hero 8d 9d (all exact bundle data URIs).
    for code in ("Qh", "6d", "5s", "8d", "9d"):
        assert parse_svg_card(GAMBIT_FACES[code]) == code
    # Direct string or element descriptor both decode; plain card-back PNGs and
    # unknown/changed SVGs are safely ignored.
    assert cards_from_element_info(GAMBIT_FACES["Qh"]) == ["Qh"]
    assert cards_from_element_info({"text": "", "attrs": {"src": GAMBIT_FACES["8d"], "alt": ""}}) == ["8d"]
    assert cards_from_element_info({"attrs": {"src": "/assets/assets/poker/cards/card-back.53f2dffb3f07c154847390d1e134e71a.png"}}) == []
    assert parse_svg_card("data:image/svg+xml,%3Csvg%3E%3C/svg%3E") is None
    assert parse_svg_card("/assets/card-back.png") is None
    assert parse_svg_card(None) is None and parse_svg_card(123) is None
    # Explicit card attributes still take precedence over an SVG src.
    assert cards_from_element_info({"attrs": {"data-card": "Ah", "src": GAMBIT_FACES["8d"]}}) == ["Ah"]


def _gambit_snapshot(**overrides) -> dict:
    def face_infos(codes: list[str]) -> list[dict]:
        return [{"text": "", "attrs": {"src": GAMBIT_FACES[c], "alt": ""}, "classes": []} for c in codes]

    snap = {
        "hero_card_infos": face_infos(["8d", "9d"]),
        "board_card_infos": face_infos(["Qh", "6d", "5s"]),
        # Animated odometer text; aria-label carries the real pot value.
        "pot_text": "0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9",
        "pot_attr": "5",
        "to_call_text": "",
        "to_call_attr": "",
        "turn_indicator": {"found": True, "visible": True, "active": True, "text": "ACTION 198"},
        "buttons": {a: {"found": False, "visible": False, "enabled": False, "text": ""} for a in ("fold", "check", "call", "raise")},
        "visible_buttons": [
            {"text": "Fold", "visible": True, "enabled": True, "tag": "DIV"},
            {"text": "Check", "visible": True, "enabled": True, "tag": "DIV"},
            {"text": "Bet: 3", "visible": True, "enabled": True, "tag": "DIV"},
        ],
        "raise_input": {"found": True, "visible": True, "enabled": True, "value": "3"},
    }
    snap.update(overrides)
    return snap


def test_parse_game_state_gambit_captured_state() -> None:
    state = parse_game_state(_gambit_snapshot())
    assert state.hero_cards == ["8d", "9d"]
    assert state.board_cards == ["Qh", "6d", "5s"]
    assert state.pot == 5.0
    assert state.to_call == 0.0  # free check visible -> 0 without an issue
    assert state.available_buttons == ["fold", "check", "raise"]
    assert state.turn_indicator_active is True
    assert state.is_hero_turn is True
    assert state.street == "Flop"
    assert state.issues == [] and state.valid is True


def test_parse_game_state_gambit_call_label_and_inactive_turn() -> None:
    facing_bet = parse_game_state(_gambit_snapshot(
        visible_buttons=[
            {"text": "Fold", "visible": True, "enabled": True},
            {"text": "Call: 50", "visible": True, "enabled": True},
            {"text": "Raise: 150", "visible": True, "enabled": True},
        ],
    ))
    assert facing_bet.available_buttons == ["fold", "call", "raise"]
    assert facing_bet.to_call == 50.0
    assert facing_bet.issues == []

    # When it is not the hero's turn, the hero seat block only shows the stack.
    waiting = parse_game_state(_gambit_snapshot(
        turn_indicator={"found": True, "visible": True, "active": False, "text": "198"},
    ))
    assert waiting.turn_indicator_active is False and waiting.is_hero_turn is False

    # Without an explicit active flag, "ACTION 198" still reads as hero's turn.
    implicit = parse_game_state(_gambit_snapshot(
        turn_indicator={"found": True, "visible": True, "text": "ACTION 198"},
    ))
    assert implicit.is_hero_turn is True


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

def _hero(*cards: str) -> list[dict]:
    return [{"text": f"{c[0]}♠" if c[1] == "s" else c, "attrs": {"data-card": c}, "classes": ["card"]} for c in cards]


def _btn(found: bool = True, visible: bool = True, enabled: bool = True, text: str = "") -> dict:
    return {"found": found, "visible": visible, "enabled": enabled, "text": text}


def _snapshot(**overrides) -> dict:
    snap = {
        "hero_card_infos": _hero("Ah", "Kd"),
        "board_card_infos": _hero("Qs", "Jh", "2c"),
        "pot_text": "Pot: 100 BB",
        "pot_attr": "100",
        "to_call_text": "To call: 50 BB",
        "to_call_attr": "50",
        "turn_indicator": {"found": True, "visible": True, "active": True, "text": "Your turn to act"},
        "buttons": {
            "fold": _btn(text="Fold"),
            "check": _btn(found=True, visible=False, enabled=False, text="Check"),
            "call": _btn(text="Call 50"),
            "raise": _btn(text="Raise"),
        },
        "visible_buttons": [
            {"text": "Fold", "visible": True, "enabled": True},
            {"text": "Call 50", "visible": True, "enabled": True},
            {"text": "Raise", "visible": True, "enabled": True},
        ],
        "raise_input": {"found": True, "visible": True, "enabled": True, "value": ""},
        "raise_confirm": {"found": True, "visible": False, "enabled": False, "text": "Confirm Raise"},
    }
    snap.update(overrides)
    return snap


def test_parse_game_state_full_snapshot() -> None:
    state = parse_game_state(_snapshot())
    assert isinstance(state, GameState)
    assert state.hero_cards == ["Ah", "Kd"]
    assert state.board_cards == ["Qs", "Jh", "2c"]
    assert state.pot == 100.0
    assert state.to_call == 50.0
    assert state.available_buttons == ["fold", "call", "raise"]
    assert state.turn_indicator_active is True
    assert state.is_hero_turn is True
    assert state.street == "Flop"
    assert state.issues == []
    assert state.valid is True
    assert len(state.fingerprint) == 16
    d = state.as_dict()
    assert d["hero_cards"] == ["Ah", "Kd"] and d["valid"] is True and d["street"] == "Flop"


def test_parse_game_state_missing_or_malformed_snapshot_never_raises() -> None:
    for junk in (None, "nonsense", 42, [], {"hero_card_infos": 5, "buttons": "x", "pot_text": 7, "visible_buttons": 3}):
        state = parse_game_state(junk)
        assert isinstance(state, GameState)
        assert state.valid is False
        assert state.is_hero_turn is False
        assert state.available_buttons == []
        assert state.street == "Unknown" or state.street == "Preflop"
        assert state.issues  # explains what was missing


def test_parse_game_state_reports_incomplete_and_impossible_cards() -> None:
    one_hero = parse_game_state(_snapshot(hero_card_infos=_hero("Ah")))
    assert one_hero.valid is False and any("hero" in i for i in one_hero.issues)

    three_hero = parse_game_state(_snapshot(hero_card_infos=_hero("Ah", "Kd", "Qc")))
    assert three_hero.hero_cards == ["Ah", "Kd"] and three_hero.valid is True
    assert any("first 2" in i for i in three_hero.issues)

    for board in (["Qs"], ["Qs", "Jh"], ["Qs", "Jh", "2c", "9d", "4c", "7s"]):
        st = parse_game_state(_snapshot(board_card_infos=_hero(*board)))
        assert st.valid is False
        assert any("board" in i for i in st.issues)
        assert st.street == "Unknown"

    dup = parse_game_state(_snapshot(board_card_infos=_hero("Ah", "Jh", "2c")))
    assert dup.valid is False
    assert dup.board_cards == ["Jh", "2c"]
    assert any("duplicate" in i and "Ah" in i for i in dup.issues)

    dup_in_board = parse_game_state(_snapshot(board_card_infos=_hero("Qs", "Qs", "2c")))
    assert dup_in_board.board_cards == ["Qs", "2c"] and dup_in_board.valid is False

    # garbage card elements are skipped, never raised on
    mixed = parse_game_state(_snapshot(board_card_infos=_hero("Qs", "Jh", "2c") + [{"text": "card back"}, None, 7]))
    assert mixed.board_cards == ["Qs", "Jh", "2c"] and mixed.valid is True


def test_parse_game_state_pot_and_to_call_prefer_text_then_attr_then_zero() -> None:
    st = parse_game_state(_snapshot(pot_text="Pot: 1,250.50 BB", pot_attr="", to_call_text="Call 100 BB", to_call_attr=""))
    assert st.pot == 1250.5 and st.to_call == 100.0

    # Text without digits ("—") falls back to the data attribute.
    st = parse_game_state(_snapshot(pot_text="Pot: —", pot_attr="75", to_call_text="", to_call_attr="25"))
    assert st.pot == 75.0 and st.to_call == 25.0

    # Explicit numeric zero in text wins over a stale attribute.
    st = parse_game_state(_snapshot(pot_text="Pot: 0 BB", pot_attr="99", to_call_text="To call: 0 BB", to_call_attr="50"))
    assert st.pot == 0.0 and st.to_call == 0.0

    # Both missing -> 0.0 with issues, still a valid state otherwise.
    st = parse_game_state(_snapshot(pot_text="", pot_attr="", to_call_text="", to_call_attr=""))
    assert st.pot == 0.0 and st.to_call == 0.0
    assert sum("defaulting to 0.0" in i for i in st.issues) == 2
    assert st.valid is True


def test_parse_game_state_buttons_require_found_visible_enabled() -> None:
    snap = _snapshot(
        buttons={
            "fold": _btn(text="Fold"),
            "check": _btn(text="Check"),  # found + visible + enabled
            "call": _btn(found=True, visible=True, enabled=False, text="Call 50"),  # disabled
            "raise": _btn(found=True, visible=False, enabled=True, text="Raise"),  # hidden
        }
    )
    state = parse_game_state(snap)
    assert state.available_buttons == ["fold", "check"]

    # found:false -> configured selector missed, so text fallback applies
    snap = _snapshot(
        buttons={"fold": _btn(found=False), "check": _btn(found=False), "call": _btn(found=False), "raise": _btn(found=False)},
        visible_buttons=[
            {"text": "Fold", "visible": True, "enabled": True},
            {"text": "Call 50", "visible": True, "enabled": True},
            {"text": "Raise 3x", "visible": True, "enabled": True},
            {"text": "Sit Out", "visible": True, "enabled": True},
        ],
    )
    state = parse_game_state(snap)
    assert state.available_buttons == ["fold", "call", "raise"]

    # A found-but-hidden configured button must NOT be replaced by a lookalike.
    snap = _snapshot(
        buttons={"fold": _btn(), "check": _btn(found=True, visible=False, enabled=False), "call": _btn(found=True, visible=False, enabled=False), "raise": _btn()},
        visible_buttons=[{"text": "Check", "visible": True, "enabled": True}, {"text": "Call", "visible": True, "enabled": True}],
    )
    assert parse_game_state(snap).available_buttons == ["fold", "raise"]

    # Disabled visible fallback buttons are ignored.
    snap = _snapshot(
        buttons={},
        visible_buttons=[{"text": "Fold", "visible": True, "enabled": False}, {"text": "All-In", "visible": True, "enabled": True}],
    )
    assert parse_game_state(snap).available_buttons == ["raise"]


def test_parse_game_state_turn_detection() -> None:
    # active indicator + buttons -> hero's turn
    assert parse_game_state(_snapshot()).is_hero_turn is True
    # inactive indicator + buttons -> NOT hero's turn
    inactive = _snapshot(turn_indicator={"found": True, "visible": True, "active": False, "text": "Waiting for opponent bot…"})
    assert parse_game_state(inactive).is_hero_turn is False
    assert parse_game_state(inactive).turn_indicator_active is False
    # active indicator + no buttons -> not actionable
    no_btns = _snapshot(buttons={}, visible_buttons=[])
    assert parse_game_state(no_btns).is_hero_turn is False
    # no indicator element at all -> buttons decide
    no_indicator = _snapshot(turn_indicator=None)
    assert parse_game_state(no_indicator).is_hero_turn is True
    assert parse_game_state(_snapshot(turn_indicator={"found": False})).is_hero_turn is True
    assert parse_game_state(_snapshot(turn_indicator=None, buttons={}, visible_buttons=[])).is_hero_turn is False
    # indicator without an explicit 'active' key: text decides
    text_on = _snapshot(turn_indicator={"found": True, "visible": True, "text": "Your turn to act"})
    assert parse_game_state(text_on).is_hero_turn is True
    text_off = _snapshot(turn_indicator={"found": True, "visible": True, "text": "Waiting for opponent…"})
    assert parse_game_state(text_off).is_hero_turn is False
    # invisible indicator is never active
    hidden = _snapshot(turn_indicator={"found": True, "visible": False, "active": True, "text": "Your turn"})
    assert parse_game_state(hidden).is_hero_turn is False


def test_parse_game_state_street_mapping() -> None:
    assert street_for_board([]) == "Preflop"
    assert street_for_board(["Qs", "Jh", "2c"]) == "Flop"
    assert street_for_board(["Qs", "Jh", "2c", "9d"]) == "Turn"
    assert street_for_board(["Qs", "Jh", "2c", "9d", "4c"]) == "River"
    assert street_for_board(["Qs", "Jh"]) == "Unknown"
    preflop = parse_game_state(_snapshot(board_card_infos=[]))
    assert preflop.street == "Preflop" and preflop.valid is True


def test_turn_fingerprint_is_stable_and_sensitive() -> None:
    base = turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50)
    assert base == turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100.0, 50.0)
    assert len(base) == 16 and all(c in "0123456789abcdef" for c in base)
    assert base != turn_fingerprint(["Ad", "Kd"], ["Qs", "Jh", "2c"], 100, 50)  # hero
    assert base != turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2d"], 100, 50)  # board
    assert base != turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 101, 50)  # pot
    assert base != turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 51)  # to_call
    assert base != turn_fingerprint(["Kd", "Ah"], ["Qs", "Jh", "2c"], 100, 50)  # order matters
    assert base != turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c", "9d"], 100, 50)
    # state.fingerprint is wired to the parsed values
    state = parse_game_state(_snapshot())
    assert state.fingerprint == base


# ---------------------------------------------------------------------------
# Non-hero seats + revealed SVG face cards
# ---------------------------------------------------------------------------

def _face_info(code: str) -> dict:
    return {"text": "", "attrs": {"src": GAMBIT_FACES[code], "alt": ""}, "classes": []}


def test_normalize_opponent_status_aliases_and_noise() -> None:
    assert normalize_opponent_status("fold") == "FOLD"
    assert normalize_opponent_status(" Called ") == "CALL"
    assert normalize_opponent_status("RAISES") == "RAISE"
    assert normalize_opponent_status("all in") == "ALL-IN"
    assert normalize_opponent_status("ALL_IN") == "ALL-IN"
    assert normalize_opponent_status("Bet: 50") == "BET"
    assert normalize_opponent_status("FOLD Wendy 200") == "FOLD"
    assert normalize_opponent_status("SPLIT") == "SPLIT"
    assert normalize_opponent_status("split pot") == "SPLIT"
    assert normalize_opponent_status("SPLIT POT 200") == "SPLIT"
    assert normalize_opponent_status("") == ""
    assert normalize_opponent_status(None) == ""
    assert normalize_opponent_status("thinking") == ""


def test_split_badge_parsed_as_status_and_never_a_seat_name() -> None:
    state = parse_game_state(_gambit_snapshot(opponents=[
        {"seat_name": "Wendy", "status": "SPLIT POT", "card_infos": [_face_info("Qh"), _face_info("8d")]},
        {"seat_name": "SPLIT", "status": "SPLIT"},
        {"seat_name": "SPLIT POT", "status": "SPLIT"},
    ]))
    assert [(o.seat_name, o.status) for o in state.opponents] == [("Wendy", "SPLIT")]


def test_rebuy_requires_visible_prompt_zero_stack_and_no_hero_turn() -> None:
    # All-in mid-hand: zero stack but no rebuy modal visible -> never rebuy.
    all_in = parse_game_state(_snapshot(
        hero_stack=0,
        turn_indicator={"found": True, "visible": True, "active": False, "text": "ALL-IN"},
        buttons={},
        visible_buttons=[],
        rebuy_prompt_visible=False,
        rebuy_available=True,  # stale/raw flag must not bypass the prompt check
    ))
    assert all_in.hero_stack == 0.0
    assert all_in.is_hero_turn is False
    assert all_in.rebuy_available is False

    # Real bust: visible prompt + zero stack + no hero turn -> rebuy allowed.
    busted = parse_game_state(_snapshot(
        hero_stack=0,
        turn_indicator={"found": True, "visible": True, "active": False, "text": "BUST"},
        buttons={},
        visible_buttons=[],
        rebuy_prompt_visible=True,
    ))
    assert busted.rebuy_available is True

    # Active hero turn suppresses rebuy even with prompt and zero stack.
    active = parse_game_state(_snapshot(
        hero_stack=0,
        rebuy_prompt_visible=True,
    ))
    assert active.is_hero_turn is True
    assert active.rebuy_available is False


def test_parse_opponents_with_revealed_svg_cards_and_card_backs() -> None:
    card_back = "/assets/assets/poker/cards/card-back.53f2dffb3f07c154847390d1e134e71a.png"
    snap = _gambit_snapshot(
        opponents=[
            {
                "seat_name": "Wendy",
                "status": "RAISE",
                "card_infos": [_face_info("Qh"), _face_info("8d")],
            },
            {
                "seat_name": "Bobby",
                "status": "CALL",
                # Unlabelled SVG + card-back PNG -> only the face card counts.
                "card_infos": [
                    {"text": "", "attrs": {"src": card_back, "alt": ""}, "classes": []},
                    _face_info("6d"),
                    {"text": "", "attrs": {"src": card_back, "alt": ""}, "classes": []},
                ],
            },
            {
                "seat_name": "FaceDown",
                "status": "FOLD",
                "card_infos": [{"text": "", "attrs": {"src": card_back}, "classes": []}],
            },
            {"seat_name": "Hero", "status": "BET", "card_infos": [_face_info("5s")]},
            {"seat_name": "  ", "status": "CALL"},
            {"seat_name": "Ignored", "is_hero": True, "status": "CALL"},
            "malformed",
        ]
    )
    state = parse_game_state(snap)
    assert [(o.seat_name, o.status, o.revealed_cards) for o in state.opponents] == [
        ("Wendy", "RAISE", ["Qh", "8d"]),
        ("Bobby", "CALL", ["6d"]),
        ("FaceDown", "FOLD", []),
    ]
    assert state.post_hand is True and state.showdown is True
    base_dict = parse_game_state(_gambit_snapshot()).as_dict()
    state_dict = state.as_dict()
    assert {k: v for k, v in state_dict.items() if k not in ("post_hand", "showdown")} == {
        k: v for k, v in base_dict.items() if k not in ("post_hand", "showdown")
    }
    assert "opponents" not in state.as_dict()


def test_parse_gambit_showdown_snapshot_decodes_all_five_opponent_hands() -> None:
    """Real seat snippets from bot/dom_snapshot.html include folded/winner hands."""
    snap = _gambit_snapshot(
        opponents=GAMBIT_SHOWDOWN["opponents"],
        post_hand_controls=GAMBIT_SHOWDOWN["post_hand_controls"],
        next_hand=GAMBIT_SHOWDOWN["next_hand"],
        post_hand_visible=True,
    )
    state = parse_game_state(snap, big_blind=2.0)
    assert state.big_blind == 2.0
    assert [(o.seat_name, o.status, o.revealed_cards) for o in state.opponents] == [
        ("Isabel", "FOLD", ["5c", "Ts"]),
        ("Pierre", "FOLD", ["9h", "Qc"]),
        ("Nora", "FOLD", ["Ks", "Qd"]),
        ("Jimmy", "WINNER", ["2c", "Ac"]),
        ("Luke", "FOLD", ["8c", "7d"]),
    ]
    assert state.post_hand is True
    assert state.showdown is True
    assert state.next_hand_available is True


def test_normalize_and_parse_winner_status() -> None:
    assert normalize_opponent_status("WINNER") == "WINNER"
    assert normalize_opponent_status("Won") == "WINNER"
    state = parse_game_state(_gambit_snapshot(opponents=[
        {"seat_name": "Jimmy", "status": "WINNER", "card_infos": [_face_info("Qh"), _face_info("8d")]},
    ]))
    assert state.opponents[0].status == "WINNER"
    assert state.opponents[0].revealed_cards == ["Qh", "8d"]
    assert state.showdown is True and state.post_hand is True


def test_post_hand_controls_detect_next_hand_share_review() -> None:
    snap = _gambit_snapshot(
        opponents=[],
        post_hand_controls=[
            {"text": "Next Hand", "visible": True, "enabled": True},
            {"text": "Share", "visible": True, "enabled": True},
            {"text": "Review", "visible": True, "enabled": True},
        ],
        next_hand={"found": True, "visible": True, "enabled": True, "text": "Next Hand"},
    )
    state = parse_game_state(snap)
    assert state.post_hand is True and state.showdown is True
    assert state.next_hand_available is True
    assert state.is_hero_turn is True  # post-hand detection is independent of turn


def test_parse_opponents_never_raises_on_malformed_snapshots() -> None:
    for junk in (None, "x", 42, [], {}, {"opponents": "nope"}, {"opponents": [None, 1, []]}):
        assert parse_opponents(junk) == []


# ---------------------------------------------------------------------------
# Hero live stack + SPR helpers
# ---------------------------------------------------------------------------

def test_parse_game_state_extracts_hero_stack_and_spr() -> None:
    state = parse_game_state(_snapshot(
        hero_stack=185.0,
        pot_text="Pot: 44 BB",
        pot_attr="44",
    ))
    assert state.hero_stack == 185.0
    assert state.stack_bb == 185.0
    assert state.spr == pytest.approx(185.0 / 44.0)
    assert state.as_dict()["hero_stack"] == 185.0

    # Text-only extraction (selector returns text content, numeric null).
    text_state = parse_game_state(_snapshot(
        hero_stack=None,
        hero_stack_text="185 bb",
        pot_text="Pot: 44 BB",
        pot_attr="44",
    ))
    assert text_state.hero_stack == 185.0
    assert text_state.spr == pytest.approx(185.0 / 44.0)

    # Comma-formatted stack text and string numeric values.
    assert parse_game_state(_snapshot(hero_stack=None, hero_stack_text="1,000 BB")).hero_stack == 1000.0
    assert parse_game_state(_snapshot(hero_stack="187.5")).hero_stack == 187.5

    # Bust / missing / malformed stacks collapse safely to 0 and SPR 0.
    for override in (
        {"hero_stack": 0},
        {"hero_stack": None, "hero_stack_text": "0 BB"},
        {"hero_stack": None, "hero_stack_text": ""},
        {"hero_stack": "garbage"},
        {"hero_stack": float("nan")},
    ):
        zero = parse_game_state(_snapshot(**override))
        assert zero.hero_stack == 0.0
        assert zero.spr == 0.0 and zero.stack_bb == 0.0

@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Call\n138", "call"),
        ("Call138", "call"),
        ("All-In\n293", "raise"),
        ("All-In293", "raise"),
        ("All In", "raise"),
        ("Bet\n20", "raise"),
        ("Raise to\n45", "raise"),
    ],
)
def test_parse_game_state_normalizes_multiline_button_labels(label: str, expected: str) -> None:
    snap = _snapshot(
        buttons={key: _btn(found=False) for key in ("fold", "check", "call", "raise")},
        visible_buttons=[{"text": label, "visible": True, "enabled": True}],
    )
    state = parse_game_state(snap)
    assert state.available_buttons == [expected]
