"""Unit tests for the deterministic decision bridge (bot/decision.py)."""

from __future__ import annotations

import random

import pytest

from bot.decision import (
    DEFAULT_ITERATIONS,
    clamp_raise_amount,
    classify_intent,
    decide,
    raise_amount,
    sizing_fraction,
)
from bot.parser import GameState, street_for_board, turn_fingerprint
from engine.exploits import BOT_TYPES, EXPLOIT_MATRIX, get_exploit

ALL_BUTTONS = ["fold", "check", "call", "raise"]


def make_state(
    hero: list[str],
    board: list[str],
    pot: float,
    to_call: float,
    buttons: list[str],
) -> GameState:
    return GameState(
        hero_cards=list(hero),
        board_cards=list(board),
        pot=float(pot),
        to_call=float(to_call),
        available_buttons=list(buttons),
        turn_indicator_active=True,
        is_hero_turn=True,
        street=street_for_board(board),
        fingerprint=turn_fingerprint(hero, board, pot, to_call),
        issues=[],
    )


# Canonical scenarios (pot/call in bb).  Equity is far from every tier or
# verdict boundary, so actions are stable regardless of the RNG seed.
FLOP = (["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50)          # ~62% -> strong
FLOP_NUTS = (["As", "Ks"], ["Qs", "Js", "2s"], 100, 50)     # flopped ace-high flush -> nutted
TURN_FREE = (["Ah", "Kd"], ["Qs", "Jh", "2c", "9d"], 390, 0)  # ~50% -> medium
RIVER_WEAK_FREE = (["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 250, 0)      # ~11% -> weak
RIVER_WEAK_FACING = (["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 250, 300)  # -EV Fold
# ~11% vs ~8.7% -> +EV Call; <10 bb and <40% pot so tight-bot stack-off caps allow it.
RIVER_WEAK_SMALL_BET = (["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 20, 2)
PREFLOP_AA = (["As", "Ad"], [], 30, 0)


def decide_fixed(hero, board, pot, to_call, buttons, *, bot="calling_station", seed=7, **kw):
    state = make_state(hero, board, pot, to_call, buttons)
    return decide(state, bot_type=bot, opponents=kw.pop("opponents", 1), iterations=kw.pop("iterations", 4000), rng=random.Random(seed), **kw)


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("action", "bluff", "expected"),
    [
        ("Value Bet 50%–60% Pot", "Zero", "raise"),
        ("Value Bet 65%–75% Pot", "Zero", "raise"),
        ("Thin Value Bet 33%–45% Pot", "Zero", "raise"),
        ("Overbet Value 100%–125% Pot", "Zero", "raise"),
        ("Open-Raise / Iso-Raise for Value", "Zero", "raise"),
        ("Open-Raise Big for Value", "Zero", "raise"),
        ("Raise for Value; Call 3-Bets Light", "Low (~15%)", "raise"),
        ("Open-Raise / 3-Bet for Value", "Low (~15%)", "raise"),
        ("Steal Open-Raise (Fold to 3-Bet)", "High (~50%)", "raise"),
        ("Stab 33%–50% Pot When Checked To", "High (~60% when checked to)", "raise"),
        ("Bet 50%–60% Pot; Fold to Check-Raise", "Zero", "raise"),
        ("Check-Fold (No Bluffs)", "Zero", "check"),
        ("Check-Fold to Any Bet or Raise", "Zero", "check"),
        ("Check Back (Showdown Value)", "Zero", "check"),
        ("Check Back / Fold to Any Bet", "Zero", "check"),
        ("Check-Call / Value-Raise", "Low (~10%)", "check"),
        ("Check-Call Lighter (Bluff-Catch)", "Zero", "check"),
        ("Check-Raise for Value (Trap)", "Zero", "check"),
        ("Check to Induce Bluff, Then Raise", "Zero", "check"),
        ("Slow-Play: Check-Call to Trap", "Zero", "check"),
        ("Give Up / Fold to Any Bet", "Zero", "fold"),
        ("Fold", "Zero", "fold"),
        ("Fold to Big Pressure; Call Cheap in Position", "Zero", "fold"),
        ("Fold to Bets; Stab Capped Check-Backs", "Low (~20%)", "fold"),
        ("Call Cheap / Overlimp", "Zero", "call"),
        ("Call One Bet / Probe Check-Backs", "Low (~15%)", "call"),
        ("Call / Limp-Trap to Induce Bluffs", "Zero", "call"),
        ("Limp-Trap / Flat then 3-Bet", "Zero", "call"),
        # zero-bluff archetype: a bluff-type raise is never allowed
        ("Stab 40%–50% Pot When Checked To", "Zero", "check"),
        ("Steal Open-Raise (Fold to 3-Bet)", "Zero", "check"),
        ("", "", "check"),
        ("Unknown wording", "", "check"),
    ],
)
def test_classify_intent(action: str, bluff: str, expected: str) -> None:
    assert classify_intent(action, bluff) == expected


def test_classify_intent_defined_for_every_playbook_cell() -> None:
    for bot in BOT_TYPES:
        for street in EXPLOIT_MATRIX[bot]:
            for tier, cell in EXPLOIT_MATRIX[bot][street].items():
                intent = classify_intent(cell["action"], cell["bluff_frequency"])
                assert intent in ("raise", "call", "check", "fold"), (bot, street, tier)
                # Zero-bluff cells never raise as a bluff (no stab / steal / bluff lines).
                if "zero" in cell["bluff_frequency"].lower() and intent == "raise":
                    text = cell["action"].lower()
                    assert "stab" not in text and "steal" not in text and "bluff" not in text, (bot, street, tier, cell["action"])


# ---------------------------------------------------------------------------
# Raise sizing
# ---------------------------------------------------------------------------

def test_sizing_fraction_uses_range_midpoint_and_label_fallback() -> None:
    assert sizing_fraction({"action": "Value Bet 50%–60% Pot", "sizing": "Medium"}) == 0.55
    assert sizing_fraction({"action": "Value Bet 65%–75% Pot", "sizing": "Large"}) == 0.70
    assert sizing_fraction({"action": "Thin Value Bet 33%–45% Pot", "sizing": "Small"}) == 0.39
    assert sizing_fraction({"action": "Overbet Value 100%–125% Pot", "sizing": "Overbet"}) == 1.125
    # no explicit percentage -> sizing label
    assert sizing_fraction({"action": "Open-Raise Big for Value", "sizing": "Large"}) == 0.75
    assert sizing_fraction({"action": "Open-Raise for Value", "sizing": "Small"}) == 0.35
    assert sizing_fraction({"action": "Raise for Value", "sizing": "Medium"}) == 0.55
    assert sizing_fraction({"action": "Raise for Value", "sizing": "Overbet"}) == 1.10
    assert sizing_fraction({"action": "Raise for Value", "sizing": "None"}) == 0.50
    assert sizing_fraction({}) == 0.50


@pytest.mark.parametrize(
    ("raw", "pot", "to_call", "expected"),
    [
        (55.0, 100, 50, 55.0),
        (0.2, 100, 0, 1.0),        # lower bound: at least 1 bb
        (0.1, 0.2, 0, 1.0),        # micro pot -> still at least 1 bb
        (500.0, 100, 0, 150.0),    # upper bound: 1.5x pot
        (55.0, 100, 200, 200.0),   # a raise must at least match the call
        (500.0, 100, 300, 300.0),  # call amount dominates the pot cap
        (55.0, 0, 0, 1.0),
        (-5.0, 100, 0, 1.0),
        (112.5, 100, 0, 112.5),
    ],
)
def test_clamp_raise_amount(raw: float, pot: float, to_call: float, expected: float) -> None:
    assert clamp_raise_amount(raw, pot, to_call) == expected


def test_raise_amount_reports_clamping() -> None:
    assert raise_amount(100, 50, {"action": "Value Bet 50%–60% Pot", "sizing": "Medium"}) == (55.0, 0.55, False)
    assert raise_amount(100, 50, {"action": "Overbet Value 100%–125% Pot", "sizing": "Overbet"}) == (112.5, 1.125, False)
    assert raise_amount(1000, 0, {"action": "X", "sizing": "Overbet"}) == (1100.0, 1.10, False)
    amount, fraction, clamped = raise_amount(0.2, 0, {"action": "Thin Value Bet 33%–45% Pot", "sizing": "Small"})
    assert (amount, fraction, clamped) == (1.0, 0.39, True)


# ---------------------------------------------------------------------------
# Core mapping rules
# ---------------------------------------------------------------------------

def test_value_bet_maps_to_raise_with_pot_percentage_amount() -> None:
    d = decide_fixed(*FLOP, ALL_BUTTONS, bot="calling_station")
    assert d["street"] == "Flop" and d["tier"] == "strong"
    assert d["exploit"] == EXPLOIT_MATRIX["calling_station"]["Flop"]["strong"]
    assert d["exploit"]["action"] == "Value Bet 50%–60% Pot"
    assert d["verdict"] == "+EV Call"
    assert d["action"] == "raise" and d["amount"] == 55.0
    assert d["sizing_fraction"] == 0.55
    assert d["bot_type"] == "calling_station" and d["intent"] == "raise"
    assert d["notes"] == []
    assert d["reasoning"] == d["exploit"]["reasoning"]


def test_turn_thin_value_and_preflop_open_raise_sizing() -> None:
    turn = decide_fixed(*TURN_FREE, ["fold", "check", "raise"], bot="calling_station")
    assert turn["verdict"].startswith("Free Check") and turn["tier"] == "medium"
    assert turn["action"] == "raise" and turn["amount"] == 152.1  # 390 * 0.39

    pre = decide_fixed(*PREFLOP_AA, ["fold", "check", "raise"], bot="calling_station")
    assert pre["street"] == "Preflop" and pre["tier"] == "nutted"
    assert pre["action"] == "raise" and pre["amount"] == 22.5  # 30 * 0.75 (Large label)


def test_spec_example_cell_calling_station_flop_nutted() -> None:
    d = decide_fixed(*FLOP_NUTS, ALL_BUTTONS, bot="calling_station")
    assert d["tier"] == "nutted" and d["equity_pct"] >= 75.0
    assert d["exploit"]["action"] == "Value Bet 65%–75% Pot"
    assert d["exploit"]["sizing"] == "Large"
    assert d["exploit"]["bluff_frequency"] == "Zero"
    assert d["exploit"]["reasoning"] == (
        "Calling stations over-call with weak pairs and draws; maximize value and never bluff."
    )
    assert d["action"] == "raise" and d["amount"] == 70.0  # 100 * 0.70


def test_calling_station_never_bluffs_across_streets_and_seeds() -> None:
    spots = [
        (["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50),
        (FLOP_NUTS[0], FLOP_NUTS[1], 100, 50),
        (["9h", "8h"], ["Ks", "Qd", "2c"], 100, 50),
        (["Ah", "Kd"], ["Qs", "Jh", "2c", "9d"], 390, 0),
        (["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 250, 0),
        (["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 250, 300),
        (["As", "Ad"], [], 30, 0),
        (["7h", "2s"], [], 30, 45),
    ]
    value_words = ("value",)
    for hero, board, pot, to_call in spots:
        for seed in range(6):
            for buttons in (ALL_BUTTONS, ["fold", "call", "raise"], ["fold", "check", "raise"]):
                d = decide_fixed(hero, board, pot, to_call, buttons, bot="calling_station", seed=seed, iterations=800)
                assert d["exploit"]["bluff_frequency"] == "Zero"
                if d["action"] == "raise":
                    assert any(w in d["exploit"]["action"].lower() for w in value_words), d["exploit"]["action"]
                    assert d["exploit"]["action"].lower().startswith(("value", "thin value", "overbet value", "open-raise"))
                if d["action"] == "fold":
                    assert to_call > 0


def test_never_folds_when_check_is_free() -> None:
    # Weak hand, checked to, fold + check available -> check
    d = decide_fixed(*RIVER_WEAK_FREE, ["fold", "check", "raise"], bot="calling_station")
    assert d["intent"] == "fold" and d["action"] == "check"
    assert any("free check" in n for n in d["notes"])
    # Weak hand, checked to, only a Fold button exists -> refuse to act
    d = decide_fixed(*RIVER_WEAK_FREE, ["fold"], bot="calling_station")
    assert d["action"] == "none"
    assert any("refusing to fold" in n for n in d["notes"])
    # Works for every archetype and many seeds
    for bot in BOT_TYPES:
        for seed in range(4):
            d = decide_fixed(*RIVER_WEAK_FREE, ["fold", "check"], bot=bot, seed=seed, iterations=1200)
            assert d["action"] == "check", (bot, seed, d["action"], d["exploit"]["action"])
            assert d["to_call"] == 0.0


def test_stray_check_button_is_ignored_when_facing_a_bet() -> None:
    # Even if the DOM exposes both Check and Call while to_call > 0, the bot
    # must never "check" into a bet; LAG's check-call line becomes a call.
    d = decide_fixed(*FLOP, ALL_BUTTONS, bot="lag")
    assert d["to_call"] == 50.0 and d["action"] == "call"
    # Calling station raise intent with every button present still raises.
    d = decide_fixed(*FLOP, ALL_BUTTONS, bot="calling_station")
    assert d["action"] == "raise"


def test_minus_ev_fold_folds_when_facing_a_bet_for_every_archetype() -> None:
    for bot in BOT_TYPES:
        d = decide_fixed(*RIVER_WEAK_FACING, ALL_BUTTONS, bot=bot, seed=3)
        assert d["verdict"] == "-EV Fold" and d["verdict_tone"] == "minus_ev", (bot, d["verdict"])
        assert d["to_call"] > 0 and d["action"] == "fold", (bot, d["action"], d["exploit"]["action"])


def test_call_and_check_lines() -> None:
    # LAG flop strong = "Check-Call / Value-Raise": facing a bet -> call, checked to -> check
    facing = decide_fixed(*FLOP, ALL_BUTTONS, bot="lag")
    assert facing["exploit"]["action"] == "Check-Call / Value-Raise"
    assert facing["action"] == "call"
    checked_to = decide_fixed(FLOP[0], FLOP[1], 100, 0, ALL_BUTTONS, bot="lag")
    assert checked_to["action"] == "check"

    # Calling station turn medium facing a bet (check unavailable) -> call if not -EV
    turn_call = decide_fixed(*TURN_FREE, ["fold", "call"], bot="calling_station")
    assert turn_call["action"] == "call"

    # Nit river weak, checked to: "Stab 33%–50% Pot When Checked To" (a sanctioned bluff stab)
    stab = decide_fixed(*RIVER_WEAK_FREE, ALL_BUTTONS, bot="nit")
    assert stab["exploit"]["action"] == "Stab 33%–50% Pot When Checked To"
    assert stab["action"] == "raise" and stab["amount"] == 103.8  # 250 * 0.415


def test_stab_only_fires_when_checked_to() -> None:
    # Nit river weak facing a tiny bet: no longer a stab; +EV call by verdict -> call
    d = decide_fixed(*RIVER_WEAK_SMALL_BET, ALL_BUTTONS, bot="nit")
    assert d["verdict"] in ("+EV Call", "Marginal Call")
    assert d["exploit"]["action"] == "Stab 33%–50% Pot When Checked To"
    assert d["intent"] == "call" and d["action"] == "call"
    assert any("only applies when checked to" in n for n in d["notes"])


# ---------------------------------------------------------------------------
# Button availability + fallbacks
# ---------------------------------------------------------------------------

def test_raise_falls_back_raise_to_call_to_check_but_never_folds() -> None:
    # raise missing -> call
    d = decide_fixed(*FLOP, ["fold", "call"], bot="calling_station")
    assert d["intent"] == "raise" and d["action"] == "call" and d["amount"] is None
    assert any("raise button unavailable" in n for n in d["notes"])
    # raise + call missing, checked to -> check
    d = decide_fixed(*TURN_FREE, ["fold", "check"], bot="calling_station")
    assert d["intent"] == "raise" and d["action"] == "check" and d["amount"] is None
    # raise + call + check missing, facing a bet -> safe no-op, never fold
    d = decide_fixed(*FLOP, ["fold"], bot="calling_station")
    assert d["intent"] == "raise" and d["action"] == "none" and d["amount"] is None
    assert any("no safe action available" in n for n in d["notes"])
    # nothing available -> none
    d = decide_fixed(*FLOP, [], bot="calling_station")
    assert d["action"] == "none" and d["amount"] is None
    # call/check intent without a call button, facing a bet -> safe no-op
    d = decide_fixed(*FLOP, ["fold", "raise"], bot="lag")
    assert d["intent"] == "check" and d["action"] == "none"


def test_chosen_action_is_always_available() -> None:
    spots = [FLOP, FLOP_NUTS, TURN_FREE, RIVER_WEAK_FREE, RIVER_WEAK_FACING, PREFLOP_AA]
    button_sets = [ALL_BUTTONS, ["fold", "call"], ["fold", "check"], ["fold"], [], ["call", "raise"], ["fold", "check", "raise"], ["check"]]
    for bot in BOT_TYPES:
        for hero, board, pot, to_call in spots:
            for buttons in button_sets:
                d = decide_fixed(hero, board, pot, to_call, buttons, bot=bot, seed=11, iterations=600)
                assert d["action"] in buttons + ["none"], (bot, buttons, d["action"])
                if d["action"] == "raise":
                    assert "raise" in buttons and d["amount"] is not None
                    low = max(1.0, to_call)
                    high = max(low, pot * 1.5)
                    assert low <= d["amount"] <= high
                else:
                    assert d["amount"] is None
                if d["action"] == "fold":
                    assert to_call > 0, (bot, buttons, d["exploit"]["action"])
                if to_call == 0 and "check" in buttons:
                    assert d["action"] != "fold"


# ---------------------------------------------------------------------------
# Determinism, input forms, validation
# ---------------------------------------------------------------------------

def test_decide_is_deterministic_for_a_seed_and_accepts_dict_state() -> None:
    state = make_state(*FLOP, ALL_BUTTONS)
    a = decide(state, bot_type="calling_station", iterations=4000, rng=random.Random(123))
    b = decide(state.as_dict(), bot_type="calling_station", iterations=4000, rng=random.Random(123))
    assert a == b
    assert a["fingerprint"] == state.fingerprint
    assert a["iterations"] == 4000

    # a raw dict without fingerprint still gets one
    raw = {"hero_cards": FLOP[0], "board_cards": FLOP[1], "pot": 100, "to_call": 50, "available_buttons": ALL_BUTTONS}
    c = decide(raw, bot_type="calling_station", iterations=4000, rng=random.Random(123))
    assert c["action"] == "raise" and c["fingerprint"]


def test_bot_type_changes_the_playbook_and_action() -> None:
    # Small flop bet (20 bb <= 35 bb) so the tight-bot stack-off cap does not
    # turn the TAG value raise into a fold/call.
    flop = (FLOP[0], FLOP[1], FLOP[2], 20)
    cs = decide_fixed(*flop, ALL_BUTTONS, bot="calling_station")
    lag = decide_fixed(*flop, ALL_BUTTONS, bot="lag")
    assert cs["action"] == "raise" and lag["action"] == "call"
    assert cs["exploit"] != lag["exploit"]
    zig = decide_fixed(*flop, ALL_BUTTONS, bot="tag")
    assert zig["exploit"] == get_exploit("tag", "Flop", zig["equity_pct"]) and zig["tier"] == "strong"
    assert zig["exploit"]["action"] == "Value Bet 50%–65% Pot"
    assert zig["action"] == "raise" and zig["amount"] == 57.5  # 100 * 0.575


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"bot_type": "maniac"}, "Unknown bot_type"),
        ({"hero_cards": ["Ah"]}, "exactly 2"),
        ({"hero_cards": ["Ah", "Kd", "Qc"]}, "exactly 2"),
        ({"board_cards": ["Qs", "Jh"]}, "0, 3, 4 or 5"),
        ({"board_cards": ["Qs", "Jh", "2c", "9d", "4c", "7s"]}, "0, 3, 4 or 5"),
        ({"hero_cards": ["Ah", "Kd"], "board_cards": ["Qs", "Jh", "Ah"]}, "duplicate"),
        ({"opponents": 0}, "opponents"),
        ({"opponents": 9}, "opponents"),
        ({"iterations": 0}, "iterations"),
    ],
)
def test_decide_rejects_invalid_input(kwargs: dict, message: str) -> None:
    payload = {
        "hero_cards": ["Ah", "Kd"],
        "board_cards": ["Qs", "Jh", "2c"],
        "pot": 100,
        "to_call": 50,
        "available_buttons": ALL_BUTTONS,
    }
    payload.update(kwargs)
    bot_type = payload.pop("bot_type", "calling_station")
    opponents = payload.pop("opponents", 1)
    iterations = payload.pop("iterations", DEFAULT_ITERATIONS)
    with pytest.raises(ValueError, match=message):
        decide(payload, bot_type=bot_type, opponents=opponents, iterations=iterations, rng=random.Random(1))


def test_default_iterations_constant_is_2500() -> None:
    assert DEFAULT_ITERATIONS == 2500


# ---------------------------------------------------------------------------
# Live leak fixes: preflop ranges, turn/river penalties, stack & SPR
# ---------------------------------------------------------------------------

def _state_with_stack(
    hero: list[str],
    board: list[str],
    pot: float,
    to_call: float,
    buttons: list[str],
    hero_stack: float,
):
    return GameState(
        hero_cards=list(hero),
        board_cards=list(board),
        pot=float(pot),
        to_call=float(to_call),
        available_buttons=list(buttons),
        turn_indicator_active=True,
        is_hero_turn=True,
        street=street_for_board(board),
        fingerprint=turn_fingerprint(hero, board, pot, to_call),
        issues=[],
        hero_stack=float(hero_stack),
    )


@pytest.mark.parametrize(
    "hero",
    [
        ["Js", "5d"],  # J5o
        ["Qs", "6d"],  # Q6o
        ["9s", "5d"],  # 95o
        ["8s", "2d"],  # 82o
        ["7s", "3d"],  # 73o
        ["Ks", "3d"],  # K3o
        ["4s", "5d"],  # 45o
    ],
)
def test_preflop_weak_offsuit_trash_folds_instead_of_limping(hero: list[str]) -> None:
    d = decide_fixed(hero, [], 4, 1, ALL_BUTTONS, bot="calling_station")
    assert d["action"] == "fold", (hero, d["action"], d["exploit"]["action"], d["notes"])
    assert any("trash" in n for n in d["notes"])


@pytest.mark.parametrize(
    "hero",
    [["9h", "9d"], ["8d", "8c"], ["Ad", "Jc"], ["Kh", "Qs"]],
)
def test_preflop_open_raise_hands_raise_two_and_half_to_three_bb(hero: list[str]) -> None:
    state = GameState(
        hero_cards=list(hero), board_cards=[], pot=4.0, to_call=2.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="preflop-open", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["action"] == "raise", (hero, d)
    assert 2.5 <= d["amount"] / 2.0 <= 3.0, (hero, d["amount"])
    assert d["to_call_bb"] == pytest.approx(1.0)
    assert any("open-raise" in n for n in d["notes"])


@pytest.mark.parametrize("hero", [["Qs", "6d"], ["Ts", "5h"]])
def test_preflop_trash_still_folds_in_six_max_unopened_pot(hero: list[str]) -> None:
    state = GameState(
        hero_cards=list(hero), board_cards=[], pot=4.0, to_call=2.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="preflop-trash", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["action"] == "fold", (hero, d["action"], d["notes"])
    assert any("trash" in n for n in d["notes"])


@pytest.mark.parametrize(
    "hero",
    [["2h", "2s"], ["5h", "5s"], ["As", "5s"], ["Ts", "9s"], ["8d", "7d"]],
)
def test_preflop_playable_hands_do_not_fold_on_raw_multiway_equity(hero: list[str]) -> None:
    state = GameState(
        hero_cards=list(hero), board_cards=[], pot=4.0, to_call=2.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="preflop-playable", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["action"] != "fold", (hero, d["action"], d["notes"])


def test_preflop_big_blind_threads_into_raise_defense_thresholds() -> None:
    # 12 chips is a 6 bb raise at $1/$2 (+10%) but a 12 bb 3-bet at $1/$1 (+18%).
    state_bb2 = GameState(
        hero_cards=["As", "5d"], board_cards=[], pot=20.0, to_call=12.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="bb2", hero_stack=200.0, big_blind=2.0,
    )
    d2 = decide(
        state_bb2, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d2["to_call_bb"] == pytest.approx(6.0)
    assert any("preflop raise range-tightness penalty +10%" in n for n in d2["notes"])
    assert d2["action"] == "fold"  # weak offsuit ace vs a raise

    state_bb1 = GameState(
        hero_cards=["As", "5d"], board_cards=[], pot=20.0, to_call=12.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="bb1", hero_stack=200.0, big_blind=1.0,
    )
    d1 = decide(
        state_bb1, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d1["to_call_bb"] == pytest.approx(12.0)
    assert any("preflop 3-bet/all-in range-tightness penalty +18%" in n for n in d1["notes"])


def test_preflop_raise_and_3bet_tighten_required_equity() -> None:
    # A genuinely strong hand continues versus a raise, but pays +10% req.
    vs_raise = decide_fixed(["As", "Qs"], [], 30, 6, ALL_BUTTONS, bot="calling_station")
    assert vs_raise["required_equity_penalty_pct"] == 10.0
    assert vs_raise["required_equity_pct"] == pytest.approx(
        vs_raise["base_required_equity_pct"] + 10.0
    )
    assert vs_raise["action"] != "fold"
    assert any("preflop raise range-tightness penalty +10%" in n for n in vs_raise["notes"])

    # Facing a 3-bet / all-in the penalty is +18%; AA still continues.
    vs_3bet = decide_fixed(["As", "Ad"], [], 60, 15, ALL_BUTTONS, bot="calling_station")
    assert vs_3bet["required_equity_penalty_pct"] == 18.0
    assert vs_3bet["required_equity_pct"] == pytest.approx(
        vs_3bet["base_required_equity_pct"] + 18.0
    )
    assert vs_3bet["action"] != "fold"
    assert any("preflop 3-bet/all-in range-tightness penalty +18%" in n for n in vs_3bet["notes"])


def test_preflop_3bet_penalty_scales_by_archetype() -> None:
    # TdQd facing a 3-bet in a multiway pot sits between the +8% and +18%
    # thresholds: defends vs LAG, folds vs calling stations / trappers.
    def facing_3bet(bot: str) -> dict:
        state = GameState(
            hero_cards=["Td", "Qd"], board_cards=[], pot=60.0, to_call=15.0,
            available_buttons=list(ALL_BUTTONS), turn_indicator_active=True,
            is_hero_turn=True, street="Preflop", fingerprint="3bet",
            hero_stack=200.0, big_blind=1.0,
        )
        return decide(
            state, bot_type=bot, opponents=3, iterations=5000, rng=random.Random(7),
        )

    lag = facing_3bet("lag")
    station = facing_3bet("calling_station")
    trapper = facing_3bet("trapper")
    tag = facing_3bet("tag")
    nit = facing_3bet("nit")

    assert lag["required_equity_penalty_pct"] == 8.0
    assert lag["action"] != "fold"
    assert any("+8%" in n and "archetype: lag" in n for n in lag["notes"])

    assert station["required_equity_penalty_pct"] == 18.0
    assert station["action"] == "fold"
    assert any("+18%" in n and "archetype: calling_station" in n for n in station["notes"])

    assert trapper["required_equity_penalty_pct"] == 18.0
    assert trapper["action"] == "fold"
    assert any("+18%" in n and "archetype: trapper" in n for n in trapper["notes"])

    assert tag["required_equity_penalty_pct"] == 12.0
    assert any("+12%" in n and "archetype: tag" in n for n in tag["notes"])
    assert nit["required_equity_penalty_pct"] == 18.0
    assert any("+18%" in n and "archetype: nit" in n for n in nit["notes"])


@pytest.mark.parametrize("hero", [["Qs", "6d"], ["Qs", "4d"], ["5s", "4s"]])
def test_deep_preflop_call_offs_with_trash_or_54s_fold(hero: list[str]) -> None:
    d = decide_fixed(hero, [], 60, 60, ALL_BUTTONS, bot="calling_station")
    assert d["action"] == "fold", (hero, d["action"], d["notes"])
    assert any("50-180 bb call-off" in n for n in d["notes"])


def test_turn_and_river_large_bet_adds_polarized_range_penalty() -> None:
    # River bet of 150 into 250 = 60% pot -> +12% required equity.
    d = decide_fixed(
        ["Qd", "7c"], ["Qs", "Jh", "2c", "9d", "4c"], 250, 150, ALL_BUTTONS,
        bot="calling_station",
    )
    assert d["required_equity_penalty_pct"] == 12.0
    assert d["required_equity_pct"] == pytest.approx(d["base_required_equity_pct"] + 12.0)
    assert any("polarized-range penalty +12%" in n for n in d["notes"])

    # Small river bet (<60% pot) gets no large-bet penalty.
    small = decide_fixed(
        ["Qd", "7c"], ["Qs", "Jh", "2c", "9d", "4c"], 250, 50, ALL_BUTTONS,
        bot="calling_station",
    )
    assert small["required_equity_penalty_pct"] == 0.0

    # Turn all-in also triggers the turn/river penalty even if tiny relative to pot.
    turn_allin = decide_fixed(
        ["Qd", "7c"], ["Qs", "Jh", "2c", "9d"], 250, 500, ALL_BUTTONS,
        bot="calling_station",
    )
    assert turn_allin["required_equity_penalty_pct"] >= 12.0


def test_short_stack_preflop_push_fold_and_postflop_commit() -> None:
    # <=20 bb strong hand: shove all-in instead of min-raise/limp.
    shove = decide(
        _state_with_stack(["As", "Ad"], [], 3, 1, ALL_BUTTONS, 15.0),
        bot_type="calling_station", iterations=2500, rng=random.Random(7),
    )
    assert shove["action"] == "raise" and shove["amount"] == 15.0
    assert shove["stack_bb"] == 15.0
    assert any("short-stack preflop push/fold" in n for n in shove["notes"])

    # Short-stack junk folds preflop.
    junk = decide(
        _state_with_stack(["7h", "2s"], [], 3, 1, ALL_BUTTONS, 15.0),
        bot_type="calling_station", iterations=2500, rng=random.Random(7),
    )
    assert junk["action"] == "fold"
    assert any("short-stack preflop push/fold" in n for n in junk["notes"])

    # SPR <= 2 postflop with true two pair+/overpair: commit cleanly (all-in shove).
    commit = decide(
        _state_with_stack(["Qd", "Jc"], ["Qs", "Jh", "2c"], 10, 0, ["check", "raise"], 20.0),
        bot_type="calling_station", iterations=2500, rng=random.Random(7),
    )
    assert commit["spr"] == 2.0
    assert commit["action"] == "raise" and commit["amount"] == 20.0
    assert any("short-stack postflop commit" in n for n in commit["notes"])


def test_deep_stack_tightens_one_pair_stack_off_thresholds() -> None:
    d = decide(
        _state_with_stack(["Qd", "7c"], ["Qs", "Jh", "2c"], 20, 15, ALL_BUTTONS, 200.0),
        bot_type="calling_station", iterations=2500, rng=random.Random(7),
    )
    assert d["spr"] == 10.0 and d["stack_bb"] == 200.0
    assert d["required_equity_penalty_pct"] >= 8.0
    assert any("deep stack" in n and "one-pair" in n for n in d["notes"])
    assert d["action"] != "raise"


def test_clamp_raise_amount_converts_big_blind_once_to_chips() -> None:
    # On a $1/$2 table a 1 bb min-raise is 2 chips, not 1 chip.
    assert clamp_raise_amount(0.2, 100, 0, big_blind=2.0) == 2.0
    # The 4 bb left-behind threshold is 8 chips (not 4 chips): 7 chips left
    # behind shoves, 9 chips left behind keeps the raise.
    assert clamp_raise_amount(22, 100, 0, hero_stack=30, big_blind=2.0) == 30.0
    assert clamp_raise_amount(21, 100, 0, hero_stack=30, big_blind=2.0) == 21.0


def test_preflop_open_raise_chip_units_at_two_chip_big_blind(monkeypatch) -> None:
    # A 3.5 bb open-raise on a $1/$2 table is 7.0 chips; converting BB once
    # must never yield 14.0 chips (double multiply) or 15 bb.
    import bot.decision as decision_mod

    monkeypatch.setattr(decision_mod, "PREFLOP_OPEN_RAISE_DEFAULT_BB", 3.5)
    state = GameState(
        hero_cards=["9h", "9d"], board_cards=[], pot=4.0, to_call=2.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="open-raise-3.5bb", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["action"] == "raise", d
    assert d["amount"] == pytest.approx(7.0)
    assert d["amount_bb"] == pytest.approx(3.5)
    assert d["amount"] != 14.0
    assert any("open-raise sized to 7.0 chips (3.5 bb)" in n for n in d["notes"])


def test_raise_sizes_clamp_to_hero_stack_and_shove_near_all_in() -> None:
    assert clamp_raise_amount(100, 100, 0, hero_stack=150) == 100.0
    assert clamp_raise_amount(120, 100, 0, hero_stack=150) == 150.0  # >=75% stack -> shove
    assert clamp_raise_amount(200, 100, 0, hero_stack=150) == 150.0
    assert clamp_raise_amount(74, 100, 0, hero_stack=100) == 74.0
    assert clamp_raise_amount(75, 100, 0, hero_stack=100) == 100.0
    # Even below 75%, never leave 1-4 bb behind.
    assert clamp_raise_amount(6.5, 100, 0, hero_stack=10) == 10.0

    # Full decision on a 20 bb stack with a huge pot: intended 55 bb value
    # bet is clamped and rounded up to a clean all-in shove.
    d = decide(
        _state_with_stack(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 0, ["check", "raise"], 20.0),
        bot_type="calling_station", iterations=2500, rng=random.Random(7),
    )
    assert d["action"] == "raise" and d["amount"] == 20.0
    assert any("all-in shove" in n for n in d["notes"])


def test_a5s_call_intent_missing_call_button_returns_wait_not_fold() -> None:
    # Playable suited ace in an unopened/limped pot: call button temporarily
    # unavailable must yield a safe no-op (wait/re-poll), never fold.
    state = GameState(
        hero_cards=["As", "5s"], board_cards=[], pot=6.0, to_call=2.0,
        available_buttons=["fold", "raise"], turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="a5s-missing-call", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["intent"] == "call"
    assert d["action"] == "none", (d["action"], d["notes"])
    assert d["action"] != "fold"
    assert any("no safe action available for intent 'call'" in n for n in d["notes"])


def test_qjs_plus_ev_preflop_does_not_fold_in_weak_bucket() -> None:
    # Raw multiway equity is in the <35% Weak bucket, but the call is +EV;
    # QJs must stay in rather than folding off the raw-equity bucket.
    state = GameState(
        hero_cards=["Qs", "Js"], board_cards=[], pot=24.0, to_call=4.0,
        available_buttons=list(ALL_BUTTONS), turn_indicator_active=True, is_hero_turn=True,
        street="Preflop", fingerprint="qjs-plus-ev", hero_stack=200.0, big_blind=2.0,
    )
    d = decide(
        state, bot_type="calling_station", opponents=5, iterations=2500, rng=random.Random(7),
    )
    assert d["verdict"] == "+EV Call" and d["ev_bb"] > 0
    assert d["tier"] == "weak"
    assert d["action"] != "fold", (d["action"], d["notes"])
    assert d["action"] == "call" and d["intent"] == "call"
    assert any("+EV call" in n for n in d["notes"])


# ---------------------------------------------------------------------------
# Zero-punt / max-winrate guardrails (live bust-out hands)
# ---------------------------------------------------------------------------

def _tight_state(hero, board, pot, to_call, hero_stack=200.0, buttons=ALL_BUTTONS):
    return _state_with_stack(hero, board, pot, to_call, list(buttons), hero_stack)


def test_preflop_4bet_lock_nonpremium_77_vs_tag_three_bet_never_raises() -> None:
    state = _tight_state(["7h", "7d"], [], 40.0, 12.0)
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["to_call_bb"] == pytest.approx(12.0)
    assert d["action"] != "raise", (d["action"], d["notes"])
    assert d["action"] in ("call", "fold")
    assert any(
        "preflop 4-bet lock: non-premium 77 capped at call/fold vs 3-bet" in n
        for n in d["notes"]
    ), d["notes"]


def test_preflop_4bet_lock_allows_premiums_and_jj_vs_lag() -> None:
    aa = decide(
        _tight_state(["As", "Ad"], [], 40.0, 12.0),
        bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert aa["action"] == "raise", (aa["action"], aa["notes"])
    # JJ is a premium strictly versus LAG, not versus TAG.
    jj_lag = decide(
        _tight_state(["Js", "Jd"], [], 40.0, 12.0),
        bot_type="lag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    jj_tag = decide(
        _tight_state(["Js", "Jd"], [], 40.0, 12.0),
        bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert jj_lag["action"] in ("raise", "call") and jj_lag["action"] != "fold"
    if jj_lag["action"] == "raise":
        assert not any("preflop 4-bet lock" in n for n in jj_lag["notes"])
    assert jj_tag["action"] != "raise", (jj_tag["action"], jj_tag["notes"])
    assert any("preflop 4-bet lock" in n for n in jj_tag["notes"])


def test_paired_board_underpair_77_not_two_pair_plus_and_folds_turn_shove() -> None:
    from bot.decision import _made_hand_features

    made = _made_hand_features(["7h", "7d"], ["9c", "4c", "Jd", "4s"])
    assert made["is_two_pair_plus"] is False
    assert made["is_top_pair_plus"] is False
    state = _tight_state(["7h", "7d"], ["9c", "4c", "Jd", "4s"], 50.0, 100.0, hero_stack=100.0)
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["action"] == "fold", (d["action"], d["notes"])
    assert any("one-pair" in n or "stack-off" in n for n in d["notes"]), d["notes"]


def test_tight_bot_flop_raise_one_pair_at_never_reraises() -> None:
    state = _tight_state(["Ad", "Tc"], ["As", "Kd", "8c"], 50.0, 30.0)
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["action"] != "raise", (d["action"], d["notes"])
    assert d["action"] in ("call", "fold")
    assert any("tight-bot one-pair raise cap" in n for n in d["notes"]), d["notes"]


def test_pure_high_card_ajo_folds_to_large_tight_turn_barrel() -> None:
    state = _tight_state(["Jd", "Ah"], ["7d", "8s", "4s", "4h"], 50.0, 30.0)
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["action"] == "fold", (d["action"], d["notes"])
    assert any("pure high card" in n for n in d["notes"]), d["notes"]


def test_river_four_flush_board_t7_folds_to_bet() -> None:
    state = _tight_state(["Tc", "7c"], ["Kd", "4d", "Td", "Ad", "9s"], 100.0, 40.0)
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["action"] == "fold", (d["action"], d["notes"])
    assert any("river 4-flush guard" in n for n in d["notes"]), d["notes"]


def test_river_four_flush_board_checks_back_when_checked_to() -> None:
    state = _tight_state(
        ["Tc", "7c"], ["Kd", "4d", "Td", "Ad", "9s"], 100.0, 0.0,
        buttons=["check", "call", "raise"],
    )
    d = decide(
        state, bot_type="tag", opponents=1, iterations=4000, rng=random.Random(7),
    )
    assert d["action"] in ("check", "call"), (d["action"], d["notes"])
    assert d["action"] != "raise"
    assert any("river 4-flush guard" in n for n in d["notes"]), d["notes"]
