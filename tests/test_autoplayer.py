"""Unit tests for autoplayer helpers (no browser needed)."""

from __future__ import annotations

import io
import random
import threading
import time

import pytest

from bot import autoplayer as autoplayer_mod
from bot.autoplayer import (
    AutoPlayer,
    DEFAULT_MAX_REBUYS,
    HudPrinter,
    HumanPointer,
    REBUY_COOLDOWN_S,
    REBUY_DELAY_RANGE,
    TurnGuard,
    build_parser,
    execute_action,
    execute_rebuy,
    format_amount,
    format_raise_size,
    main,
)
from bot.decision import decide
from bot.parser import GameState, OpponentSeat, street_for_board, turn_fingerprint
from engine.exploits import EXPLOIT_MATRIX
from engine.profiler import BotProfiler

SELECTORS = {
    "btn_fold": "#fold",
    "btn_check": "#check",
    "btn_call": "#call",
    "btn_raise": "#raise",
    "raise_input": "#amount",
    "raise_confirm": "#confirm",
    "next_hand": "#next-hand",
    "btn_see_result": "#see-result",
}
REBUY_SELECTORS = dict(SELECTORS, btn_rebuy="#rebuy", rebuy_confirm="#rebuy-confirm")


# ---------------------------------------------------------------------------
# Fakes for execute_action
# ---------------------------------------------------------------------------

class FakeMouse:
    def __init__(self, on_click=None):
        self.moves: list[tuple] = []
        self.clicks: list[tuple] = []
        self._on_click = on_click

    def move(self, x, y, steps=None):
        self.moves.append((x, y, steps))

    def click(self, x, y):
        self.clicks.append((x, y))
        if self._on_click:
            self._on_click(x, y)


class FakeLocator:
    def __init__(self, name, *, visible=True, enabled=True, box=(10, 20, 100, 40), on_press=None):
        self.name = name
        self.visible = visible
        self.enabled = enabled
        self.box = box
        self.value = ""
        self.typed: list[str] = []
        self.filled: list[str] = []
        self.keys: list[str] = []
        self.scrolled = False
        self.waited: list[dict] = []
        self._on_press = on_press
        self._selected_all = False

    def scroll_into_view_if_needed(self, timeout=None):
        self.scrolled = True

    def bounding_box(self):
        if self.box is None:
            return None
        x, y, w, h = self.box
        return {"x": x, "y": y, "width": w, "height": h}

    def is_visible(self):
        return self.visible

    def is_enabled(self):
        return self.enabled

    def press(self, key):
        self.keys.append(key)
        if self._on_press:
            self._on_press(key)
        if key.lower() in ("control+a", "meta+a"):
            self._selected_all = True
        elif key == "Backspace":
            self.value = "" if self._selected_all else self.value[:-1]
            self._selected_all = False

    def type(self, text, delay=None):
        self.typed.append(text)
        self.value += text

    def fill(self, text):
        self.filled.append(text)
        self.value = text

    def wait_for(self, state=None, timeout=None):
        self.waited.append({"state": state, "timeout": timeout})
        if self._on_press:
            self._on_press("wait")


class FakeLocatorList:
    def __init__(self, items):
        self._items = list(items)

    def count(self):
        return len(self._items)

    def nth(self, i):
        return self._items[i]

    @property
    def first(self):
        if self._items:
            return self._items[0]

        class _Missing:
            def wait_for(self, state=None, timeout=None):
                return None

        return _Missing()


class FakePage:
    def __init__(self, locators=None, on_click=None):
        self._locators = {k: list(v) for k, v in (locators or {}).items()}
        self.mouse = FakeMouse(on_click=on_click)

    def locator(self, selector):
        return FakeLocatorList(self._locators.get(selector, []))


def make_decision(action, amount=None):
    return {"action": action, "amount": amount, "fingerprint": "fp-test"}


# ---------------------------------------------------------------------------
# TurnGuard
# ---------------------------------------------------------------------------

def test_turn_guard_remembers_fingerprints_and_bounds_history() -> None:
    guard = TurnGuard(max_history=3)
    assert "a" not in guard and not guard.seen("a")
    guard.mark("a")
    guard.mark("b")
    guard.mark("a")  # duplicate mark is a no-op
    assert guard.seen("a") and guard.seen("b") and len(guard) == 2
    assert list(guard._order) == ["a", "b"]
    guard.mark("c")
    guard.mark("d")  # evicts "a"
    assert not guard.seen("a") and guard.seen("d") and len(guard) == 3
    guard.clear()
    assert len(guard) == 0 and not guard.seen("d")
    # empty fingerprints are ignored
    guard.mark("")
    assert len(guard) == 0


def test_turn_guard_fingerprint_changes_when_state_changes() -> None:
    guard = TurnGuard()
    fp1 = turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50)
    fp2 = turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50)
    fp3 = turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c", "9d"], 150, 0)
    guard.mark(fp1)
    assert guard.seen(fp2) and not guard.seen(fp3)


# ---------------------------------------------------------------------------
# Formatting + HUD
# ---------------------------------------------------------------------------

def test_format_amount() -> None:
    assert format_amount(55.0) == "55"
    assert format_amount(152.1) == "152.1"
    assert format_amount(687.775) == "687.8"
    assert format_amount(0.5) == "0.5"
    assert format_amount(200) == "200"
    assert format_raise_size(7.0, 2.0) == "7.0 chips (3.5 bb)"


def _flop_state() -> GameState:
    return GameState(
        hero_cards=["Ah", "Kd"], board_cards=["Qs", "Jh", "2c"], pot=100.0, to_call=50.0,
        available_buttons=["fold", "call", "raise"], turn_indicator_active=True, is_hero_turn=True,
        street=street_for_board(["Qs", "Jh", "2c"]),
        fingerprint=turn_fingerprint(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50),
    )


def _river_state() -> GameState:
    return GameState(
        hero_cards=["7c", "2d"], board_cards=["As", "Ks", "Qh", "9d", "4c"], pot=250.0, to_call=300.0,
        available_buttons=["fold", "call", "raise"], turn_indicator_active=True, is_hero_turn=True,
        street="River", fingerprint=turn_fingerprint(["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"], 250, 300),
    )


def test_hud_printer_dry_run_lines_are_exact() -> None:
    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    state = _flop_state()
    dec = decide(state, bot_type="calling_station", iterations=2500, rng=random.Random(7))
    printer.hud(state, dec, live=False)
    lines = stream.getvalue().splitlines()
    assert lines[0] == (
        f"[FLOP] Hero: Ah Kd | Board: Qs Jh 2c | Stack: — | SPR: — | "
        f"Eq: {dec['equity_pct']:.1f}% vs Req: {dec['required_equity_pct']:.1f}% | "
        "Action: RAISE 55.0 chips (55.0 bb) (DRY-RUN)"
    )
    assert lines[0].startswith(
        "[FLOP] Hero: Ah Kd | Board: Qs Jh 2c | Stack: — | SPR: — | "
        "Eq: 63.3% vs Req: 33.3% | Action: RAISE 55.0 chips (55.0 bb) (DRY-RUN)"
    )
    assert lines[1].strip() == f"vs Calling Station · Strong · 55–74% | EV +{dec['ev_bb']:.2f} bb | +EV Call"
    assert lines[2].strip() == "Playbook: Value Bet 50%–60% Pot [Medium, 55% pot; bluff: Zero]"
    assert lines[3].strip() == "Why: " + dec["reasoning"]
    assert "\033[" not in stream.getvalue()

    # LIVE mode + other actions (fold / none) render correctly
    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    fold_dec = decide(_river_state(), bot_type="calling_station", iterations=2500, rng=random.Random(7))
    assert fold_dec["action"] == "fold"
    printer.hud(_river_state(), fold_dec, live=True)
    text = stream.getvalue()
    assert "Action: FOLD (LIVE)" in text
    assert "vs Calling Station · Weak · <35%" in text
    assert "Verdict" not in text and "-EV Fold" in text

    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    none_dec = dict(fold_dec, action="none", amount=None, tier="weak")
    none_state = GameState(hero_cards=["7c", "2d"], board_cards=[], pot=10.0, to_call=0.0,
                           available_buttons=[], is_hero_turn=True, street="Preflop", fingerprint="x")
    printer.hud(none_state, none_dec, live=False)
    assert "Board: —" in stream.getvalue() and "Action: NONE (DRY-RUN)" in stream.getvalue()


def test_hud_printer_colors_status_dedupe_and_json_line() -> None:
    stream = io.StringIO()
    printer = HudPrinter(color=True, stream=stream)
    printer.status("waiting for hero turn")
    printer.status("waiting for hero turn")  # deduped
    printer.warn("transient glitch")
    printer.acted(make_decision("raise", 55.0) | {"fingerprint": "abc", "big_blind": 2.0})
    printer.click_failed("abc")
    printer.json_line({"a": 1})
    text = stream.getvalue()
    assert "\033[" in text and "\033[0m" in text
    assert text.count("waiting for hero turn") == 1
    assert "transient glitch" in text
    assert "clicked RAISE 55.0 chips (27.5 bb) (turn abc)" in text
    assert "could not be performed for turn abc" in text
    assert 'JSON {"a": 1}' in text
    printer.reset_status()
    printer.status("waiting for hero turn")
    assert stream.getvalue().count("waiting for hero turn") == 2

    # NO_COLOR / non-tty disables ANSI by default
    plain = io.StringIO()
    assert HudPrinter(stream=plain).color is False


# ---------------------------------------------------------------------------
# execute_action
# ---------------------------------------------------------------------------

def test_execute_action_returns_false_safely_for_missing_or_disabled_elements() -> None:
    page = FakePage()
    pointer = HumanPointer(page, random.Random(1))
    for action in ("fold", "check", "call"):
        assert execute_action(page, make_decision(action), SELECTORS, pointer) is False
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is False
    assert execute_action(page, make_decision("none"), SELECTORS, pointer) is False
    assert execute_action(page, make_decision("bogus"), SELECTORS, pointer) is False
    assert execute_action(page, {"action": "raise"}, SELECTORS, pointer) is False
    assert page.mouse.clicks == [] and page.mouse.moves == []

    # disabled / hidden buttons are never clicked
    page = FakePage({
        "#fold": [FakeLocator("fold", visible=False)],
        "#check": [FakeLocator("check", enabled=False)],
        "#call": [FakeLocator("call", box=None)],  # zero-size box -> cannot click
        "#raise": [FakeLocator("raise", enabled=False)],
        "#amount": [FakeLocator("amount")],
    })
    pointer = HumanPointer(page, random.Random(1))
    for action in ("fold", "check", "call"):
        assert execute_action(page, make_decision(action), SELECTORS, pointer) is False
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is False
    assert page.mouse.clicks == []


def test_execute_action_clicks_exact_button_with_pointer_movement() -> None:
    fold = FakeLocator("fold", box=(10, 20, 100, 40))
    check = FakeLocator("check", visible=False, box=(200, 20, 100, 40))
    call = FakeLocator("call", box=(300, 20, 100, 40))
    page = FakePage({"#fold": [fold], "#check": [check], "#call": [call]})
    pointer = HumanPointer(page, random.Random(5))

    assert execute_action(page, make_decision("fold"), SELECTORS, pointer) is True
    assert fold.scrolled is True
    assert len(page.mouse.clicks) == 1 and len(page.mouse.moves) == 1
    x, y = page.mouse.clicks[0]
    assert 10 + 100 * 0.32 <= x <= 10 + 100 * 0.68 and 20 + 40 * 0.32 <= y <= 20 + 40 * 0.68
    assert 8 <= page.mouse.moves[0][2] <= 18

    assert execute_action(page, make_decision("check"), SELECTORS, pointer) is False  # hidden
    assert execute_action(page, make_decision("call"), SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 2
    x, y = page.mouse.clicks[1]
    assert 300 <= x <= 400 and 20 <= y <= 60

    # first actionable element wins when a selector matches several nodes
    hidden_call = FakeLocator("call-hidden", visible=False)
    shown_call = FakeLocator("call-shown", box=(0, 0, 50, 20))
    page = FakePage({"#call": [hidden_call, shown_call]})
    pointer = HumanPointer(page, random.Random(2))
    assert execute_action(page, make_decision("call"), SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 1


def test_execute_action_raise_types_amount_then_clicks_raise() -> None:
    amount = FakeLocator("amount", box=(0, 0, 90, 30))
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=False, box=(200, 0, 90, 30))
    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(3))
    assert execute_action(page, make_decision("raise", 152.1), SELECTORS, pointer) is True
    assert amount.keys == ["Control+A", "Backspace"]
    assert amount.typed == ["152.1"] and amount.value == "152.1"
    assert len(page.mouse.clicks) == 2  # focus click on input + click on Raise
    assert confirm.waited and confirm.waited[0]["state"] == "visible"  # two-step probe ran
    assert raise_btn.scrolled is True


def test_execute_action_raise_clears_prefilled_four_and_types_exact_chips() -> None:
    amount = FakeLocator("amount", box=(0, 0, 90, 30))
    amount.value = "4"  # pre-filled default raise size from the site
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=False, box=(200, 0, 90, 30))
    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(3))
    decision = make_decision("raise", 7.0) | {"big_blind": 2.0}  # 3.5 bb at $1/$2
    assert execute_action(page, decision, SELECTORS, pointer) is True
    assert amount.keys == ["Control+A", "Backspace"]
    assert amount.typed == ["7"] and amount.value == "7"
    assert amount.filled == []  # Ctrl+A + Backspace cleared it; no fallback needed
    assert len(page.mouse.clicks) == 2
    rx, ry = page.mouse.clicks[-1]
    assert 100 <= rx <= 190 and 0 <= ry <= 30


def test_execute_action_raise_falls_back_to_fill_when_press_does_not_clear() -> None:
    class StickyInput(FakeLocator):
        def press(self, key):
            self.keys.append(key)  # site keeps the pre-filled value selected/appended

    amount = StickyInput("amount", box=(0, 0, 90, 30))
    amount.value = "4"
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=False, box=(200, 0, 90, 30))
    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(3))
    assert execute_action(page, make_decision("raise", 7.2) | {"big_blind": 2.0}, SELECTORS, pointer) is True
    assert amount.filled == [""]  # fill("") wiped the stale "4" before typing
    assert amount.typed == ["7.2"] and amount.value == "7.2"
    assert len(page.mouse.clicks) == 2


def test_execute_action_raise_aborts_when_input_does_not_match_chips() -> None:
    class WrongValueInput(FakeLocator):
        def press(self, key):
            self.keys.append(key)
            if key == "Backspace":
                self.value = ""  # clear succeeds

        def type(self, text, delay=None):
            self.typed.append(text)
            self.value = "14"  # buggy doubling must be detected before submitting

        def fill(self, text):
            self.filled.append(text)
            self.value = "" if text == "" else "14"

    amount = WrongValueInput("amount", box=(0, 0, 90, 30))
    amount.value = "4"
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=False, box=(200, 0, 90, 30))
    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(3))
    assert execute_action(page, make_decision("raise", 7.0) | {"big_blind": 2.0}, SELECTORS, pointer) is False
    assert amount.value == "14"
    assert len(page.mouse.clicks) == 1  # focused input only; Raise/Confirm never clicked
    assert confirm.waited == []


def test_execute_action_raise_two_step_confirm_flow() -> None:
    amount = FakeLocator("amount", box=(0, 0, 90, 30))
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=False, box=(200, 0, 90, 30))

    def on_click(x, y):
        # Clicking Raise on a two-step site reveals the Confirm button.
        if 100 <= x <= 190 and y <= 30:
            confirm.visible = True

    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]}, on_click=on_click)
    pointer = HumanPointer(page, random.Random(4))
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is True
    assert amount.typed == ["55"]
    assert len(page.mouse.clicks) == 3  # input focus, Raise, Confirm
    cx, cy = page.mouse.clicks[2]
    assert 200 <= cx <= 290 and cy <= 30
    assert confirm.waited, "should have probed for the confirm button"


def test_execute_action_raise_preopened_confirm_and_inputless_flows() -> None:
    # Confirm already visible: fill input, click confirm directly (no extra raise click).
    amount = FakeLocator("amount", box=(0, 0, 90, 30))
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    confirm = FakeLocator("confirm", visible=True, box=(200, 0, 90, 30))
    page = FakePage({"#amount": [amount], "#raise": [raise_btn], "#confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(6))
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 2  # input + confirm
    cx, cy = page.mouse.clicks[1]
    assert 200 <= cx <= 290

    # No amount input at all: just click Raise (site default sizing).
    raise_btn = FakeLocator("raise", box=(100, 0, 90, 30))
    page = FakePage({"#raise": [raise_btn]})
    pointer = HumanPointer(page, random.Random(6))
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 1

    # No input and no Raise button -> False, never raises.
    page = FakePage({"#amount": [FakeLocator("amount")]})
    pointer = HumanPointer(page, random.Random(6))
    assert execute_action(page, make_decision("raise", 55.0), SELECTORS, pointer) is False


# ---------------------------------------------------------------------------
# execute_rebuy
# ---------------------------------------------------------------------------

def test_execute_rebuy_clicks_one_step_and_optional_confirm() -> None:
    # Missing rebuy button -> False, never raises.
    page = FakePage()
    pointer = HumanPointer(page, random.Random(1))
    assert execute_rebuy(page, REBUY_SELECTORS, pointer) is False
    assert page.mouse.clicks == []

    # One-step rebuy (no confirmation modal visible/appearing).
    rebuy = FakeLocator("rebuy", box=(10, 20, 100, 40))
    confirm = FakeLocator("confirm", visible=False, box=(200, 20, 100, 40))
    page = FakePage({"#rebuy": [rebuy], "#rebuy-confirm": [confirm]})
    pointer = HumanPointer(page, random.Random(2))
    assert execute_rebuy(page, REBUY_SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 1
    assert confirm.waited == [] or all(w["state"] == "visible" for w in confirm.waited)

    # Two-step rebuy: clicking Rebuy reveals Confirm Rebuy, which is clicked too.
    rebuy = FakeLocator("rebuy", box=(10, 20, 100, 40))
    confirm = FakeLocator("confirm", visible=False, box=(200, 20, 100, 40))

    def on_click(x, y):
        if 10 <= x <= 110 and 20 <= y <= 60:
            confirm.visible = True

    page = FakePage({"#rebuy": [rebuy], "#rebuy-confirm": [confirm]}, on_click=on_click)
    pointer = HumanPointer(page, random.Random(3))
    assert execute_rebuy(page, REBUY_SELECTORS, pointer) is True
    assert len(page.mouse.clicks) == 2

    # Hidden/disabled rebuy button is never clicked.
    page = FakePage({"#rebuy": [FakeLocator("rebuy", visible=False)]})
    pointer = HumanPointer(page, random.Random(4))
    assert execute_rebuy(page, REBUY_SELECTORS, pointer) is False
    assert page.mouse.clicks == []


# ---------------------------------------------------------------------------
# CLI + AutoPlayer helpers
# ---------------------------------------------------------------------------

def test_cli_defaults_and_mutually_exclusive_modes() -> None:
    ap = build_parser()
    defaults = ap.parse_args([])
    assert defaults.live is False and defaults.inspect is False
    assert defaults.bot_type == "calling_station" and defaults.opponents == 1
    assert defaults.poll_ms == 800 and defaults.url == "" and defaults.once is False
    assert ap.parse_args(["--live"]).live is True
    assert ap.parse_args(["--dry-run"]).live is False
    assert ap.parse_args(["--bot-type", "nit", "--opponents", "3", "--poll-ms", "250"]).bot_type == "nit"
    # Auto-rebuy is on by default; --no-auto-rebuy disables; --max-rebuys defaults to 10.
    assert defaults.auto_rebuy is True and defaults.max_rebuys == DEFAULT_MAX_REBUYS == 10
    assert ap.parse_args(["--no-auto-rebuy"]).auto_rebuy is False
    assert ap.parse_args(["--auto-rebuy"]).auto_rebuy is True
    assert ap.parse_args(["--max-rebuys", "0"]).max_rebuys == 0
    assert ap.parse_args(["--max-rebuys", "3"]).max_rebuys == 3
    assert REBUY_DELAY_RANGE == (1.5, 3.0) and REBUY_COOLDOWN_S == 10.0
    # Auto-profile is on by default; --no-auto-profile forces static --bot-type.
    assert defaults.auto_profile is True and defaults.profiles_path is None
    assert ap.parse_args(["--no-auto-profile"]).auto_profile is False
    assert ap.parse_args(["--auto-profile"]).auto_profile is True
    assert ap.parse_args(["--profiles-path", "/tmp/p.json"]).profiles_path == "/tmp/p.json"
    help_text = ap.format_help()
    for flag in ("--auto-rebuy", "--no-auto-rebuy", "--max-rebuys",
                 "--auto-profile", "--no-auto-profile", "--profiles-path"):
        assert flag in help_text

    with pytest.raises(SystemExit):
        ap.parse_args(["--dry-run", "--live"])
    with pytest.raises(SystemExit):
        ap.parse_args(["--auto-rebuy", "--no-auto-rebuy"])
    with pytest.raises(SystemExit):
        ap.parse_args(["--auto-profile", "--no-auto-profile"])
    with pytest.raises(SystemExit):
        ap.parse_args(["--bot-type", "maniac"])
    with pytest.raises(SystemExit):
        main(["--opponents", "9"])
    with pytest.raises(SystemExit):
        main(["--opponents", "0"])
    with pytest.raises(SystemExit):
        main(["--max-rebuys", "-1"])
    with pytest.raises(SystemExit):
        main(["--inspect", "--live"])


def test_autoplayer_sleep_is_interruptible() -> None:
    args = build_parser().parse_args(["--poll-ms", "50"])
    player = AutoPlayer(args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=io.StringIO()))
    t0 = time.monotonic()
    assert player._sleep(0.15) is True
    assert time.monotonic() - t0 >= 0.14

    timer = threading.Timer(0.08, lambda: setattr(player, "stop", True))
    timer.start()
    t0 = time.monotonic()
    assert player._sleep(5.0) is False  # interrupted by the stop flag, far sooner than 5s
    assert time.monotonic() - t0 < 1.0
    timer.cancel()


def test_autoplayer_poll_interval_is_clamped_and_signals_restore() -> None:
    args = build_parser().parse_args(["--poll-ms", "5"])
    player = AutoPlayer(args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=io.StringIO()))
    assert player.poll_s == 0.05  # clamped to MIN_POLL_MS
    before = player.stop
    player._install_signals()
    try:
        player._handle_signal(2, None)
        assert player.stop is True
    finally:
        player._restore_signals()
    assert before is False and player.stop is True


# ---------------------------------------------------------------------------
# Auto-rebuy loop and safety guards (no browser needed)
# ---------------------------------------------------------------------------

def _rebuy_player(args_list: list[str], stream: io.StringIO, monkeypatch) -> tuple[AutoPlayer, FakePage, FakeLocator]:
    monkeypatch.setattr(
        autoplayer_mod.browser_mod, "extract_snapshot",
        lambda page, sel: {
            "rebuy_available": True, "rebuy_prompt_visible": True,
            "rebuy": {"found": True, "visible": True, "enabled": True, "text": "Rebuy"},
            "hero_stack": 0,
        },
    )
    args = build_parser().parse_args(args_list)
    player = AutoPlayer(args, selectors=REBUY_SELECTORS, printer=HudPrinter(color=False, stream=stream))
    rebuy = FakeLocator("rebuy", box=(10, 20, 100, 40))
    page = FakePage({"#rebuy": [rebuy]})
    player.page = page
    player.pointer = HumanPointer(page, random.Random(1))
    player._sleep = lambda seconds: True  # type: ignore[method-assign]
    return player, page, rebuy


def test_autoplayer_rebuy_dry_run_logs_without_clicking(monkeypatch) -> None:
    stream = io.StringIO()
    player, page, _ = _rebuy_player(["--dry-run"], stream, monkeypatch)
    result = player._cycle()
    assert result["status"] == "rebuy_dry_run"
    assert player.rebuy_count == 0
    assert page.mouse.clicks == []
    out = stream.getvalue()
    assert "[REBUY] Detected bust/rebuy prompt -> would click REBUY (DRY-RUN)" in out
    # Repeated polls over the same prompt do not spam the dry-run line.
    player._cycle()
    assert stream.getvalue().count("[REBUY] Detected bust/rebuy prompt") == 1


def test_autoplayer_rebuy_live_click_cooldown_and_max_rebuys(monkeypatch) -> None:
    stream = io.StringIO()
    player, page, _ = _rebuy_player(["--live", "--max-rebuys", "2"], stream, monkeypatch)
    result = player._cycle()
    assert result["status"] == "rebuy_acted" and player.rebuy_count == 1
    assert len(page.mouse.clicks) == 1
    out = stream.getvalue()
    assert "[REBUY] clicked REBUY (rebuy 1/2)" in out
    assert "cooling down 10s" in out

    # Immediate second poll is blocked by the 10s cooldown.
    result = player._cycle()
    assert result["status"] == "rebuy_cooldown"
    assert player.rebuy_count == 1 and len(page.mouse.clicks) == 1
    assert "[REBUY] cooling down" in stream.getvalue()

    # Once the cooldown has elapsed a second rebuy is allowed...
    player._last_rebuy_at = time.monotonic() - REBUY_COOLDOWN_S - 1.0
    result = player._cycle()
    assert result["status"] == "rebuy_acted" and player.rebuy_count == 2
    assert len(page.mouse.clicks) == 2
    assert "[REBUY] clicked REBUY (rebuy 2/2)" in stream.getvalue()

    # ...but --max-rebuys stops any further clicks, even after the cooldown.
    player._last_rebuy_at = time.monotonic() - REBUY_COOLDOWN_S - 1.0
    result = player._cycle()
    assert result["status"] == "rebuy_limit"
    assert player.rebuy_count == 2 and len(page.mouse.clicks) == 2
    assert "[REBUY] maximum rebuys reached (2/2); not clicking" in stream.getvalue()

    # --max-rebuys 0 means unlimited (cooldown still applies).
    stream_unlimited = io.StringIO()
    unlimited, page_unlimited, _ = _rebuy_player(["--live", "--max-rebuys", "0"], stream_unlimited, monkeypatch)
    unlimited.rebuy_count = 99
    unlimited._last_rebuy_at = time.monotonic() - REBUY_COOLDOWN_S - 1.0
    result = unlimited._cycle()
    assert result["status"] == "rebuy_acted" and unlimited.rebuy_count == 100
    assert len(page_unlimited.mouse.clicks) == 1
    assert "[REBUY] clicked REBUY (rebuy 100/unlimited)" in stream_unlimited.getvalue()


def test_autoplayer_rebuy_no_auto_rebuy_disables_clicks(monkeypatch) -> None:
    stream = io.StringIO()
    player, page, _ = _rebuy_player(["--live", "--no-auto-rebuy"], stream, monkeypatch)
    result = player._cycle()
    assert result["status"] == "rebuy_disabled"
    assert player.rebuy_count == 0 and page.mouse.clicks == []
    assert "auto-rebuy disabled (--no-auto-rebuy)" in stream.getvalue()


def test_autoplayer_zero_stack_without_rebuy_prompt_never_triggers_rebuy(tmp_path, monkeypatch) -> None:
    # Hero all-in mid-hand: stack 0, no visible rebuy modal, no action buttons.
    snap = {
        "hero_card_infos": [{"attrs": {"data-card": "Ah"}}, {"attrs": {"data-card": "Kd"}}],
        "board_card_infos": [{"attrs": {"data-card": "Qs"}}, {"attrs": {"data-card": "Jh"}},
                             {"attrs": {"data-card": "2c"}}],
        "pot_text": "Pot: 200 BB", "pot_attr": "200",
        "to_call_text": "To call: 0 BB", "to_call_attr": "0",
        "turn_indicator": {"found": True, "visible": True, "active": False, "text": "ALL-IN"},
        "buttons": {a: {"found": False, "visible": False, "enabled": False, "text": ""}
                    for a in ("fold", "check", "call", "raise")},
        "visible_buttons": [],
        "hero_stack": 0,
        "rebuy_available": True,
        "rebuy_prompt_visible": False,
    }
    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", lambda page, sel: snap)
    stream = io.StringIO()
    args = build_parser().parse_args(["--live", "--profiles-path", str(tmp_path / "profiles.json")])
    player = AutoPlayer(args, selectors=REBUY_SELECTORS, printer=HudPrinter(color=False, stream=stream))
    rebuy = FakeLocator("rebuy", box=(10, 20, 100, 40))
    page = FakePage({"#rebuy": [rebuy]})
    player.page = page
    player.pointer = HumanPointer(page, random.Random(1))
    result = player._cycle()
    assert result["status"] != "rebuy_acted" and player.rebuy_count == 0
    assert page.mouse.clicks == []
    assert "[REBUY]" not in stream.getvalue()


# ---------------------------------------------------------------------------
# Opponent profiling + auto-profile integration
# ---------------------------------------------------------------------------

def _player_snapshot(opponents, *, hero=("Ah", "Kd"), board=("Qs", "Jh", "2c"),
                     pot=100, to_call=50, buttons=("fold", "call", "raise"),
                     turn=True, street_text="Your turn to act") -> dict:
    button_map = {
        a: {"found": a in buttons, "visible": a in buttons, "enabled": a in buttons, "text": a.title()}
        for a in ("fold", "check", "call", "raise")
    }
    return {
        "hero_card_infos": [{"attrs": {"data-card": card}} for card in hero],
        "board_card_infos": [{"attrs": {"data-card": card}} for card in board],
        "pot_text": f"Pot: {pot} BB",
        "to_call_text": f"To call: {to_call} BB",
        "turn_indicator": {"found": True, "visible": True, "active": turn, "text": street_text},
        "buttons": button_map,
        "visible_buttons": [],
        "opponents": [
            {
                "seat_name": name,
                "status": status,
                "card_infos": [{"attrs": {"data-card": card}} for card in cards],
            }
            for name, status, cards in opponents
        ],
    }


def _showdown_snapshot() -> dict:
    snap = _player_snapshot(
        [
            ("Isabel", "FOLD", ["5c", "Ts"]),
            ("Pierre", "FOLD", ["9h", "Qc"]),
            ("Nora", "FOLD", ["Ks", "Qd"]),
            ("Jimmy", "WINNER", ["2c", "Ac"]),
            ("Luke", "FOLD", ["8c", "7d"]),
        ],
        hero=("4s", "5d"),
        board=("As", "3s", "Ah"),
        pot=22, to_call=0, buttons=(), turn=False,
        street_text="Showdown",
    )
    snap["post_hand_controls"] = [
        {"text": "Next Hand", "visible": True, "enabled": True},
        {"text": "Share", "visible": True, "enabled": True},
        {"text": "Review", "visible": True, "enabled": True},
    ]
    snap["next_hand"] = {"found": True, "visible": True, "enabled": True, "text": "Next Hand"}
    snap["post_hand_visible"] = True
    return snap


def _seed_profile(profiler: BotProfiler, seat: str, hands: int, **hand_kwargs) -> None:
    for _ in range(hands):
        profiler.record_hand(seat, save=False, **hand_kwargs)
    profiler.save()


def _profile_player(args_list: list[str], stream: io.StringIO, profiler: BotProfiler,
                    monkeypatch, snapshot: dict) -> AutoPlayer:
    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", lambda page, sel: snapshot)
    args = build_parser().parse_args(args_list + ["--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    player.page = FakePage()
    player.pointer = HumanPointer(player.page, random.Random(1))
    return player


def test_hud_prints_learned_opponent_profile_line() -> None:
    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    state = _flop_state()
    dec = decide(state, bot_type="lag", iterations=2500, rng=random.Random(7))
    profile = {
        "hands_seen": 24, "vpip_hands": 13, "pfr_hands": 4,
        "bets_raises": 28, "calls": 10, "folds_to_bet": 2,
        "revealed_hands_count": 8, "revealed_bluffs": 3, "revealed_traps": 0,
    }
    printer.hud(state, dec, live=False, profile_info={
        "seat_name": "BotName", "profile": profile, "bot_type": "lag",
    })
    line = stream.getvalue().splitlines()[1].strip()
    assert line.startswith(
        "vs BotName [█████░░░░░ 50% Solid] · LAG "
        "(24h, 8 rev | VPIP 54% AF 2.8 Bluff 38%) · Strong · 55–74% | EV "
    )
    assert line.endswith("+EV Call")


def test_autoplayer_observes_opponents_and_uses_learned_archetype(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    # 9 prior hands + the current observed hand reach the 10-hand threshold.
    _seed_profile(profiler, "Wendy", 9, vpip=True, aggressive=True, bets_raises=3, calls=1)
    stream = io.StringIO()
    snap = _player_snapshot([("Wendy", "BET", [])])
    player = _profile_player(
        ["--dry-run", "--bot-type", "calling_station", "--profiles-path", str(path)],
        stream, profiler, monkeypatch, snap,
    )
    result = player._cycle()
    assert result["status"] == "decided"
    decision = result["decision"]
    assert decision["bot_type"] == "lag"
    assert decision["exploit"] == EXPLOIT_MATRIX["lag"]["Flop"]["strong"]
    out = stream.getvalue()
    assert "vs Wendy [█░░░░░░░░░ 14% Cold] · LAG (10h, 0 rev | VPIP 90% AF 3.1 Bluff 0%)" in out
    assert "vs Calling Station · Strong" not in out
    # Profile persisted after observation (current hand counters included).
    reloaded = BotProfiler(path)
    stats = reloaded.get("Wendy")
    assert stats["hands_seen"] == 10
    assert stats["bets_raises"] == 28 and stats["calls"] == 9


def test_autoplayer_profile_target_ignores_folded_seats(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    _seed_profile(profiler, "FoldedNit", 20, vpip=False, aggressive=False, bets_raises=1, calls=10)
    _seed_profile(profiler, "ActiveLAG", 10, vpip=True, aggressive=True, bets_raises=15, calls=3)
    stream = io.StringIO()
    snap = _player_snapshot([
        ("FoldedNit", "FOLD", []),
        ("ActiveLAG", "CALL", []),
    ])
    player = _profile_player(["--dry-run", "--bot-type", "nit"], stream, profiler, monkeypatch, snap)
    result = player._cycle()
    assert result["decision"]["bot_type"] == "lag"
    out = stream.getvalue()
    assert "vs ActiveLAG [" in out and "· LAG (" in out
    assert "FoldedNit" not in out


def test_autoplayer_no_auto_profile_forces_static_bot_type(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    _seed_profile(profiler, "Wendy", 10, vpip=True, aggressive=True, bets_raises=10, calls=5)
    stream = io.StringIO()
    snap = _player_snapshot([("Wendy", "BET", [])])
    player = _profile_player(
        ["--dry-run", "--no-auto-profile", "--bot-type", "nit"],
        stream, profiler, monkeypatch, snap,
    )
    result = player._cycle()
    assert result["decision"]["bot_type"] == "nit"
    out = stream.getvalue()
    assert "learned:" not in out and "vs Nit" in out
    # No observations were recorded while auto-profiling was disabled.
    assert BotProfiler(path).get("Wendy")["hands_seen"] == 10


def test_autoplayer_hand_id_is_stable_across_streets_and_rolls_over(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    args = build_parser().parse_args(["--profiles-path", str(path)])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=io.StringIO()),
        rng=random.Random(1), profiler=profiler,
    )

    def state(board, street, status):
        return GameState(
            hero_cards=["Ah", "Kd"], board_cards=list(board), pot=100.0, to_call=0.0,
            available_buttons=["check"], turn_indicator_active=True, is_hero_turn=True,
            street=street, fingerprint="x",
            opponents=[OpponentSeat(seat_name="Wendy", status=status)],
        )

    player._observe_opponents(state(["Qs", "Jh", "2c"], "Flop", "CALL"))
    assert profiler.get("Wendy")["hands_seen"] == 1
    player._observe_opponents(state(["Qs", "Jh", "2c", "9d"], "Turn", "CALL"))
    # Same hand id across flop->turn: hands_seen stays 1, but a new street action counts.
    p = profiler.get("Wendy")
    assert p["hands_seen"] == 1 and p["calls"] == 2
    player._observe_opponents(state([], "Preflop", "RAISE"))
    p = profiler.get("Wendy")
    assert p["hands_seen"] == 2 and p["bets_raises"] == 1 and p["pfr_hands"] == 1
    assert player._hand_seq == 2

# ---------------------------------------------------------------------------
# Live leak-fix integration: HUD stack/SPR, dynamic opponents, showdowns
# ---------------------------------------------------------------------------

def test_hud_displays_hero_stack_bb_and_spr() -> None:
    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    state = GameState(
        hero_cards=["Ah", "Kd"], board_cards=["Qs", "Jh", "2c"], pot=44.0, to_call=0.0,
        available_buttons=["check", "raise"], turn_indicator_active=True, is_hero_turn=True,
        street="Flop", fingerprint="stack-test", hero_stack=185.0,
    )
    dec = decide(state, bot_type="calling_station", iterations=1200, rng=random.Random(7))
    printer.hud(state, dec, live=False)
    line = stream.getvalue().splitlines()[0]
    assert "Stack: 185 bb | SPR: 4.2 |" in line


def test_autoplayer_uses_dynamic_active_opponent_count(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    snap = _player_snapshot([
        ("Active1", "CALL", []),
        ("Folded1", "FOLD", []),
        ("Active2", "BET", []),
        ("Folded2", "FOLD", []),
        ("Active3", "CHECK", []),
    ])
    player = _profile_player(
        ["--dry-run", "--profiles-path", str(path)], stream, profiler, monkeypatch, snap,
    )
    result = player._cycle()
    assert result["status"] == "decided"
    assert result["decision"]["opponents"] == 3

    # Six active opponents are clamped to the 5-max simulation cap.
    six_active = _player_snapshot([(f"Bot{i}", "CALL", []) for i in range(6)])
    player2 = _profile_player(
        ["--dry-run", "--profiles-path", str(path)], io.StringIO(), BotProfiler(path),
        monkeypatch, six_active,
    )
    assert player2._cycle()["decision"]["opponents"] == 5

    # Every opponent folded -> clamp to at least 1 opponent.
    all_folded = _player_snapshot([("Folded1", "FOLD", []), ("Folded2", "FOLD", [])])
    player3 = _profile_player(
        ["--dry-run", "--profiles-path", str(path)], io.StringIO(), BotProfiler(path),
        monkeypatch, all_folded,
    )
    assert player3._cycle()["decision"]["opponents"] == 1


def test_autoplayer_captures_showdown_reveals_when_not_hero_turn(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    snap = _player_snapshot(
        [
            ("Wendy", "BET", ["7c", "2d"]),      # weak high card + aggression -> bluff
            ("Nelson", "BET", ["Ah", "Ad"]),     # trips + aggression -> value
            ("Charles", "CHECK", ["Qs", "Qc"]),  # trips + passive -> trap
        ],
        board=("As", "Ks", "Qh", "9d", "4c"),
        pot=250, to_call=0, buttons=(), turn=False,
        street_text="Waiting for opponent bot…",
    )
    player = _profile_player(
        ["--dry-run", "--profiles-path", str(path)], io.StringIO(), profiler, monkeypatch, snap,
    )
    result = player._cycle()
    assert result["status"] == "waiting"  # hero_turn is False, yet reveals were learned

    wendy = profiler.get("Wendy")
    assert wendy["hands_seen"] == 1 and wendy["revealed_hands_count"] == 1
    assert wendy["revealed_bluffs"] == 1 and wendy["revealed_values"] == 0
    nelson = profiler.get("Nelson")
    assert nelson["revealed_hands_count"] == 1 and nelson["revealed_values"] == 1
    charles = profiler.get("Charles")
    assert charles["revealed_hands_count"] == 1 and charles["revealed_traps"] == 1

    # Persisted for the next session.
    reloaded = BotProfiler(path)
    assert reloaded.get("Wendy")["revealed_bluffs"] == 1
    assert reloaded.get("Nelson")["revealed_values"] == 1
    assert reloaded.get("Charles")["revealed_traps"] == 1


def test_autoplayer_captures_showdown_after_hero_folded_with_hidden_cards(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    args = build_parser().parse_args(["--profiles-path", str(path)])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=io.StringIO()),
        rng=random.Random(1), profiler=profiler,
    )

    def state(hero, board, street, status, cards):
        return GameState(
            hero_cards=list(hero), board_cards=list(board), pot=100.0, to_call=0.0,
            available_buttons=[], turn_indicator_active=False, is_hero_turn=False,
            street=street, fingerprint="x",
            opponents=[OpponentSeat(seat_name="Wendy", status=status, revealed_cards=list(cards))],
        )

    # Hero still sees their cards and folds later in the hand.
    player._observe_opponents(state(["Ah", "Kd"], [], "Preflop", "BET", []))
    # At showdown Hero's cards may be hidden; the same hand id must be retained.
    player._observe_opponents(state([], ["As", "Ks", "Qh", "9d", "4c"], "River", "BET", ["7c", "2d"]))
    p = profiler.get("Wendy")
    assert p["hands_seen"] == 1
    assert p["revealed_hands_count"] == 1 and p["revealed_bluffs"] == 1
    assert player._hand_seq == 1


def test_autoplayer_showdown_logs_all_hands_and_clicks_next_hand(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    snap = _showdown_snapshot()
    player = _profile_player(
        ["--live", "--profiles-path", str(path)], stream, profiler, monkeypatch, snap,
    )
    next_btn = FakeLocator("next-hand", box=(10, 20, 100, 40))
    player.page = FakePage({"#next-hand": [next_btn]})
    player.pointer = HumanPointer(player.page, random.Random(1))
    player._sleep = lambda seconds: True  # type: ignore[method-assign]

    result = player._cycle()
    assert result["status"] == "next_hand_acted"
    out = stream.getvalue()
    assert out.count("[SHOWDOWN] Revealed hands:") == 1
    for expected in (
        "Isabel 5c Ts (FOLD)",
        "Pierre 9h Qc (FOLD)",
        "Nora Ks Qd (FOLD)",
        "Jimmy 2c Ac (WINNER)",
        "Luke 8c 7d (FOLD)",
    ):
        assert expected in out
    assert "[SHOWDOWN] clicked Next Hand" in out
    assert len(player.page.mouse.clicks) == 1
    # Every revealed opponent hand reached the persistent profiler.
    reloaded = BotProfiler(path)
    for name in ("Isabel", "Pierre", "Nora", "Jimmy", "Luke"):
        stats = reloaded.get(name)
        assert stats["revealed_hands_count"] == 1, (name, stats)

    # A repeated poll of the same showdown logs/prints only once and holds.
    result2 = player._cycle()
    assert result2["status"] == "post_hand_held"
    assert stream.getvalue().count("[SHOWDOWN] Revealed hands:") == 1
    assert len(player.page.mouse.clicks) == 1


def test_autoplayer_next_hand_transition_skips_redundant_reveal_wait(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    monkeypatch.setattr(autoplayer_mod, "REVEAL_WAIT_TIMEOUT_S", 0.2)
    base = _showdown_snapshot()
    # Transitioning frame after clicking Next Hand: same hand id / heroes and
    # board, but opponent hole cards have temporarily disappeared.
    transition = _showdown_snapshot()
    for seat in transition["opponents"]:
        seat["card_infos"] = []
    frame = {"snap": base}
    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", lambda page, sel: frame["snap"])
    args = build_parser().parse_args(["--live", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    next_btn = FakeLocator("next-hand", box=(10, 20, 100, 40))
    player.page = FakePage({"#next-hand": [next_btn]})
    player.pointer = HumanPointer(player.page, random.Random(1))
    sleeps: list[float] = []

    def fake_sleep(seconds):
        sleeps.append(float(seconds))
        return True

    player._sleep = fake_sleep  # type: ignore[method-assign]
    first = player._cycle()
    assert first["status"] == "next_hand_acted"
    sleep_count_after_click = len(sleeps)

    frame["snap"] = transition
    second = player._cycle()
    assert second["status"] == "post_hand_held"
    # No new reveal-wait sleeps or timeout log on the transitioning frame.
    assert len(sleeps) == sleep_count_after_click
    assert "showdown reveal wait timed out" not in stream.getvalue()
    assert len(player.page.mouse.clicks) == 1


def test_autoplayer_showdown_dry_run_logs_next_hand_without_clicking(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    snap = _showdown_snapshot()
    player = _profile_player(
        ["--dry-run", "--profiles-path", str(path)], stream, profiler, monkeypatch, snap,
    )
    next_btn = FakeLocator("next-hand", box=(10, 20, 100, 40))
    player.page = FakePage({"#next-hand": [next_btn]})
    player.pointer = HumanPointer(player.page, random.Random(1))

    result = player._cycle()
    assert result["status"] == "showdown_dry_run"
    out = stream.getvalue()
    assert "[SHOWDOWN] Revealed hands: Isabel 5c Ts (FOLD)" in out
    assert "Jimmy 2c Ac (WINNER)" in out
    assert "[SHOWDOWN] Would click Next Hand (DRY-RUN)" in out
    assert player.page.mouse.clicks == []
    assert next_btn.scrolled is False


def test_big_blind_flag_defaults_to_two_and_threads_into_stack_bb(monkeypatch) -> None:
    args = build_parser().parse_args([])
    assert args.big_blind == 2.0
    args = build_parser().parse_args(["--big-blind", "5"])
    assert args.big_blind == 5.0
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=io.StringIO()),
        rng=random.Random(1),
    )
    snap = _player_snapshot([("Wendy", "CALL", [])])
    # hero_stack extraction is via snapshot selectors in the browser shim; use parser directly.
    state = player._parse_state({**snap, "hero_stack": 100.0})
    assert state.big_blind == 5.0
    assert state.stack_bb == 20.0



# ---------------------------------------------------------------------------
# Post-hand See Result -> full reveal -> profiler -> Next Hand sequence
# ---------------------------------------------------------------------------

def _post_hand_reveal_snapshot(opponents, *, see_result=False, next_hand=True) -> dict:
    snap = _player_snapshot(
        opponents,
        hero=("4s", "5d"),
        board=("As", "3s", "Ah"),
        pot=22, to_call=0, buttons=(), turn=False,
        street_text="Showdown",
    )
    snap["see_result_available"] = see_result
    snap["see_result"] = {
        "found": see_result, "visible": see_result, "enabled": see_result,
        "text": "See Result" if see_result else "",
    }
    if next_hand:
        snap["post_hand_controls"] = [
            {"text": "Next Hand", "visible": True, "enabled": True},
            {"text": "Share", "visible": True, "enabled": True},
            {"text": "Review", "visible": True, "enabled": True},
        ]
        snap["next_hand"] = {"found": True, "visible": True, "enabled": True, "text": "Next Hand"}
        snap["post_hand_visible"] = True
    return snap


def test_autoplayer_see_result_reveal_profiles_then_clicks_next_hand(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    stage = {"n": 0, "clicks": [], "next_stage": None, "profiler_at_next": None}

    def opponents(cards_map):
        return [
            (name, status, cards_map.get(name, []))
            for name, status in (
                ("Isabel", "FOLD"), ("Pierre", "FOLD"), ("Nora", "FOLD"),
                ("Jimmy", "WINNER"), ("Luke", "FOLD"),
            )
        ]

    full_cards = {
        "Isabel": ["5c", "Ts"], "Pierre": ["9h", "Qc"], "Nora": ["Ks", "Qd"],
        "Jimmy": ["2c", "Ac"], "Luke": ["8c", "7d"],
    }
    partial_cards = {"Isabel": ["5c", "Ts"], "Jimmy": ["2c", "Ac"]}

    def extract(page, sel):
        n = stage["n"]
        if n == 0:
            return _post_hand_reveal_snapshot(opponents({}), see_result=True, next_hand=True)
        if n == 1:
            return _post_hand_reveal_snapshot(opponents(partial_cards), see_result=False, next_hand=True)
        return _post_hand_reveal_snapshot(opponents(full_cards), see_result=False, next_hand=True)

    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", extract)
    args = build_parser().parse_args(["--live", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    see_btn = FakeLocator("see-result", box=(10, 20, 100, 40))
    next_btn = FakeLocator("next-hand", box=(300, 20, 100, 40))

    def on_click(x, y):
        if 10 <= x <= 110 and 20 <= y <= 60:
            stage["clicks"].append("see_result")
            stage["n"] = 1
        elif 300 <= x <= 400 and 20 <= y <= 60:
            stage["clicks"].append("next_hand")
            stage["next_stage"] = stage["n"]
            stage["profiler_at_next"] = profiler.get("Jimmy")

    page = FakePage({"#see-result": [see_btn], "#next-hand": [next_btn]}, on_click=on_click)
    player.page = page
    player.pointer = HumanPointer(page, random.Random(1))

    def fake_sleep(seconds):
        # The first reveal poll advances the fake DOM from partial to full.
        if stage["n"] == 1:
            stage["n"] = 2
        return True

    player._sleep = fake_sleep  # type: ignore[method-assign]
    result = player._cycle()

    assert result["status"] == "next_hand_acted"
    assert stage["clicks"] == ["see_result", "next_hand"]
    # Next Hand was clicked only after full cards were rendered.
    assert stage["next_stage"] == 2
    assert stage["profiler_at_next"]["revealed_hands_count"] == 1
    out = stream.getvalue()
    assert "[SHOWDOWN] clicked See Result" in out
    assert "[SHOWDOWN] Revealed hands:" in out
    for expected in (
        "Isabel 5c Ts (FOLD)", "Pierre 9h Qc (FOLD)", "Nora Ks Qd (FOLD)",
        "Jimmy 2c Ac (WINNER)", "Luke 8c 7d (FOLD)",
    ):
        assert expected in out
    assert "[SHOWDOWN] clicked Next Hand" in out
    reloaded = BotProfiler(path)
    for name in ("Isabel", "Pierre", "Nora", "Jimmy", "Luke"):
        assert reloaded.get(name)["revealed_hands_count"] == 1, name


def test_autoplayer_see_result_timeout_fallback_still_clicks_next_hand(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    monkeypatch.setattr(autoplayer_mod, "REVEAL_WAIT_TIMEOUT_S", 0.2)
    stage = {"n": 0, "clicks": [], "extracts": 0}

    hidden = [
        ("Isabel", "FOLD", []), ("Pierre", "FOLD", []), ("Nora", "FOLD", []),
        ("Jimmy", "WINNER", []), ("Luke", "FOLD", []),
    ]

    def extract(page, sel):
        stage["extracts"] += 1
        if stage["n"] == 0:
            return _post_hand_reveal_snapshot(hidden, see_result=True, next_hand=True)
        # Cards never appear at all: card count stays zero so the bounded
        # reveal timeout must expire before Next Hand is clicked.
        return _post_hand_reveal_snapshot(hidden, see_result=False, next_hand=True)

    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", extract)
    args = build_parser().parse_args(["--live", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    see_btn = FakeLocator("see-result", box=(10, 20, 100, 40))
    next_btn = FakeLocator("next-hand", box=(300, 20, 100, 40))

    def on_click(x, y):
        if 10 <= x <= 110 and 20 <= y <= 60:
            stage["clicks"].append("see_result")
            stage["n"] = 1
        elif 300 <= x <= 400 and 20 <= y <= 60:
            stage["clicks"].append("next_hand")

    page = FakePage({"#see-result": [see_btn], "#next-hand": [next_btn]}, on_click=on_click)
    player.page = page
    player.pointer = HumanPointer(page, random.Random(1))
    # Advance fake time on each sleep so the bounded reveal timeout expires.
    fake_now = {"t": 0.0}
    monkeypatch.setattr(autoplayer_mod.time, "monotonic", lambda: fake_now["t"])

    def fake_sleep(seconds):
        fake_now["t"] += max(0.0, float(seconds))
        return True

    player._sleep = fake_sleep  # type: ignore[method-assign]
    result = player._cycle()

    assert result["status"] == "next_hand_acted"
    assert stage["clicks"] == ["see_result", "next_hand"]
    assert stage["extracts"] >= 3  # polled repeatedly before giving up
    out = stream.getvalue()
    assert "showdown reveal wait timed out" in out
    assert "[SHOWDOWN] clicked Next Hand" in out


def test_autoplayer_see_result_advances_when_card_count_stabilizes(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    monkeypatch.setattr(autoplayer_mod, "REVEAL_WAIT_TIMEOUT_S", 5.0)
    stage = {"n": 0, "clicks": [], "extracts": 0}
    partial = [
        ("Isabel", "FOLD", ["5c", "Ts"]), ("Pierre", "FOLD", []), ("Nora", "FOLD", []),
        ("Jimmy", "WINNER", []), ("Luke", "FOLD", []),
    ]

    def extract(page, sel):
        stage["extracts"] += 1
        if stage["n"] == 0:
            return _post_hand_reveal_snapshot(
                [(n, s, []) for n, s, _ in partial], see_result=True, next_hand=True,
            )
        return _post_hand_reveal_snapshot(partial, see_result=False, next_hand=True)

    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", extract)
    args = build_parser().parse_args(["--live", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    see_btn = FakeLocator("see-result", box=(10, 20, 100, 40))
    next_btn = FakeLocator("next-hand", box=(300, 20, 100, 40))

    def on_click(x, y):
        if 10 <= x <= 110 and 20 <= y <= 60:
            stage["clicks"].append("see_result")
            stage["n"] = 1
        elif 300 <= x <= 400 and 20 <= y <= 60:
            stage["clicks"].append("next_hand")

    page = FakePage({"#see-result": [see_btn], "#next-hand": [next_btn]}, on_click=on_click)
    player.page = page
    player.pointer = HumanPointer(page, random.Random(1))
    fake_now = {"t": 0.0}
    monkeypatch.setattr(autoplayer_mod.time, "monotonic", lambda: fake_now["t"])

    def fake_sleep(seconds):
        fake_now["t"] += max(0.0, float(seconds))
        return True

    player._sleep = fake_sleep  # type: ignore[method-assign]
    result = player._cycle()

    assert result["status"] == "next_hand_acted"
    assert stage["clicks"] == ["see_result", "next_hand"]
    # Stabilised partial reveal exits after one confirm poll, not the full 5 s timeout.
    assert stage["extracts"] <= 6
    out = stream.getvalue()
    assert "showdown reveal wait timed out" not in out
    assert "[SHOWDOWN] Revealed hands: Isabel 5c Ts (FOLD)" in out
    assert "[SHOWDOWN] clicked Next Hand" in out
    assert profiler.get("Isabel")["revealed_hands_count"] == 1


# ---------------------------------------------------------------------------
# Learning meter HUD, [LEARN] deltas, session table, ACTION_NONE guard
# ---------------------------------------------------------------------------

def test_hud_learn_line_matches_compact_delta_format() -> None:
    stream = io.StringIO()
    printer = HudPrinter(color=False, stream=stream)
    profile = {
        "hands_seen": 40, "vpip_hands": 20, "pfr_hands": 5,
        "bets_raises": 10, "calls": 10, "folds_to_bet": 0,
        "revealed_hands_count": 9, "revealed_bluffs": 0,
        "revealed_traps": 0, "revealed_values": 0,
    }
    printer.learn("Jade", profile, "calling_station", hand_delta=1, reveal_delta=1)
    assert stream.getvalue().strip() == (
        "[LEARN] Jade [███████░░░ 74% Solid] (+1h, +1 rev -> Calling Station)"
    )


def test_autoplayer_prints_learn_delta_when_showdown_adds_reveal(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    for _ in range(40):
        profiler.record_hand(
            "Jade", vpip=True, aggressive=True, bets_raises=1, calls=2, save=False,
        )
    profiler.save()
    stream = io.StringIO()
    args = build_parser().parse_args(["--dry-run", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    state = GameState(
        hero_cards=["4s", "5d"], board_cards=["As", "3s", "Ah"], pot=22.0, to_call=0.0,
        available_buttons=[], turn_indicator_active=False, is_hero_turn=False,
        street="Flop", fingerprint="reveal",
        opponents=[OpponentSeat(seat_name="Jade", status="WINNER", revealed_cards=["5c", "Ts"])],
    )
    player._observe_opponents(state)
    out = stream.getvalue()
    assert "[LEARN] Jade [" in out
    assert "(+1h, +1 rev -> Calling Station)" in out


def test_session_learning_table_lists_observed_bots(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    stream = io.StringIO()
    args = build_parser().parse_args(["--dry-run", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    state = GameState(
        hero_cards=["Ah", "Kd"], board_cards=["Qs", "Jh", "2c"], pot=100.0, to_call=50.0,
        available_buttons=["fold", "call", "raise"], turn_indicator_active=True,
        is_hero_turn=True, street="Flop", fingerprint="session-table",
        opponents=[
            OpponentSeat(seat_name="Alexandra", status="CALL"),
            OpponentSeat(seat_name="Jade", status="FOLD"),
        ],
    )
    player._observe_opponents(state)
    player._print_session_learning_table()
    out = stream.getvalue()
    assert "Session Learning Table" in out
    assert "Name" in out and "Meter" in out and "Tier" in out and "Archetype" in out
    assert "Alexandra" in out and "Jade" in out
    assert "Hands" in out and "Rev" in out and "VPIP/AF/Bluff" in out


def test_session_learning_table_prints_every_25_hands(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path, auto_save=False)
    stream = io.StringIO()
    args = build_parser().parse_args(["--dry-run", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    deck = [r + s for r in "23456789TJQKA" for s in "shdc"]
    for idx in range(25):
        state = GameState(
            hero_cards=deck[idx * 2: idx * 2 + 2], board_cards=[], pot=3.0, to_call=1.0,
            available_buttons=["fold", "call", "raise"], turn_indicator_active=True,
            is_hero_turn=True, street="Preflop", fingerprint=f"h{idx}",
            opponents=[OpponentSeat(seat_name="Alexandra", status="CALL")],
        )
        player._observe_opponents(state)
    out = stream.getvalue()
    assert out.count("Session Learning Table") == 1
    assert "Alexandra" in out


def test_action_none_does_not_lock_turn_guard_and_logs_raw_buttons(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    snap = _player_snapshot([], to_call=0, buttons=("fold",))
    snap["visible_buttons"] = [
        {"text": "Fold", "visible": True, "enabled": True},
        {"text": "Sit Out", "visible": True, "enabled": True},
    ]
    stream = io.StringIO()
    player = _profile_player(
        ["--live", "--bot-type", "calling_station", "--profiles-path", str(path)],
        stream, profiler, monkeypatch, snap,
    )
    first = player._cycle()
    second = player._cycle()
    assert first["status"] == "decided"
    assert first["decision"]["action"] == "none"
    # ACTION_NONE must not lock the turn: the next poll re-evaluates immediately.
    assert second["status"] == "decided"
    assert first["state"].fingerprint not in player.guard
    out = stream.getvalue()
    assert "no safe action for this state; skipping without clicking (raw buttons:" in out
    assert "'Fold'" in out and "'Sit Out'" in out

def test_turn_guard_releases_stale_turn_up_to_two_retries() -> None:
    guard = TurnGuard(stale_after=4.0, max_retries=2)
    guard.mark("fp", now=0.0)
    assert guard.seen("fp")

    assert guard.release_if_stale("fp", now=3.9) is False
    assert guard.seen("fp") and guard.retries("fp") == 0

    assert guard.release_if_stale("fp", now=4.0) is True
    assert not guard.seen("fp") and guard.retries("fp") == 1

    guard.mark("fp", now=4.0)
    assert guard.release_if_stale("fp", now=8.0) is True
    assert not guard.seen("fp") and guard.retries("fp") == 2

    guard.mark("fp", now=8.0)
    assert guard.release_if_stale("fp", now=12.0) is False
    assert guard.seen("fp") and guard.retries("fp") == 2
    guard.clear()
    assert guard.retries("fp") == 0 and not guard.seen("fp")


def test_autoplayer_stale_turn_warns_and_retries_twice_then_holds(tmp_path, monkeypatch) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    snap = _player_snapshot([], buttons=("fold", "call", "raise"))
    monkeypatch.setattr(autoplayer_mod.browser_mod, "extract_snapshot", lambda page, sel: snap)
    stream = io.StringIO()
    args = build_parser().parse_args(["--dry-run", "--profiles-path", str(path), "--seed", "7"])
    player = AutoPlayer(
        args, selectors=SELECTORS, printer=HudPrinter(color=False, stream=stream),
        rng=random.Random(7), profiler=profiler,
    )
    player.page = FakePage()
    state = player._parse_state(snap)
    player.guard.mark(state.fingerprint, now=0.0)
    now = {"t": 5.0}
    monkeypatch.setattr(autoplayer_mod.time, "monotonic", lambda: now["t"])

    first = player._cycle()
    assert first["status"] == "decided"
    assert stream.getvalue().count("[warn] turn unchanged after click; retrying action") == 1
    assert player.guard.retries(state.fingerprint) == 1

    # Not stale yet -> held.
    held = player._cycle()
    assert held["status"] == "held"
    assert "holding turn " in stream.getvalue()

    # Second retry after another 4s.
    now["t"] = 9.0
    second = player._cycle()
    assert second["status"] == "decided"
    assert stream.getvalue().count("[warn] turn unchanged after click; retrying action") == 2
    assert player.guard.retries(state.fingerprint) == 2

    # Third stale window exhausts the two retries -> stay held.
    now["t"] = 13.0
    final = player._cycle()
    assert final["status"] == "held"
    assert stream.getvalue().count("[warn] turn unchanged after click; retrying action") == 2

