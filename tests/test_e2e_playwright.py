"""Real Playwright E2E tests: auto-player subprocess <-> tests/mock_gambit.html.

Every bot process launches its own real Chromium (headless via env override,
isolated persistent profile) against the harness-served mock table.  Clicks
are observed server-side via the mock's ``POST /__action`` telemetry.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from bot import browser as browser_mod
from bot.decision import decide
from bot.parser import GameState, parse_game_state, street_for_board, turn_fingerprint
from bot.autoplayer import (
    DEFAULT_ITERATIONS,
    DEFAULT_POLL_MS,
    HUMAN_DELAY_RANGE,
    MIN_POLL_MS,
    REBUY_DELAY_RANGE,
    HumanPointer,
    execute_action,
    execute_see_result,
)
from engine.exploits import EXPLOIT_MATRIX
from engine.profiler import BotProfiler
from tests.conftest import (
    MOCK_HTML,
    PROJECT_ROOT,
    MockGambitServer,
    RunningBot,
    bot_cmd,
    bot_env,
    parse_json_lines,
    run_bot,
)

ALL_BUTTONS = ["fold", "check", "call", "raise"]

TURN_STATE = {
    "hero": ["Ah", "Kd"], "board": ["Qs", "Jh", "2c", "9d"], "pot": 390, "toCall": 0,
    "buttons": {"fold": True, "check": True, "call": False, "raise": True},
}
RIVER_STATE = {
    "hero": ["7c", "2d"], "board": ["As", "Ks", "Qh", "9d", "4c"], "pot": 250, "toCall": 0,
    "buttons": {"fold": True, "check": True, "call": False, "raise": True},
}
FOLD_STATE = {
    "hero": ["7c", "2d"], "board": ["As", "Ks", "Qh", "9d", "4c"], "pot": 250, "toCall": 300,
    "buttons": {"fold": True, "check": False, "call": True, "raise": True},
}


def profile(tmp_path: Path, name: str = "profile") -> Path:
    return tmp_path / name


def expected_decision(hero, board, pot, to_call, buttons, *, bot="calling_station", seed=7) -> dict:
    state = GameState(
        hero_cards=list(hero), board_cards=list(board), pot=float(pot), to_call=float(to_call),
        available_buttons=list(buttons), turn_indicator_active=True, is_hero_turn=True,
        street=street_for_board(board), fingerprint=turn_fingerprint(hero, board, pot, to_call), issues=[],
        big_blind=2.0,
    )
    return decide(state, bot_type=bot, opponents=1, iterations=DEFAULT_ITERATIONS, rng=random.Random(seed))


# ---------------------------------------------------------------------------
# 1. Mock table sanity (test-owned browser)
# ---------------------------------------------------------------------------

def test_mock_table_interactive_and_sets_window_last_action(mock_server: MockGambitServer) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.goto(mock_server.url("flop"))
        assert page.evaluate("window.__lastAction") is None
        assert page.inner_text("[data-testid='pot-amount']") == "Pot: 100 BB"
        assert page.inner_text("[data-testid='to-call-amount']") == "To call: 50 BB"
        assert page.locator("[data-testid='hero-cards'] .card").count() == 2
        assert page.locator("[data-testid='board-cards'] .card").count() == 3
        assert page.is_visible("[data-testid='btn-fold']")
        assert page.is_visible("[data-testid='btn-call']")
        assert page.is_visible("[data-testid='btn-raise']")
        assert not page.is_visible("[data-testid='btn-check']")
        assert "active" in page.get_attribute("[data-testid='turn-indicator']", "class")

        # Clicking Call records window.__lastAction and posts telemetry.
        page.click("[data-testid='btn-call']")
        last = page.evaluate("window.__lastAction")
        assert last["action"] == "call" and last["amount"] is None
        assert last["pot"] == 100 and last["to_call"] == 50
        assert last["hero"] == ["Ah", "Kd"] and last["board"] == ["Qs", "Jh", "2c"]
        assert page.evaluate("window.__actionLog.length") == 1
        mock_server.wait_for_actions(1, timeout=5)

        # Raised input amount is captured by the Raise button.
        page.fill("[data-testid='raise-input']", "73.5")
        page.click("[data-testid='btn-raise']")
        last = page.evaluate("window.__lastAction")
        assert last["action"] == "raise" and last["amount"] == 73.5 and last["seq"] == 2

        # Scenario switch via the public mock API re-renders the table.
        page.evaluate("window.__mock.setScenario('turn')")
        assert page.inner_text("[data-testid='pot-amount']") == "Pot: 390 BB"
        assert page.inner_text("[data-testid='to-call-amount']") == "To call: 0 BB"
        assert page.locator("[data-testid='board-cards'] .card").count() == 4
        assert page.is_visible("[data-testid='btn-check']")
        assert not page.is_visible("[data-testid='btn-call']")
        assert page.evaluate("window.__lastAction.action") == "raise"  # history kept until reset
        page.evaluate("window.__mock.reset()")
        assert page.evaluate("window.__lastAction") is None
        assert page.evaluate("window.__actionLog.length") == 0
        browser.close()


def test_rebuy_modal_detection_selectors_and_turn_guard(mock_server: MockGambitServer) -> None:
    selectors = browser_mod.load_selectors()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.goto(mock_server.url("bust"))

        snap = browser_mod.extract_snapshot(page, selectors)
        assert snap["rebuy_available"] is True
        assert snap["rebuy_prompt_visible"] is True
        assert snap["hero_stack"] == 0
        assert snap["rebuy"]["visible"] is True
        assert snap["rebuy"]["text"] == "Rebuy"
        rebuild_loc = page.locator(selectors["btn_rebuy"])
        assert any(rebuild_loc.nth(i).is_visible() for i in range(rebuild_loc.count()))

        # Hero stack 0 with NO visible rebuy prompt must not arm auto-rebuy
        # (e.g. Hero is all-in mid-hand while the board runs out).
        page.evaluate(
            """() => window.__mock.set({
                hero: [], board: [], pot: 0, toCall: 0, turn: false,
                heroStack: 0, rebuyPrompt: false,
                buttons: {fold: false, check: false, call: false, raise: false}
            })"""
        )
        snap_no_prompt = browser_mod.extract_snapshot(page, selectors)
        assert snap_no_prompt["rebuy_available"] is False
        assert parse_game_state(snap_no_prompt).rebuy_available is False

        # An active hand turn suppresses rebuy detection even if a prompt/0 stack exists.
        page.evaluate(
            """() => window.__mock.set({
                hero: ['Ah', 'Kd'], board: ['Qs', 'Jh', '2c'], pot: 100, toCall: 50,
                turn: true, heroStack: 0, rebuyPrompt: true,
                buttons: {fold: true, check: false, call: true, raise: true}
            })"""
        )
        assert browser_mod.extract_snapshot(page, selectors)["rebuy_available"] is False

        # Normal table with a stack and no prompt -> no rebuy.
        page.evaluate("window.__mock.setScenario('flop')")
        snap_flop = browser_mod.extract_snapshot(page, selectors)
        assert snap_flop["rebuy_available"] is False and snap_flop["hero_stack"] == 1000

        # A persistent Top Up / Rebuy control must be ignored while Hero has chips,
        # even with no active turn indicator.
        page.evaluate(
            """() => window.__mock.set({
                hero: ['Ah', 'Kd'], board: [], pot: 30, toCall: 0,
                turn: false, heroStack: 1000, rebuyPrompt: true,
                buttons: {fold: false, check: false, call: false, raise: false}
            })"""
        )
        snap_topup = browser_mod.extract_snapshot(page, selectors)
        assert snap_topup["rebuy_prompt_visible"] is True
        assert snap_topup["hero_stack"] == 1000
        assert snap_topup["rebuy_available"] is False
        parsed_topup = parse_game_state(snap_topup)
        assert parsed_topup.rebuy_prompt_visible is True
        assert parsed_topup.rebuy_available is False

        # Two-step modal: Confirm Rebuy selector appears after clicking Rebuy.
        page.evaluate("window.__mock.setScenario('bust_confirm')")
        assert any(page.locator(selectors["rebuy_confirm"]).nth(i).is_visible()
                   for i in range(page.locator(selectors["rebuy_confirm"]).count())) is False
        page.evaluate(
            """() => {
                const el = [...document.querySelectorAll('[data-testid="btn-rebuy"]')]
                    .find(e => e.offsetParent !== null);
                el.click();
            }"""
        )
        confirm_loc = page.locator(selectors["rebuy_confirm"])
        assert any(confirm_loc.nth(i).is_visible() for i in range(confirm_loc.count()))
        browser.close()


def test_gambit_captured_dom_selectors_extraction_and_raise_action() -> None:
    """Replay the exact captured Gambit Play Bots markup in a real browser.

    Covers unlabelled SVG face cards (Qh 6d 5s board / 8d 9d hero), the
    animated role=img pot (aria-label="5", odometer text), the hero ACTION
    pill, Pressable div action labels, dynamic Bet:/Raise:/Call: labels and
    the one-step raise flow (type amount -> click relabelled Bet button).
    """
    faces = json.loads((PROJECT_ROOT / "tests" / "fixtures" / "gambit_face_cards.json").read_text(encoding="utf-8"))
    card_back = "/assets/assets/poker/cards/card-back.53f2dffb3f07c154847390d1e134e71a.png"
    template = """<!doctype html><html><body>
<style>
  body { margin: 20px; font: 14px sans-serif; }
  img { display: inline-block; width: 54px; height: 70px; }
  div { min-height: 16px; }
  input { display: block; width: 120px; height: 24px; }
  #actions { position: fixed; left: 50%; bottom: 12px; transform: translateX(-50%); display: flex; gap: 8px; z-index: 20; }
</style>
<div data-testid="board-cards">
  <div data-testid="board-card-0"><img src="__CARD_BACK__" alt=""><img src="__QH__" alt=""></div>
  <div data-testid="board-card-1"><img src="__CARD_BACK__" alt=""><img src="__6D__" alt=""></div>
  <div data-testid="board-card-2"><img src="__CARD_BACK__" alt=""><img src="__5S__" alt=""></div>
</div>
<div data-testid="hero-seat-block">
  <div><div>ACTION</div></div>
  <div data-testid="seat-stack">198</div>
  <button data-testid="hero-cards-press" aria-label="Edit your seat" type="button">
    <img src="__CARD_BACK__" alt=""><img src="__8D__" alt="">
    <img src="__CARD_BACK__" alt=""><img src="__9D__" alt="">
  </button>
</div>
<div role="img" aria-label="5"><div aria-hidden="true"><div>0</div><div>1</div><div>2</div><div>3</div><div>4</div><div>5</div><div>6</div><div>7</div><div>8</div><div>9</div></div></div>
<div id="sizing">
  <div tabindex="0"><div>1/3</div></div>
  <div tabindex="0"><div>1/2</div></div>
  <div tabindex="0"><div>3/4</div></div>
  <div tabindex="0"><div>Pot</div></div>
  <div tabindex="0"><div>All-In</div></div>
  <input inputmode="numeric" maxlength="4" value="3">
</div>
<div id="actions">
  <div tabindex="0" id="act-fold"><div><div>Fold</div></div></div>
  <div tabindex="0" id="act-check"><div><div id="check-label">Check</div></div></div>
  <div tabindex="0" id="act-raise"><div><div id="raise-label">Bet: 3</div></div></div>
</div>
<div tabindex="0"><div>FOLD Wendy 200</div></div>
<script>
  const inp = document.querySelector('input[inputmode="numeric"]');
  const raiseLabel = document.getElementById('raise-label');
  inp.addEventListener('input', () => { raiseLabel.textContent = 'Bet: ' + inp.value; });
  document.getElementById('act-raise').addEventListener('click', () => {
    window.__clicked = { label: raiseLabel.textContent, value: inp.value };
  });
</script>
</body></html>"""
    html = template.replace("__CARD_BACK__", card_back)
    for code, src in faces.items():
        html = html.replace("__" + code.upper() + "__", src)
    selectors = browser_mod.load_selectors()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.set_content(html, wait_until="domcontentloaded")

        snap = browser_mod.extract_snapshot(page, selectors)
        state = parse_game_state(snap)
        assert state.hero_cards == ["8d", "9d"]
        assert state.hero_stack == 198.0
        assert state.board_cards == ["Qh", "6d", "5s"]
        assert state.pot == 5.0 and snap["pot_attr"] == "5" and snap["pot_text"] == "5"
        assert state.to_call == 0.0
        assert state.available_buttons == ["fold", "check", "raise"]
        assert state.turn_indicator_active is True and state.is_hero_turn is True
        assert state.street == "Flop" and state.issues == [] and state.valid is True
        assert len(snap["hero_card_infos"]) == 2 and len(snap["board_card_infos"]) == 3

        texts = [b["text"] for b in snap["visible_buttons"]]
        assert "Fold" in texts and "Check" in texts and "Bet: 3" in texts
        for ignored in ("1/3", "1/2", "3/4", "Pot", "All-In", "FOLD Wendy 200"):
            assert ignored not in texts, f"non-action clickable leaked into visible_buttons: {ignored}"

        # Live-click selectors match only the real Gambit action controls.
        assert page.locator(selectors["btn_fold"]).count() == 1
        assert page.locator(selectors["btn_check"]).count() == 1
        assert page.locator(selectors["btn_call"]).count() == 0
        assert page.locator(selectors["btn_raise"]).count() == 1
        assert page.locator(selectors["raise_input"]).input_value() == "3"

        # One-step raise: focus/type into the numeric input, then click the
        # dynamically relabelled Bet button ("Bet: 3" -> "Bet: 12.5").
        pointer = HumanPointer(page)
        assert execute_action(page, {"action": "raise", "amount": 12.5}, selectors, pointer) is True
        assert page.evaluate("window.__clicked") == {"label": "Bet: 12.5", "value": "12.5"}

        # Facing a bet, the same slot morphs to "Call: 50" and the raise button
        # to "Raise: 150"; selectors and parser follow the dynamic labels.
        page.evaluate(
            """() => {
                document.getElementById('check-label').textContent = 'Call: 50';
                document.getElementById('raise-label').textContent = 'Raise: 150';
            }"""
        )
        state2 = parse_game_state(browser_mod.extract_snapshot(page, selectors))
        assert state2.available_buttons == ["fold", "call", "raise"]
        assert state2.to_call == 50.0 and state2.issues == []
        assert page.locator(selectors["btn_check"]).count() == 0
        assert page.locator(selectors["btn_call"]).count() == 1
        assert page.locator(selectors["btn_raise"]).count() == 1

        # Without the ACTION pill, hero-seat-block no longer reports hero turn.
        page.evaluate(
            """() => {
                document.querySelector('[data-testid="hero-seat-block"]').innerHTML = '<div>198</div>';
            }"""
        )
        state3 = parse_game_state(browser_mod.extract_snapshot(page, selectors))
        assert state3.turn_indicator_active is False and state3.is_hero_turn is False
        browser.close()


def test_action_bar_rejects_opponent_fold_badge_above_strip() -> None:
    """Opponent FOLD badge at 70% viewport must never be clicked."""
    selectors = browser_mod.load_selectors()
    html = """<!doctype html><html><body style="margin:0;height:100vh">
    <div data-testid="hero-seat-block" style="position:absolute;top:12px;left:12px;width:180px;height:70px">
      <div>ACTION</div><div data-testid="seat-stack">500</div>
    </div>
    <div data-testid="opponent-seat" style="position:absolute;top:70%;left:10%">
      <span>Arthur</span>
      <button id="opponent-fold" onclick="window.__opponentProfileOpened=true">Fold</button>
    </div>
    <section style="position:absolute;top:87%;left:50%;transform:translateX(-50%);display:flex;gap:10px">
      <button id="hero-fold" onclick="window.__heroFoldClicked=true">Fold</button>
      <button id="hero-call" onclick="window.__heroCallClicked=true">Call 50</button>
    </section>
    </body></html>"""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.set_content(html)
        hero_box = page.locator("#hero-fold").bounding_box()
        assert hero_box is not None and hero_box["y"] >= 800 * 0.85

        snap = browser_mod.extract_snapshot(page, selectors)
        assert snap["buttons"]["fold"]["found"] is True
        assert [b["text"] for b in snap["visible_buttons"]] == ["Fold", "Call 50"]

        pointer = HumanPointer(page)
        assert execute_action(page, {"action": "fold"}, selectors, pointer) is True
        assert page.evaluate("window.__heroFoldClicked") is True
        assert page.evaluate("window.__opponentProfileOpened || false") is False
        browser.close()


def test_see_result_clicks_nested_tabindex_div_in_bottom_strip() -> None:
    selectors = browser_mod.load_selectors()
    html = """<!doctype html><html><body style="margin:0;height:100vh">
    <div data-testid="hero-seat-block" style="position:absolute;top:10px;left:10px;width:160px;height:60px">
      <div>60</div>
    </div>
    <div id="action-area" style="position:absolute;top:88%;left:50%;transform:translateX(-50%)">
      <div id="see-result" tabindex="0"
           style="padding:12px 24px;background:#333;color:#fff"
           onclick="window.__seeResultClicked = true"><div><span>See
Result</span></div></div>
    </div>
    </body></html>"""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.set_content(html)
        snap = browser_mod.extract_snapshot(page, selectors)
        assert snap["see_result_available"] is True
        pointer = HumanPointer(page)
        assert execute_see_result(page, selectors, pointer) is True
        assert page.evaluate("window.__seeResultClicked") is True
        browser.close()


def test_profile_modal_dismissed_by_escape_before_action_click() -> None:
    selectors = browser_mod.load_selectors()
    html = """<!doctype html><html><body style="margin:0;height:100vh">
    <div data-testid="hero-seat-block" style="position:absolute;top:10px;left:10px;width:160px;height:60px">
      <div>60</div>
    </div>
    <section style="position:absolute;top:87%;left:50%;transform:translateX(-50%)">
      <button id="hero-fold" onclick="window.__heroFoldClicked=true">Fold</button>
    </section>
    <div id="profile-modal"
         style="position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:100;display:flex;align-items:center;justify-content:center">
      <div style="background:#111;padding:20px">
        <div>RATING</div>
        <button id="profile-close" onclick="window.__closeClicked=true">×</button>
      </div>
    </div>
    <script>
      window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          window.__escapePressed = true;
          document.getElementById('profile-modal').style.display = 'none';
        }
      });
    </script>
    </body></html>"""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.set_content(html)
        pointer = HumanPointer(page)
        assert execute_action(page, {"action": "fold"}, selectors, pointer) is True
        assert page.evaluate("window.__escapePressed") is True
        assert page.evaluate("window.__heroFoldClicked") is True
        assert page.locator("#profile-modal").is_visible() is False
        browser.close()


def test_multiline_call_and_allin_action_bar_extraction_and_click() -> None:
    """Multi-line/nested Call/All-In labels parse and are clickable."""
    selectors = browser_mod.load_selectors()
    html = """<!doctype html><html><body>
    <div data-testid="turn-indicator" class="turn-indicator active">Your turn</div>
    <div data-testid="hero-cards">
      <div class="card" data-card="Ah"></div><div class="card" data-card="Kd"></div>
    </div>
    <div data-testid="board-cards">
      <div class="card" data-card="Qs"></div><div class="card" data-card="Jh"></div>
      <div class="card" data-card="2c"></div>
    </div>
    <div data-testid="pot-amount">Pot: 100 BB</div>
    <div data-testid="to-call-amount">To call: 138 BB</div>
    <div id="actions" style="position: fixed; left: 50%; bottom: 12px; transform: translateX(-50%); display: flex; gap: 8px; z-index: 20;">
      <button id="fold" onclick="window.__clicked='fold'">Fold</button>
      <div id="call" tabindex="0" onclick="window.__clicked='call'">
        <span>Call</span><span>138</span>
      </div>
      <div id="allin" role="button" onclick="window.__clicked='allin'">
        <div>All-In<br>293</div>
      </div>
    </div>
    </body></html>"""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 900, "height": 600})
        page.set_content(html)
        snap = browser_mod.extract_snapshot(page, selectors)
        labels = [b["text"] for b in snap["visible_buttons"]]
        assert "Call 138" in labels and "All-In 293" in labels
        state = parse_game_state(snap)
        assert state.available_buttons == ["fold", "call", "raise"]
        pointer = HumanPointer(page)
        assert execute_action(page, {"action": "call"}, selectors, pointer) is True
        assert page.evaluate("window.__clicked") == "call"
        assert execute_action(
            page, {"action": "raise", "amount": 293}, selectors, pointer
        ) is True
        assert page.evaluate("window.__clicked") == "allin"
        browser.close()


def test_browser_extracts_opponent_seats_and_revealed_svg_cards() -> None:
    faces = json.loads((PROJECT_ROOT / "tests" / "fixtures" / "gambit_face_cards.json").read_text(encoding="utf-8"))
    card_back = "/assets/assets/poker/cards/card-back.53f2dffb3f07c154847390d1e134e71a.png"
    html = f"""<!doctype html><html><body>
<style>
  body {{ margin: 20px; font: 14px sans-serif; }}
  img {{ display: inline-block; width: 54px; height: 70px; }}
  div {{ min-height: 16px; }}
</style>
<div data-testid="board-cards">
  <div data-testid="board-card-0"><img src="{faces['Qh']}" alt=""></div>
  <div data-testid="board-card-1"><img src="{faces['6d']}" alt=""></div>
  <div data-testid="board-card-2"><img src="{faces['5s']}" alt=""></div>
</div>
<div data-testid="hero-seat-block">
  <div><div>ACTION</div></div>
  <div data-testid="seat-stack">198</div>
  <button data-testid="hero-cards-press" type="button">
    <img src="{faces['8d']}" alt=""><img src="{faces['9d']}" alt="">
  </button>
</div>
<div class="seat" id="opp-wendy">
  <span class="seat-name">Wendy</span>
  <span class="seat-status">RAISE</span>
  <div data-testid="seat-stack">200</div>
  <div><img src="{faces['Qh']}" alt=""><img src="{faces['8d']}" alt=""></div>
</div>
<div class="seat" id="opp-bobby">
  <span class="seat-name">Bobby</span>
  <span class="seat-status">FOLD</span>
  <div data-testid="seat-stack">150</div>
  <div><img src="{card_back}" alt=""><img src="{card_back}" alt=""></div>
</div>
<div id="actions">
  <div tabindex="0"><div>Fold</div></div>
  <div tabindex="0"><div>Check</div></div>
  <div tabindex="0"><div>Bet: 3</div></div>
</div>
</body></html>"""
    selectors = browser_mod.load_selectors()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.set_content(html, wait_until="domcontentloaded")
        state = parse_game_state(browser_mod.extract_snapshot(page, selectors))
        assert [(o.seat_name, o.status, o.revealed_cards) for o in state.opponents] == [
            ("Wendy", "RAISE", ["Qh", "8d"]),
            ("Bobby", "FOLD", []),
        ]
        browser.close()


def test_split_pot_badge_is_seat_status_not_bot_name() -> None:
    html = """<!doctype html><html><body>
    <div data-testid="hero-seat-block">
      <div><div>ACTION</div></div>
      <div data-testid="seat-stack">198</div>
    </div>
    <div class="seat" id="opp-wendy">
      <span class="seat-name">Wendy</span>
      <span class="seat-status">SPLIT POT</span>
      <div data-testid="seat-stack">200</div>
    </div>
    <div class="seat" id="opp-bobby">
      <div data-testid="seat-stack">150</div>
      <div>Bobby</div>
      <div>SPLIT</div>
    </div>
    </body></html>"""
    selectors = browser_mod.load_selectors()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.set_content(html, wait_until="domcontentloaded")
        state = parse_game_state(browser_mod.extract_snapshot(page, selectors))
        assert [(o.seat_name, o.status) for o in state.opponents] == [
            ("Wendy", "SPLIT"),
            ("Bobby", "SPLIT"),
        ]
        assert all(o.seat_name.upper() != "SPLIT" for o in state.opponents)
        browser.close()


def test_extracts_hidden_opacity_zero_svg_cards_from_five_showdown_seats() -> None:
    """Seat snippets from bot/dom_snapshot.html: SVG imgs are opacity:0."""
    fixture = json.loads(
        (PROJECT_ROOT / "tests" / "fixtures" / "gambit_showdown_snapshot.json").read_text(encoding="utf-8")
    )
    seats_html = []
    for idx, seat in enumerate(fixture["opponents"], start=2):
        cards = "".join(
            f'<div style="width:54px;height:71px"><img src="{info["attrs"]["src"]}" '
            'style="opacity:0;display:block;visibility:visible" alt=""></div>'
            for info in seat["card_infos"]
        )
        seats_html.append(
            f'<div class="seat">'
            f'<div data-testid="seat-stack">200</div>'
            f'<div>{seat["seat_name"]}</div>'
            f'<div>{seat["status"]}</div>'
            f'<div data-testid="opponent-cards-{idx}">{cards}</div>'
            f'</div>'
        )
    controls = "".join(
        f'<div tabindex="0"><div>{label}</div></div>' for label in ("Next Hand", "Share", "Review")
    )
    html = "<!doctype html><html><body>" + "".join(seats_html) + controls + "</body></html>"
    selectors = browser_mod.load_selectors()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.set_content(html, wait_until="domcontentloaded")
        snap = browser_mod.extract_snapshot(page, selectors)
        state = parse_game_state(snap)
        assert [(o.seat_name, o.status, o.revealed_cards) for o in state.opponents] == [
            ("Isabel", "FOLD", ["5c", "Ts"]),
            ("Pierre", "FOLD", ["9h", "Qc"]),
            ("Nora", "FOLD", ["Ks", "Qd"]),
            ("Jimmy", "WINNER", ["2c", "Ac"]),
            ("Luke", "FOLD", ["8c", "7d"]),
        ]
        assert state.post_hand is True and state.showdown is True
        assert state.next_hand_available is True
        browser.close()


def test_mock_table_renders_opponent_seats_and_revealed_cards(mock_server: MockGambitServer) -> None:
    selectors = browser_mod.load_selectors()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.goto(mock_server.url("flop"))
        page.evaluate(
            """() => window.__mock.set({
                opponents: [
                    {name: 'Wendy', status: 'RAISE', cards: ['Ah', 'Kd']},
                    {name: 'Bobby', status: 'FOLD', cards: []}
                ]
            })"""
        )
        snap = browser_mod.extract_snapshot(page, selectors)
        state = parse_game_state(snap)
        assert [(o.seat_name, o.status, o.revealed_cards) for o in state.opponents] == [
            ("Wendy", "RAISE", ["Ah", "Kd"]),
            ("Bobby", "FOLD", []),
        ]
        assert [b["text"] for b in snap["visible_buttons"]] == ["Fold", "Call 50", "Raise"]
        browser.close()


# ---------------------------------------------------------------------------
# 2. --dry-run
# ---------------------------------------------------------------------------

def test_dry_run_reads_table_computes_exact_action_and_never_clicks(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    res = run_bot(
        "--dry-run", "--once", "--url", mock_server.url("flop"),
        "--bot-type", "calling_station", "--opponents", "1", "--seed", "7",
        "--json", "--poll-ms", "100", profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out

    exp = expected_decision(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50, ["fold", "call", "raise"])
    assert exp["action"] == "raise" and exp["amount"] == 55.0
    assert exp["exploit"]["action"] == "Value Bet 50%–60% Pot"

    hud = (
        f"[FLOP] Hero: Ah Kd | Board: Qs Jh 2c | Stack: 500 bb | SPR: 10.0 | "
        f"Eq: {exp['equity_pct']:.1f}% vs Req: {exp['required_equity_pct']:.1f}% | "
        "Action: RAISE 55.0 chips (27.5 bb) (DRY-RUN)"
    )
    assert hud in out, out
    assert "vs Gambit Bot [" in out and ") · Strong · 55–74%" in out
    assert "+EV Call" in out
    assert "Playbook: Value Bet 50%–60% Pot [Medium, 55% pot; bluff: Zero]" in out
    assert "Why: " + exp["reasoning"] in out

    records = parse_json_lines(out)
    assert len(records) == 1 and records[0]["mode"] == "dry-run"
    dec, st = records[0]["decision"], records[0]["state"]
    assert dec["action"] == exp["action"] and dec["amount"] == exp["amount"]
    assert dec["equity_pct"] == exp["equity_pct"] and dec["ev_bb"] == exp["ev_bb"]
    assert dec["verdict"] == exp["verdict"] and dec["fingerprint"] == exp["fingerprint"]
    assert dec["exploit"] == EXPLOIT_MATRIX["calling_station"]["Flop"]["strong"]
    assert dec["iterations"] == 2500
    assert st == {
        "hero_cards": ["Ah", "Kd"], "board_cards": ["Qs", "Jh", "2c"], "pot": 100.0, "to_call": 50.0,
        "hero_stack": 1000.0, "big_blind": 2.0,
        "post_hand": False, "showdown": False, "next_hand_available": False,
        "see_result_available": False, "rebuy_prompt_visible": False, "rebuy_available": False,
        "available_buttons": ["fold", "call", "raise"], "turn_indicator_active": True, "is_hero_turn": True,
        "street": "Flop", "fingerprint": exp["fingerprint"], "issues": [], "valid": True,
    }

    # Nothing was clicked: no telemetry, no live marker in the log.
    assert "[live]" not in out and "clicked" not in out
    assert mock_server.snapshot_actions() == []
    assert "auto-player finished; browser closed" in out


def test_see_result_selector_and_click_reveals_all_opponents(mock_server: MockGambitServer) -> None:
    selectors = browser_mod.load_selectors()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.goto(mock_server.url("showdown_see_result"))

        snap = browser_mod.extract_snapshot(page, selectors)
        assert snap["see_result_available"] is True
        assert snap["see_result"]["visible"] is True
        assert snap["see_result"]["text"] == "See Result"
        state = parse_game_state(snap)
        assert state.see_result_available is True
        assert state.next_hand_available is False
        assert all(not seat.revealed_cards for seat in state.opponents)

        # Clicking See Result reveals every seated opponent's cards and Next Hand.
        loc = page.locator(selectors["btn_see_result"])
        visible_idx = next(i for i in range(loc.count()) if loc.nth(i).is_visible())
        loc.nth(visible_idx).click()
        page.wait_for_function(
            "() => !document.getElementById('btn-see-result') || document.getElementById('btn-see-result').hidden"
        )
        snap2 = browser_mod.extract_snapshot(page, selectors)
        assert snap2["see_result_available"] is False
        assert snap2["next_hand"]["visible"] is True
        state2 = parse_game_state(snap2)
        assert state2.next_hand_available is True
        revealed = {
            seat.seat_name: tuple(seat.revealed_cards)
            for seat in state2.opponents
            if seat.seat_name
        }
        assert revealed == {
            "Isabel": ("5c", "Ts"),
            "Pierre": ("9h", "Qc"),
            "Nora": ("Ks", "Qd"),
            "Jimmy": ("2c", "Ac"),
            "Luke": ("8c", "7d"),
        }
        browser.close()


def test_showdown_dry_run_logs_all_revealed_hands_and_would_click_next_hand(
    mock_server: MockGambitServer, tmp_path: Path
) -> None:
    mock_server.reset()
    res = run_bot(
        "--dry-run", "--once", "--url", mock_server.url("showdown"),
        "--json", "--poll-ms", "100", profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert "[SHOWDOWN] Revealed hands:" in out
    for expected in (
        "Isabel 5c Ts (FOLD)",
        "Pierre 9h Qc (FOLD)",
        "Nora Ks Qd (FOLD)",
        "Jimmy 2c Ac (WINNER)",
        "Luke 8c 7d (FOLD)",
    ):
        assert expected in out, (expected, out)
    assert "[SHOWDOWN] Would click Next Hand (DRY-RUN)" in out
    assert mock_server.snapshot_actions() == []
    records = parse_json_lines(out)
    assert any(r.get("event") == "showdown" for r in records)
    assert any(r.get("event") == "next_hand" and r.get("clicked") is False for r in records)


def test_dry_run_learned_profile_overrides_static_bot_type(
    mock_server: MockGambitServer, tmp_path: Path
) -> None:
    profile_dir = profile(tmp_path, "prof_auto")
    profiles_path = profile_dir.parent / (profile_dir.name + "_bot_profiles.json")
    profiler = BotProfiler(profiles_path)
    # Nine prior hands + the hand observed on this run reach the 10-hand
    # threshold and classify the mock's default bot as a LAG.
    for _ in range(9):
        profiler.record_hand(
            "Gambit Bot", vpip=True, aggressive=True, bets_raises=3, calls=1, save=False,
        )
    profiler.save()
    res = run_bot(
        "--dry-run", "--once", "--url", mock_server.url("flop"),
        "--bot-type", "calling_station", "--seed", "7", "--json", "--poll-ms", "100",
        profile_dir=profile_dir,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert (
        "vs Gambit Bot [█░░░░░░░░░ 14% Cold] · LAG "
        "(10h, 0 rev | VPIP 90% AF 2.7 Bluff 0%)"
    ) in out
    records = parse_json_lines(out)
    assert len(records) == 1
    dec = records[0]["decision"]
    assert dec["bot_type"] == "lag"
    assert dec["exploit"] == EXPLOIT_MATRIX["lag"]["Flop"]["strong"]
    # The run persisted updated observation counters to the isolated file.
    reloaded = BotProfiler(profiles_path)
    assert reloaded.get("Gambit Bot")["hands_seen"] == 10
    assert reloaded.get("Gambit Bot")["calls"] == 10


def test_dry_run_no_auto_profile_keeps_static_bot_type(
    mock_server: MockGambitServer, tmp_path: Path
) -> None:
    profile_dir = profile(tmp_path, "prof_auto_off")
    profiles_path = profile_dir.parent / (profile_dir.name + "_bot_profiles.json")
    profiler = BotProfiler(profiles_path)
    for _ in range(10):
        profiler.record_hand(
            "Gambit Bot", vpip=True, aggressive=True, bets_raises=10, calls=5, save=False,
        )
    profiler.save()
    res = run_bot(
        "--dry-run", "--once", "--url", mock_server.url("flop"),
        "--bot-type", "calling_station", "--no-auto-profile", "--seed", "7", "--json",
        "--poll-ms", "100", profile_dir=profile_dir,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert "learned:" not in out and "vs Calling Station · Strong" in out
    assert parse_json_lines(out)[0]["decision"]["bot_type"] == "calling_station"


def test_dry_run_default_mode_and_bot_type_switch(mock_server: MockGambitServer, tmp_path: Path) -> None:
    # Omitting --dry-run/--live must default to dry-run. LAG turns the same flop
    # into a Check-Call line: with a bet to call and a call button, that is CALL.
    res = run_bot(
        "--once", "--url", mock_server.url("flop"), "--bot-type", "lag", "--seed", "7",
        "--json", "--poll-ms", "100", profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "mode: DRY-RUN (default)" in out and "bot: LAG (lag)" in out
    exp = expected_decision(["Ah", "Kd"], ["Qs", "Jh", "2c"], 100, 50, ALL_BUTTONS, bot="lag")
    assert exp["action"] == "call"
    assert f"Action: CALL (DRY-RUN)" in out
    assert "Playbook: Check-Call / Value-Raise" in out
    assert "vs Gambit Bot [" in out and "· LAG (1h, 0 rev | VPIP 0% AF 0.0 Bluff 0%) · Strong · 55–74%" in out
    rec = parse_json_lines(out)[0]
    assert rec["decision"]["action"] == "call" and rec["decision"]["exploit"]["action"] == "Check-Call / Value-Raise"
    assert mock_server.snapshot_actions() == []


def test_dry_run_waits_when_not_hero_turn_and_sigint_exits_cleanly(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--dry-run", "--url", mock_server.url("wait"), "--poll-ms", "100", "--seed", "7",
        profile_dir=profile(tmp_path),
    )
    try:
        time.sleep(2.5)
        assert bot.proc.poll() is None, "bot should keep polling while it is not hero's turn"
        assert mock_server.snapshot_actions() == []
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "[wait] waiting for hero turn" in out
    assert "indicator=False" in out and "buttons=none" in out
    assert "Action:" not in out  # no HUD line was produced
    assert "interrupted; browser closed and profile saved cleanly" in out
    assert mock_server.snapshot_actions() == []


# ---------------------------------------------------------------------------
# 3. --live
# ---------------------------------------------------------------------------

def test_live_waits_clicks_once_and_never_double_clicks_same_fingerprint(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--url", mock_server.url("flop"), "--bot-type", "calling_station",
        "--seed", "7", "--poll-ms", "100", profile_dir=profile(tmp_path),
    )
    try:
        actions = mock_server.wait_for_actions(1, timeout=40)
        first = actions[0]
        assert first["action"] == "raise" and first["amount"] == 55.0
        assert first["pot"] == 100 and first["to_call"] == 50
        assert first["hero"] == ["Ah", "Kd"] and first["board"] == ["Qs", "Jh", "2c"]
        assert first["seq"] == 1

        # Human-like delay: the click cannot arrive instantly after the page loads.
        elapsed_from_launch = first["_received_at"] - bot.started_at
        assert elapsed_from_launch >= HUMAN_DELAY_RANGE[0], f"click after only {elapsed_from_launch:.2f}s"
        assert elapsed_from_launch <= HUMAN_DELAY_RANGE[1] + 15.0, f"click took {elapsed_from_launch:.2f}s"

        # The mock is "sticky": state and buttons are unchanged after the click.
        # Wait longer than the maximum human delay; the fingerprint guard must hold.
        time.sleep(HUMAN_DELAY_RANGE[1] + 1.2)
        assert len(mock_server.snapshot_actions()) == 1, mock_server.snapshot_actions()
        assert bot.proc.poll() is None, "bot should still be polling for the next turn"

        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "Action: RAISE 55.0 chips (27.5 bb) (LIVE)" in out
    assert out.count("[live] clicked RAISE 55.0 chips (27.5 bb)") == 1
    assert "[wait] holding turn " in out
    assert "interrupted; browser closed and profile saved cleanly" in out


def test_live_advances_flop_turn_river_fold_with_human_delay(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--url", mock_server.url("flop", remote=True), "--seed", "7", "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    try:
        # Turn 1: flop, value bet -> raise 55.0
        a1 = mock_server.wait_for_actions(1, timeout=40)[0]
        assert (a1["action"], a1["amount"], a1["seq"]) == ("raise", 55.0, 1)

        # Turn 2: the table advances to the turn, checked to, pot 390 -> thin value 152.1
        t0 = time.time()
        mock_server.set_state(TURN_STATE)
        a2 = mock_server.wait_for_actions(2, timeout=30)[1]
        assert (a2["action"], a2["amount"], a2["seq"]) == ("raise", 152.1, 2)
        assert a2["hero"] == ["Ah", "Kd"] and a2["board"] == ["Qs", "Jh", "2c", "9d"]
        delay2 = a2["_received_at"] - t0
        assert HUMAN_DELAY_RANGE[0] <= delay2 <= HUMAN_DELAY_RANGE[1] + 4.0, f"turn delay {delay2:.2f}s"

        # Turn 3: river, weak hand, checked to -> never fold a free check -> check
        t1 = time.time()
        mock_server.set_state(RIVER_STATE)
        a3 = mock_server.wait_for_actions(3, timeout=30)[2]
        assert (a3["action"], a3["amount"], a3["seq"]) == ("check", None, 3)
        delay3 = a3["_received_at"] - t1
        assert HUMAN_DELAY_RANGE[0] <= delay3 <= HUMAN_DELAY_RANGE[1] + 4.0, f"river delay {delay3:.2f}s"

        # Turn 4: same river card but now facing a 300 bet into 250 -> -EV fold -> fold
        t2 = time.time()
        mock_server.set_state(FOLD_STATE)
        a4 = mock_server.wait_for_actions(4, timeout=30)[3]
        assert (a4["action"], a4["amount"], a4["seq"]) == ("fold", None, 4)
        delay4 = a4["_received_at"] - t2
        assert HUMAN_DELAY_RANGE[0] <= delay4 <= HUMAN_DELAY_RANGE[1] + 4.0, f"fold delay {delay4:.2f}s"

        # Sticky table again: nothing further may be clicked.
        time.sleep(HUMAN_DELAY_RANGE[1] + 1.0)
        assert len(mock_server.snapshot_actions()) == 4, mock_server.snapshot_actions()

        rc, out = bot.interrupt()
    finally:
        bot.kill()

    assert rc == 0, out
    assert "Traceback" not in out
    assert "Action: RAISE 55.0 chips (27.5 bb) (LIVE)" in out
    assert "Action: RAISE 152.1 chips (76.0 bb) (LIVE)" in out
    assert "Action: CHECK (LIVE)" in out
    assert "Action: FOLD (LIVE)" in out
    assert "[FLOP] Hero: Ah Kd | Board: Qs Jh 2c" in out
    assert "[TURN] Hero: Ah Kd | Board: Qs Jh 2c 9d | Stack: 500 bb | SPR: 2.6 | Eq: " in out
    assert "[RIVER] Hero: 7c 2d | Board: As Ks Qh 9d 4c | Stack: 500 bb | SPR: 4.0 | Eq: " in out
    assert out.count("[live] clicked") == 4
    # calling_station never bluffs; the river check carries the free-check note
    assert "free check kept (never fold when check is free)" in out
    assert "Playbook: Give Up / Fold to Any Bet" in out


def test_live_raise_then_confirm_two_step_flow(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--once", "--url", mock_server.url("raise_confirm"), "--seed", "7", "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    try:
        a1 = mock_server.wait_for_actions(1, timeout=40)[0]
        out, _ = bot.proc.communicate(timeout=20)
    finally:
        bot.kill()
    assert bot.proc.returncode == 0, out
    assert (a1["action"], a1["amount"]) == ("raise", 55.0)
    assert "Traceback" not in out
    assert out.count("[live] clicked RAISE 55.0 chips (27.5 bb)") == 1
    time.sleep(0.5)
    assert len(mock_server.snapshot_actions()) == 1


def test_live_mixed_card_notations_and_noisy_amount_labels(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--once", "--url", mock_server.url("text_cards"), "--seed", "7", "--json",
        "--poll-ms", "100", profile_dir=profile(tmp_path),
    )
    try:
        a1 = mock_server.wait_for_actions(1, timeout=40)[0]
        out, _ = bot.proc.communicate(timeout=20)
    finally:
        bot.kill()
    assert bot.proc.returncode == 0, out
    exp = expected_decision(["As", "Th"], ["Qs", "Jh", "2c"], 1250.5, 100, ["fold", "call", "raise"])
    assert exp["tier"] == "strong" and exp["action"] == "raise"
    assert exp["amount"] == round(1250.5 * 0.55, 1) == 687.8
    assert f"Hero: As Th | Board: Qs Jh 2c | Stack: 500 bb | SPR: 0.8 | Eq: {exp['equity_pct']:.1f}% vs Req: 7.4% | Action: RAISE 687.8 chips (343.9 bb) (LIVE)" in out
    rec = parse_json_lines(out)[0]
    assert rec["state"]["hero_cards"] == ["As", "Th"]
    assert rec["state"]["board_cards"] == ["Qs", "Jh", "2c"]
    assert rec["state"]["pot"] == 1250.5 and rec["state"]["to_call"] == 100.0
    assert (a1["action"], a1["amount"], a1["pot"], a1["to_call"]) == ("raise", 687.8, 1250.5, 100)
    assert out.count("[live] clicked") == 1


def test_live_falls_back_to_call_when_raise_button_missing(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--once", "--url", mock_server.url("no_raise"), "--seed", "7", "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    try:
        a1 = mock_server.wait_for_actions(1, timeout=40)[0]
        out, _ = bot.proc.communicate(timeout=20)
    finally:
        bot.kill()
    assert bot.proc.returncode == 0, out
    assert (a1["action"], a1["amount"]) == ("call", None)
    assert "raise button unavailable -> call" in out
    assert "[live] clicked CALL" in out
    assert out.count("[live] clicked") == 1


def test_live_refuses_to_act_when_only_fold_exists_on_a_free_check(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--url", mock_server.url("fold_only_free"), "--seed", "7", "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    try:
        time.sleep(2.5)
        assert mock_server.snapshot_actions() == [], "bot must never click Fold when the check is free"
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "Action: NONE (LIVE)" in out
    assert "no safe action for this state; skipping without clicking" in out
    assert "free check but no check button present; refusing to fold" in out
    assert "[live] clicked" not in out
    assert mock_server.snapshot_actions() == []


def test_showdown_live_clicks_next_hand_once_after_delay(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    res = run_bot(
        "--live", "--once", "--url", mock_server.url("showdown"),
        "--poll-ms", "100", "--seed", "7", profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert "[SHOWDOWN] Revealed hands:" in out
    assert "Jimmy 2c Ac (WINNER)" in out
    assert "[SHOWDOWN] clicked Next Hand" in out
    actions = mock_server.snapshot_actions()
    assert [a["action"] for a in actions] == ["next-hand"]


def test_showdown_live_clicks_see_result_waits_for_reveal_then_next_hand(
    mock_server: MockGambitServer, tmp_path: Path
) -> None:
    mock_server.reset()
    profile_dir = profile(tmp_path)
    profiles_path = tmp_path / "profiles.json"
    res = run_bot(
        "--live", "--once", "--url", mock_server.url("showdown_see_result"),
        "--poll-ms", "100", "--seed", "7",
        "--profiles-path", str(profiles_path), profile_dir=profile_dir,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert "[SHOWDOWN] clicked See Result" in out
    assert "[SHOWDOWN] Revealed hands:" in out
    for expected in (
        "Isabel 5c Ts (FOLD)",
        "Pierre 9h Qc (FOLD)",
        "Nora Ks Qd (FOLD)",
        "Jimmy 2c Ac (WINNER)",
        "Luke 8c 7d (FOLD)",
    ):
        assert expected in out, (expected, out)
    assert "[SHOWDOWN] clicked Next Hand" in out
    actions = mock_server.snapshot_actions()
    assert [a["action"] for a in actions] == ["see-result", "next-hand"]
    assert actions[0]["_received_at"] <= actions[1]["_received_at"]
    reloaded = BotProfiler(profiles_path)
    for name in ("Isabel", "Pierre", "Nora", "Jimmy", "Luke"):
        assert reloaded.get(name)["revealed_hands_count"] == 1, name


def test_live_waits_when_turn_indicator_is_inactive(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--url", mock_server.url("wait"), "--seed", "7", "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    try:
        time.sleep(2.2)
        assert mock_server.snapshot_actions() == []
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "[wait] waiting for hero turn (indicator=False, buttons=none, street=Flop)" in out
    assert "Action:" not in out and "[live] clicked" not in out


# ---------------------------------------------------------------------------
# 3b. Auto-rebuy
# ---------------------------------------------------------------------------

def test_rebuy_dry_run_logs_without_clicking(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    res = run_bot(
        "--dry-run", "--once", "--url", mock_server.url("bust"), "--poll-ms", "100",
        profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    assert "[REBUY] Detected bust/rebuy prompt -> would click REBUY (DRY-RUN)" in out
    assert "[live] clicked" not in out
    assert mock_server.snapshot_actions() == []


def test_rebuy_live_clicks_rebuy_with_human_delay(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--url", mock_server.url("bust"), "--poll-ms", "100", "--seed", "7",
        profile_dir=profile(tmp_path),
    )
    try:
        actions = mock_server.wait_for_actions(1, timeout=40)
        first = actions[0]
        assert first["action"] == "rebuy"
        elapsed = first["_received_at"] - bot.started_at
        assert elapsed >= REBUY_DELAY_RANGE[0], f"rebuy clicked after only {elapsed:.2f}s"
        assert elapsed <= REBUY_DELAY_RANGE[1] + 15.0, f"rebuy click took {elapsed:.2f}s"
        # The mock modal closes and restores the stack after the click.
        time.sleep(1.0)
        assert len(mock_server.snapshot_actions()) == 1
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "[REBUY] clicked REBUY (rebuy 1/10)" in out
    assert "cooling down 10s" in out


def test_rebuy_live_clicks_confirmation_modal_when_present(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    res = run_bot(
        "--live", "--once", "--url", mock_server.url("bust_confirm"), "--poll-ms", "100", "--seed", "7",
        profile_dir=profile(tmp_path),
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Traceback" not in out
    actions = mock_server.snapshot_actions()
    assert [a["action"] for a in actions] == ["rebuy", "rebuy-confirm"]
    assert out.count("[REBUY] clicked REBUY (rebuy 1/10)") == 1


def test_rebuy_live_respects_max_rebuys_on_sticky_modal(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--max-rebuys", "1", "--url", mock_server.url("bust_sticky"),
        "--poll-ms", "100", "--seed", "7", profile_dir=profile(tmp_path),
    )
    try:
        actions = mock_server.wait_for_actions(1, timeout=40)
        assert actions[0]["action"] == "rebuy"
        time.sleep(1.8)
        assert len(mock_server.snapshot_actions()) == 1, "max-rebuys must block a second click"
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "[REBUY] clicked REBUY (rebuy 1/1)" in out
    assert "[REBUY] maximum rebuys reached (1/1); not clicking" in out


def test_rebuy_live_no_auto_rebuy_never_clicks(mock_server: MockGambitServer, tmp_path: Path) -> None:
    mock_server.reset()
    bot = RunningBot(
        "--live", "--no-auto-rebuy", "--url", mock_server.url("bust_sticky"),
        "--poll-ms", "100", "--seed", "7", profile_dir=profile(tmp_path),
    )
    try:
        time.sleep(REBUY_DELAY_RANGE[1] + 0.4)
        assert mock_server.snapshot_actions() == [], "--no-auto-rebuy must never click Rebuy"
        rc, out = bot.interrupt()
    finally:
        bot.kill()
    assert rc == 0, out
    assert "Traceback" not in out
    assert "auto-rebuy disabled (--no-auto-rebuy)" in out
    assert "[REBUY] clicked" not in out


# ---------------------------------------------------------------------------
# 4. --inspect
# ---------------------------------------------------------------------------

def test_inspect_writes_dom_snapshot_and_summary(mock_server: MockGambitServer, tmp_path: Path) -> None:
    snap_path = browser_mod.DOM_SNAPSHOT_PATH
    sum_path = browser_mod.DOM_SUMMARY_PATH
    backup = {p: (p.read_bytes() if p.exists() else None) for p in (snap_path, sum_path)}
    try:
        res = run_bot("--inspect", "--url", mock_server.url("flop"), profile_dir=profile(tmp_path), input_text="\n")
        out = res.stdout + res.stderr
        assert res.returncode == 0, out
        assert "Log in, sit at a Play Bots table, and press ENTER to capture DOM snapshot..." in out
        assert "Traceback" not in out
        assert snap_path.exists() and sum_path.exists()

        html = snap_path.read_text(encoding="utf-8")
        assert "Gambit Play Bots" in html and 'data-testid="hero-cards"' in html
        assert 'data-card="Ah"' in html and "btn-raise" in html

        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        assert summary["captured_at"].endswith("Z")
        assert summary["url"] == mock_server.url("flop")
        assert summary["title"] == "Gambit Play Bots — Mock Table"
        texts = [b["text"] for b in summary["visible_buttons"]]
        assert texts == ["Fold", "Call 50", "Raise"]
        raise_btn = next(b for b in summary["visible_buttons"] if b["text"] == "Raise")
        assert raise_btn["tag"] == "BUTTON" and raise_btn["id"] == "btn-raise"
        assert raise_btn["data_testid"] == "btn-raise" and raise_btn["data_action"] == "raise"
        assert raise_btn["aria_label"] == "" and isinstance(raise_btn["classes"], list)
        assert "btn" in raise_btn["classes"] and "btn-raise" in raise_btn["classes"]

        card_cards = {c["attrs"].get("data-card") for c in summary["card_elements"] if c["attrs"].get("data-card")}
        assert {"Ah", "Kd", "Qs", "Jh", "2c"} <= card_cards
        pot_texts = [c["text"] for c in summary["pot_bet_elements"]]
        assert "Pot: 100 BB" in pot_texts and "To call: 50 BB" in pot_texts
        counts = summary["counts"]
        assert counts["visible_buttons"] == len(summary["visible_buttons"]) == 3
        assert counts["card_elements"] == len(summary["card_elements"]) >= 5
        assert counts["pot_bet_elements"] == len(summary["pot_bet_elements"]) >= 2
        assert "visible buttons: 3" in out and "HTML snapshot" in out and "DOM summary" in out
    finally:
        for p, data in backup.items():
            if data is None:
                if p.exists():
                    p.unlink()
            else:
                p.write_bytes(data)


def test_inspect_cancelled_when_stdin_closes(mock_server: MockGambitServer, tmp_path: Path) -> None:
    snap_path = browser_mod.DOM_SNAPSHOT_PATH
    sum_path = browser_mod.DOM_SUMMARY_PATH
    existed = {p: p.exists() for p in (snap_path, sum_path)}
    res = run_bot("--inspect", "--url", mock_server.url("flop"), profile_dir=profile(tmp_path), input_text="")
    out = res.stdout + res.stderr
    assert res.returncode == 1, out
    assert "capture cancelled" in out and "Traceback" not in out
    # No fresh capture was written by the cancelled run.
    for p in (snap_path, sum_path):
        if not existed[p]:
            assert not p.exists()


def test_inspect_loop_captures_on_enter_until_q_or_ctrl_c(mock_server: MockGambitServer, tmp_path: Path) -> None:
    # Pure inspect_mode loop with injected answers: ENTER captures repeatedly,
    # q + ENTER closes, and the browser stays alive between captures.
    answers = iter(["", "", "q"])
    questions: list[str] = []

    def fake_input(question: str) -> str:
        questions.append(question)
        return next(answers)

    out_dir = tmp_path / "inspections"
    result = browser_mod.inspect_mode(
        mock_server.url("flop"),
        headless=True,
        profile_dir=profile(tmp_path),
        output_dir=out_dir,
        input_fn=fake_input,
    )
    assert result["cancelled"] is False and result["interrupted"] is False
    assert result["captures"] == 2
    assert questions[0] == "Log in, sit at a Play Bots table, and press ENTER to capture DOM snapshot..."
    assert questions[1].startswith("Press ENTER to capture a fresh snapshot")
    assert questions[2] == questions[1]
    assert (out_dir / "dom_snapshot.html").exists() and (out_dir / "dom_summary.json").exists()
    assert result["snapshot_path"] == str(out_dir / "dom_snapshot.html")
    assert json.loads((out_dir / "dom_summary.json").read_text(encoding="utf-8"))["title"] == "Gambit Play Bots — Mock Table"

    # Ctrl+C at the prompt closes cleanly without marking the run cancelled.
    def raise_interrupt(question: str) -> str:
        raise KeyboardInterrupt

    result = browser_mod.inspect_mode(
        mock_server.url("flop"),
        headless=True,
        profile_dir=profile(tmp_path, "prof_int"),
        output_dir=out_dir,
        input_fn=raise_interrupt,
    )
    assert result["cancelled"] is False and result["interrupted"] is True and result["captures"] == 0

    # Subprocess CLI loop: two ENTERs (fresh capture each) then q + ENTER exits 0.
    snap_path = browser_mod.DOM_SNAPSHOT_PATH
    sum_path = browser_mod.DOM_SUMMARY_PATH
    backup = {p: (p.read_bytes() if p.exists() else None) for p in (snap_path, sum_path)}
    try:
        res = run_bot(
            "--inspect", "--url", mock_server.url("flop"), profile_dir=profile(tmp_path, "prof_cli"),
            input_text="\n\nq\n",
        )
        out = res.stdout + res.stderr
        assert res.returncode == 0, out
        assert "Traceback" not in out
        assert out.count("[ok] HTML snapshot") == 2
        assert out.count("[ok] DOM summary") == 2
        assert "closing browser (q received)" in out
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        assert summary["counts"]["visible_buttons"] == 3
        assert "Gambit Play Bots" in snap_path.read_text(encoding="utf-8")
    finally:
        for p, data in backup.items():
            if data is None:
                if p.exists():
                    p.unlink()
            else:
                p.write_bytes(data)


# ---------------------------------------------------------------------------
# 5. Browser helpers + run_bot.sh
# ---------------------------------------------------------------------------

def test_browser_defaults_headed_persistent_profile_and_selector_config(tmp_path: Path, monkeypatch) -> None:
    selectors = browser_mod.load_selectors()
    for key in browser_mod.REQUIRED_SELECTOR_KEYS:
        assert isinstance(selectors[key], str)
    assert json.loads(browser_mod.SELECTORS_PATH.read_text(encoding="utf-8"))["btn_raise"] == selectors["btn_raise"]
    on_disk = json.loads(browser_mod.SELECTORS_PATH.read_text(encoding="utf-8"))
    for key in browser_mod.REQUIRED_SELECTOR_KEYS:
        assert key in on_disk

    # resolve_url: empty -> blank tab; existing local path -> file:// URI; http kept
    assert browser_mod.resolve_url("") == "about:blank"
    assert browser_mod.resolve_url(None) == "about:blank"
    assert browser_mod.resolve_url("http://example.test/table") == "http://example.test/table"
    assert browser_mod.resolve_url(str(MOCK_HTML)) == MOCK_HTML.resolve().as_uri()
    assert browser_mod.resolve_url("tests/mock_gambit.html") == MOCK_HTML.resolve().as_uri()

    # default persistent profile is ./brave_profile under the project root
    monkeypatch.delenv("GAMBIT_BOT_PROFILE_DIR", raising=False)
    monkeypatch.delenv("GAMBIT_BOT_HEADLESS", raising=False)
    monkeypatch.delenv("GAMBIT_BOT_BROWSER_PATH", raising=False)
    assert browser_mod.profile_dir_for(None) == PROJECT_ROOT / "brave_profile"
    assert browser_mod.profile_dir_for(str(tmp_path / "custom")) == (tmp_path / "custom").resolve()
    monkeypatch.setenv("GAMBIT_BOT_PROFILE_DIR", str(tmp_path / "from_env"))
    assert browser_mod.profile_dir_for(None) == (tmp_path / "from_env").resolve()

    # Brave auto-detection order + explicit override validation
    monkeypatch.setattr(browser_mod, "detect_brave", lambda: "/usr/bin/brave")
    assert browser_mod.resolve_browser_path(None, headless=False) == "/usr/bin/brave"
    assert browser_mod.resolve_browser_path(None, headless=True) == "/usr/bin/brave"
    fake_browser = tmp_path / "my-brave"
    fake_browser.write_text("#!/bin/sh\n", encoding="utf-8")
    assert browser_mod.resolve_browser_path(str(fake_browser)) == str(fake_browser)
    with pytest.raises(FileNotFoundError):
        browser_mod.resolve_browser_path(str(tmp_path / "does-not-exist"))
    # Missing Brave: headed raises a clear error; headless falls back to Chromium.
    monkeypatch.setattr(browser_mod, "detect_brave", lambda: None)
    with pytest.raises(RuntimeError, match="Brave browser not found"):
        browser_mod.resolve_browser_path(None, headless=False)
    assert browser_mod.resolve_browser_path(None, headless=True) is None
    monkeypatch.setattr(browser_mod, "detect_brave", lambda: "/usr/bin/brave")

    # launch_context forwards Brave executable + persistent dir + headed default
    calls: dict = {}

    class FakeContext:
        def set_default_timeout(self, value):
            calls["default_timeout"] = value

        def set_default_navigation_timeout(self, value):
            calls["nav_timeout"] = value

    class FakeChromium:
        def launch_persistent_context(self, user_data_dir, **kwargs):
            calls["dir"] = user_data_dir
            calls["kwargs"] = kwargs
            return FakeContext()

    class FakePlaywright:
        chromium = FakeChromium()

    browser_mod.launch_context(FakePlaywright(), profile_dir=tmp_path / "prof")
    assert calls["dir"] == str((tmp_path / "prof").resolve())
    assert calls["kwargs"]["headless"] is False  # headed by default (cookies persist via profile)
    assert calls["kwargs"]["executable_path"] == "/usr/bin/brave"
    # Automation tells are suppressed for Google OAuth.
    assert calls["kwargs"]["ignore_default_args"] == ["--enable-automation"]
    assert "--disable-blink-features=AutomationControlled" in calls["kwargs"]["args"]

    # --browser-path overrides the auto-detected Brave binary
    browser_mod.launch_context(FakePlaywright(), profile_dir=tmp_path / "prof", browser_path=fake_browser)
    assert calls["kwargs"]["executable_path"] == str(fake_browser)

    monkeypatch.setenv("GAMBIT_BOT_HEADLESS", "1")
    browser_mod.launch_context(FakePlaywright(), profile_dir=tmp_path / "prof")
    assert calls["kwargs"]["headless"] is True
    assert calls["kwargs"]["executable_path"] == "/usr/bin/brave"

    # Headless + no Brave falls back to bundled Chromium (no executable_path).
    monkeypatch.setattr(browser_mod, "detect_brave", lambda: None)
    calls.pop("kwargs", None)
    browser_mod.launch_context(FakePlaywright(), profile_dir=tmp_path / "prof")
    assert calls["kwargs"]["headless"] is True
    assert "executable_path" not in calls["kwargs"]
    monkeypatch.setattr(browser_mod, "detect_brave", lambda: "/usr/bin/brave")

    # corrupt selectors file falls back to built-ins instead of crashing
    bad = tmp_path / "selectors.json"
    bad.write_text("{not json", encoding="utf-8")
    fallback = browser_mod.load_selectors(bad)
    assert fallback["btn_raise"] == browser_mod._BUILTIN_SELECTORS["btn_raise"]
    assert browser_mod.load_selectors(tmp_path / "missing.json")["turn_indicator"]


def test_persistent_context_keeps_storage_between_launches(mock_server: MockGambitServer, tmp_path: Path) -> None:
    profile_dir = tmp_path / "persist_profile"
    with sync_playwright() as p:
        ctx = browser_mod.launch_context(p, headless=True, profile_dir=profile_dir)
        page = browser_mod.first_page(ctx)
        page.goto(mock_server.url("flop"))
        page.evaluate("localStorage.setItem('gambit_session', 'cookie-123')")
        ctx.add_cookies([
            {"name": "gambit_login", "value": "yes", "domain": "127.0.0.1", "path": "/",
             "expires": time.time() + 3600, "httpOnly": False, "secure": False},
        ])
        assert any(c["name"] == "gambit_login" for c in ctx.cookies())
        ctx.close()

        ctx2 = browser_mod.launch_context(p, headless=True, profile_dir=profile_dir)
        page2 = browser_mod.first_page(ctx2)
        page2.goto(mock_server.url("flop"))
        assert page2.evaluate("localStorage.getItem('gambit_session')") == "cookie-123"
        assert any(c["name"] == "gambit_login" for c in ctx2.cookies())
        ctx2.close()
    assert profile_dir.exists() and any(profile_dir.iterdir()), "profile directory should contain Chromium data"


def test_run_bot_sh_is_executable_and_forwards_arguments() -> None:
    script = PROJECT_ROOT / "run_bot.sh"
    assert script.exists() and os.access(script, os.X_OK), "run_bot.sh must be executable"
    body = script.read_text(encoding="utf-8")
    assert body.startswith("#!/usr/bin/env bash")
    assert 'source venv/bin/activate' in body
    assert 'exec python -m bot.autoplayer "$@"' in body
    res = subprocess.run([str(script), "--help"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=30)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    for flag in (
        "--inspect", "--dry-run", "--live", "--bot-type", "--opponents", "--poll-ms", "--url",
        "--browser-path", "--auto-rebuy", "--no-auto-rebuy", "--max-rebuys",
        "--auto-profile", "--no-auto-profile", "--profiles-path",
    ):
        assert flag in out, f"{flag} missing from run_bot.sh --help"
    assert "--dry-run" in out and "default" in out.lower()


def test_cli_help_lists_spec_flags_and_defaults() -> None:
    res = subprocess.run(bot_cmd("--help"), cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=30)
    out = res.stdout
    assert res.returncode == 0
    for flag in (
        "--inspect", "--dry-run", "--live", "--bot-type", "--opponents", "--poll-ms", "--url",
        "--browser-path", "--auto-rebuy", "--no-auto-rebuy", "--max-rebuys",
        "--auto-profile", "--no-auto-profile", "--profiles-path",
    ):
        assert flag in out
    assert DEFAULT_POLL_MS == 800 and DEFAULT_ITERATIONS == 2500
    assert HUMAN_DELAY_RANGE == (1.2, 2.8) and MIN_POLL_MS == 50
    assert "nit, calling_station, tag, lag, trapper" in out.replace("\n", " ").replace("  ", " ") or "calling_station" in out
