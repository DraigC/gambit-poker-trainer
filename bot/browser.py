"""Persistent Brave launcher, DOM extraction and the ``--inspect`` dumper.

* Launches the installed **Brave** browser **headed** via
  ``launch_persistent_context`` using a dedicated ``./brave_profile`` so Gambit
  login cookies survive between runs without touching the user's main Brave
  profile.  Brave is auto-detected via ``shutil.which("brave")`` /
  ``shutil.which("brave-browser")``; ``--browser-path`` overrides it.  If Brave
  is missing in headless mode, bundled Playwright Chromium is used as a test
  fallback.
* ``extract_snapshot(page, selectors)`` pulls a plain-dict snapshot of the
  table; ``bot.parser.parse_game_state`` turns it into a ``GameState``.
* ``inspect_mode(url)`` opens a page and loops: ENTER writes a fresh
  ``bot/dom_snapshot.html`` + ``bot/dom_summary.json``; ``q`` + ENTER or
  Ctrl+C closes the browser.

Environment overrides (all optional, useful for automated tests):
    GAMBIT_BOT_HEADLESS=1       launch headless (default: headed)
    GAMBIT_BOT_BROWSER_PATH=... override the browser executable path
    GAMBIT_BOT_PROFILE_DIR=...  override the persistent profile directory
    GAMBIT_BOT_TIMEOUT_MS=...   default Playwright action timeout (default 5000)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOT_DIR = PROJECT_ROOT / "bot"
SELECTORS_PATH = BOT_DIR / "selectors.json"
DOM_SNAPSHOT_PATH = BOT_DIR / "dom_snapshot.html"
DOM_SUMMARY_PATH = BOT_DIR / "dom_summary.json"
DEFAULT_PROFILE_DIR = PROJECT_ROOT / "brave_profile"
BRAVE_BINARY_NAMES = ("brave", "brave-browser")
DEFAULT_URL = ""  # empty -> about:blank, wait for the user to navigate to Gambit

REQUIRED_SELECTOR_KEYS = (
    "turn_indicator",
    "hero_cards",
    "board_cards",
    "pot_amount",
    "to_call_amount",
    "btn_fold",
    "btn_check",
    "btn_call",
    "btn_raise",
    "raise_input",
    "raise_confirm",
    "btn_rebuy",
    "rebuy_confirm",
    "hero_stack",
    "opponent_seats",
    "opponent_cards",
    "next_hand",
    "post_hand_controls",
    "btn_see_result",
)

# Minimal built-in copy used only if bot/selectors.json is missing or corrupt.
# Gambit Play Bots selectors come first; the generic fallbacks keep the mock
# table and other Harness fixtures working.
_BUILTIN_SELECTORS: dict[str, Any] = {
    "turn_indicator": "[data-testid='hero-seat-block'], [data-testid='turn-indicator'], .turn-indicator, .your-turn, [data-turn='hero']",
    "hero_cards": "[data-testid='hero-cards-press'] img[src^='data:image/svg+xml'], [data-testid='hero-cards'] .card, .hero-cards .card, .hero-hand .card, [data-zone='hero'] .card",
    "board_cards": "[data-testid^='board-card-'] img[src^='data:image/svg+xml'], [data-testid='board-cards'] .card, .board-cards .card, .community-cards .card, [data-zone='board'] .card",
    "pot_amount": "[data-testid='pot-amount'], .pot-amount, .pot .amount, .pot-value, [role='img'][aria-label]:not([aria-label*=' '])",
    "to_call_amount": "[data-testid='to-call-amount'], .to-call-amount, .call-amount, .to-call-value",
    "btn_fold": "button:text-matches(\"^Fold$\", \"i\"), button:has(:text-matches(\"^Fold$\", \"i\")), div[tabindex='0']:text-matches(\"^Fold$\", \"i\"), div[tabindex='0']:has(:text-matches(\"^Fold$\", \"i\")), [role='button']:text-matches(\"^Fold$\", \"i\"), [role='button']:has(:text-matches(\"^Fold$\", \"i\")), [data-testid='btn-fold'], button.btn-fold, button[data-action='fold']",
    "btn_check": "button:text-matches(\"^Check$\", \"i\"), button:has(:text-matches(\"^Check$\", \"i\")), div[tabindex='0']:text-matches(\"^Check$\", \"i\"), div[tabindex='0']:has(:text-matches(\"^Check$\", \"i\")), [role='button']:text-matches(\"^Check$\", \"i\"), [role='button']:has(:text-matches(\"^Check$\", \"i\")), [data-testid='btn-check'], button.btn-check, button[data-action='check']",
    "btn_call": "button:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\"), button:has(:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\")), div[tabindex='0']:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\"), div[tabindex='0']:has(:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\")), [role='button']:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\"), [role='button']:has(:text-matches(\"^Call(?::|[^a-z]|$)\", \"i\")), [data-testid='btn-call'], button.btn-call, button[data-action='call']",
    "btn_raise": "button:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\"), button:has(:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\")), div[tabindex='0']:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\"), div[tabindex='0']:has(:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\")), [role='button']:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\"), [role='button']:has(:text-matches(\"^(?:(?:Bet|Raise(?: to)?)(?::|[^a-z]|$)|All[ -]In(?::|[^a-z])|All In$)\", \"i\")), [data-testid='btn-raise'], button.btn-raise, button[data-action='raise']",
    "raise_input": "input[inputmode='numeric'], [data-testid='raise-input'], input.raise-input, input[name='raise-amount']",
    "raise_confirm": "[data-testid='raise-confirm'], button.raise-confirm, button[data-action='confirm-raise']",
    "btn_rebuy": "button:text-matches(\"(^|[^a-z])(?:Rebuy|Top Up|Add Chips|Reload|Play Again|Buy In)([^a-z]|$)\", \"i\"), div[tabindex='0']:has(:text-matches(\"(^|[^a-z])(?:Rebuy|Top Up|Add Chips|Reload|Play Again|Buy In)([^a-z]|$)\", \"i\")), [role='button']:text-matches(\"(^|[^a-z])(?:Rebuy|Top Up|Add Chips|Reload|Play Again|Buy In)([^a-z]|$)\", \"i\"), [data-testid='btn-rebuy'], button.btn-rebuy, button[data-action='rebuy']",
    "rebuy_confirm": "button:text-matches(\"^(?:Confirm|Yes|OK|Continue|Confirm Rebuy|Confirm Buy In)[ ]*$\", \"i\"), div[tabindex='0']:has(:text-matches(\"^(?:Confirm|Yes|OK|Continue|Confirm Rebuy|Confirm Buy In)[ ]*$\", \"i\")), [role='button']:text-matches(\"^(?:Confirm|Yes|OK|Continue|Confirm Rebuy|Confirm Buy In)[ ]*$\", \"i\"), [data-testid='rebuy-confirm'], [data-testid='btn-rebuy-confirm'], button.rebuy-confirm, button[data-action='rebuy-confirm']",
    "hero_stack": "[data-testid='hero-stack'], [data-testid='hero-stack-amount'], [data-testid='hero-seat-block'] [data-testid='seat-stack'], .hero-stack, .hero .stack, [data-stack='hero']",
    "opponent_seats": "[data-testid='opponent-seat'], [data-testid='seat-block']:not([data-testid='hero-seat-block']), .seat.villain, .opponent-seat, [data-seat]:not([data-seat='hero'])",
    "opponent_cards": "[data-testid^='opponent-cards-'] img[src^='data:image/svg+xml'], [data-testid='opponent-cards'] img[src^='data:image/svg+xml'], .opponent-hand img[src^='data:image/svg+xml'], .opponent-hand .card, .seat.villain .card",
    "next_hand": "div[tabindex='0']:has(:text-matches(\"^Next Hand$\")), button:text-matches(\"^Next Hand$\", \"i\"), [data-testid='btn-next-hand'], [data-testid='next-hand'], button.next-hand, [data-action='next-hand']",
    "post_hand_controls": "div[tabindex='0']:has(:text-matches(\"^(?:Next Hand|Share|Review)$\")), button:text-matches(\"^(?:Next Hand|Share|Review)$\", \"i\"), [data-testid='post-hand'] [tabindex='0'], [data-testid='post-hand'] button, .post-hand button, .post-hand [tabindex='0']",
    "btn_see_result": "button:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\"), button:has(:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\")), div[tabindex='0']:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\"), div[tabindex='0']:has(:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\")), [role='button']:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\"), [role='button']:has(:text-matches(\"^(?:See|Show)\\s+Results?$\", \"i\")), [data-testid='btn-see-result'], [data-testid='see-result'], button.see-result, [data-action='see-result']",
    "hero_cards_container": "[data-testid='hero-cards-press'], [data-testid='hero-cards'], .hero-cards, .hero-hand, [data-zone='hero']",
    "board_cards_container": "[data-testid='board-cards'], .board-cards, .community-cards, [data-zone='board']",
    "card_attributes": ["data-card", "data-value", "data-cards", "data-rank", "data-suit", "aria-label", "alt", "title", "src"],
}

# ---------------------------------------------------------------------------
# DOM extraction (runs inside the page)
# ---------------------------------------------------------------------------
_EXTRACT_JS = r"""
(sel) => {
  const out = {
    ready_state: document.readyState || "",
    hero_card_infos: [], board_card_infos: [],
    pot_text: "", pot_attr: "", to_call_text: "", to_call_attr: "",
    turn_indicator: null, buttons: {},
    raise_input: {found: false, visible: false, enabled: false, value: ""},
    raise_confirm: {found: false, visible: false, enabled: false, text: ""},
    hero_stack_text: "", hero_stack: null,
    rebuy: {found: false, visible: false, enabled: false, text: ""},
    rebuy_confirm: {found: false, visible: false, enabled: false, text: ""},
    rebuy_prompt_visible: false, rebuy_available: false,
    opponents: [],
    post_hand_controls: [],
    post_hand_visible: false,
    next_hand: {found: false, visible: false, enabled: false, text: ""},
    see_result: {found: false, visible: false, enabled: false, text: ""},
    see_result_available: false,
    visible_buttons: []
  };
  const safeAll = (selector) => {
    if (!selector) return [];
    try { return Array.from(document.querySelectorAll(selector)); } catch (e) {
      // Some configured selectors use Playwright-only pseudos (:text-matches,
      // :has(...)) for live clicking; keep their plain-CSS fallbacks usable
      // inside the browser by trying each comma-separated branch on its own.
      const out = [];
      const seen = new Set();
      for (const part of String(selector).split(",")) {
        const piece = part.trim();
        if (!piece) continue;
        try {
          for (const el of Array.from(document.querySelectorAll(piece))) {
            if (!seen.has(el)) { seen.add(el); out.push(el); }
          }
        } catch (e2) {}
      }
      return out;
    }
  };
  const isVisible = (el) => {
    if (!el || !el.isConnected) return false;
    try {
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return false;
      const cs = window.getComputedStyle(el);
      if (!cs || cs.visibility === "hidden" || cs.display === "none") return false;
      if (parseFloat(cs.opacity || "1") === 0) return false;
      return true;
    } catch (e) { return false; }
  };
  const isEnabled = (el) => {
    if (!el) return false;
    try {
      if (el.disabled === true) return false;
      if (el.getAttribute && el.getAttribute("aria-disabled") === "true") return false;
      if (el.classList && (el.classList.contains("disabled") || el.classList.contains("is-disabled"))) return false;
      return true;
    } catch (e) { return false; }
  };
  const textOf = (el) => {
    if (!el) return "";
    let t = "";
    try { t = (el.innerText !== undefined && el.innerText !== null) ? el.innerText : (el.textContent || ""); }
    catch (e) { t = el.textContent || ""; }
    if (!t && el.tagName === "INPUT") t = el.value || "";
    return String(t).replace(/\s+/g, " ").trim().slice(0, 200);
  };
  const normalizeActionText = (el) => {
    if (!el) return "";
    let t = textOf(el);
    if (!t && el.tagName === "INPUT") t = String(el.value || "").trim();
    // Nested inline spans concatenate without whitespace ("Call138",
    // "Raise to45"); insert a separator between a trailing word and digits so
    // multi-line/nested action labels normalise to "Call 138" / "Raise to 45".
    return String(t).replace(/([A-Za-z])(\d)/g, "$1 $2").replace(/\s+/g, " ").trim();
  };
  const actionControlSelector = 'button, [role="button"], div[tabindex="0"]';
  const opponentSeatSelector = [
    "[data-testid='opponent-seat']",
    "[data-testid='opponent-seats']",
    "[data-testid^='opponent']",
    "[data-testid='seat-block']:not([data-testid='hero-seat-block'])",
    "[class*='opponent' i]",
    ".seat.villain",
    ".seat:not(.hero)",
    ".opponent-seat",
    "[data-seat]:not([data-seat='hero'])"
  ].join(", ");
  const inOpponentSeat = (el) => {
    if (!el || !el.closest) return false;
    try { return !!el.closest(opponentSeatSelector); } catch (e) { return false; }
  };
  const inBottomActionBar = (el) => {
    if (!el || !isVisible(el)) return false;
    if (inOpponentSeat(el)) return false;
    let rect;
    try { rect = el.getBoundingClientRect(); } catch (e) { return false; }
    const vh = window.innerHeight || (document.documentElement && document.documentElement.clientHeight) || 0;
    if (vh > 0 && rect.top < vh * 0.82) return false;
    const hero = document.querySelector("[data-testid='hero-seat-block']");
    if (hero && isVisible(hero)) {
      try {
        const hr = hero.getBoundingClientRect();
        if (rect.top < hr.bottom - 1) return false;
      } catch (e) {}
    }
    return true;
  };
  const actionTextRe = {
    fold: /^fold(?:\s*:?\s*\d[\d,.]*)?$/i,
    check: /^check(?:\s*:?\s*\d[\d,.]*)?$/i,
    call: /^call(?:\s*:?\s*\d[\d,.]*)?$/i,
    raise: /^(?:(?:bet|raise(?:\s+to)?)(?:\s*:?\s*\d[\d,.]*)?|all[\s-]*in\s*:?\s*\d[\d,.]*|all[\s-]*in:|all\s+in)$/i
  };
  const isActionLabel = (t) => Object.keys(actionTextRe).some((k) => actionTextRe[k].test(t));
  const clickableByActionText = (key) => {
    const re = actionTextRe[key];
    if (!re) return null;
    const els = safeAll(actionControlSelector);
    const seen = new Set();
    for (const el of els) {
      if (seen.has(el) || !inBottomActionBar(el)) continue;
      seen.add(el);
      const t = normalizeActionText(el);
      if (t && t.length <= 60 && re.test(t)) return el;
    }
    return null;
  };
  const findFirstInActionBar = (selector) => {
    const all = safeAll(selector);
    for (const el of all) { if (inBottomActionBar(el)) return el; }
    return null;
  };
  const clickableInActionBarByText = (regex) => {
    const els = safeAll(actionControlSelector);
    const seen = new Set();
    for (const el of els) {
      if (seen.has(el) || !inBottomActionBar(el)) continue;
      seen.add(el);
      const t = normalizeActionText(el);
      if (t && t.length <= 60 && regex.test(t)) return el;
    }
    return null;
  };
  const collectInfo = (el) => {
    const attrs = {};
    const classes = new Set();
    let nodes = [el];
    try { nodes = nodes.concat(Array.from(el.querySelectorAll("*")).slice(0, 16)); } catch (e) {}
    const alts = [];
    for (const n of nodes) {
      try {
        if (n.attributes) {
          for (const a of Array.from(n.attributes)) {
            const name = String(a.name).toLowerCase();
            const rawVal = String(a.value || "");
            if (name === "src") {
              // Gambit card faces are unlabelled SVG data URIs; keep the full
              // value so the parser can hash/decode it (card-back PNGs ignored).
              if (rawVal.indexOf("data:image/svg+xml") === 0) attrs.src = rawVal.slice(0, 200000);
            } else if ((name.indexOf("data-") === 0 || name === "aria-label" || name === "alt" || name === "title") && !(name in attrs)) {
              attrs[name] = rawVal.slice(0, 120);
            }
          }
        }
        if (n.classList) n.classList.forEach(c => classes.add(c));
        if (n.tagName === "IMG" && n.alt) alts.push(n.alt);
      } catch (e) {}
    }
    let text = textOf(el);
    if (alts.length) text = (text + " " + alts.join(" ")).trim();
    return {text: text, attrs: attrs, classes: Array.from(classes).slice(0, 24)};
  };
  const findFirstVisible = (selector) => {
    const all = safeAll(selector);
    for (const el of all) { if (isVisible(el)) return el; }
    return null;
  };
  const findBest = (selector) => {
    const all = safeAll(selector);
    for (const el of all) { if (isVisible(el)) return el; }
    return all.length ? all[0] : null;
  };
  const cardInfos = (selector) => {
    let els = safeAll(selector);
    let vis = els.filter(isVisible);
    if (vis.length) els = vis;
    return els.slice(0, 8).map(collectInfo);
  };
  const moneyInfo = (selector) => {
    const el = findFirstVisible(selector);
    if (!el) return {text: "", attr: ""};
    let attr = "";
    for (const n of ["data-pot", "data-amount", "data-value", "data-to-call", "data-call", "aria-label"]) {
      const v = el.getAttribute(n);
      if (v !== null && String(v).trim() !== "") { attr = String(v); break; }
    }
    const role = String(el.getAttribute("role") || "").toLowerCase();
    const aria = String(el.getAttribute("aria-label") || "").trim();
    let text = textOf(el);
    // Gambit's pot is an animated odometer: role="img" with aria-label="5"
    // while its DOM text is the spinner strip "0 1 2 ... 9".
    if (role === "img" && aria !== "") text = aria;
    else if (!text && aria !== "") text = aria;
    return {text: text, attr: attr};
  };
  const parseAmount = (raw) => {
    if (raw === null || raw === undefined) return null;
    const s = String(raw).replace(/,/g, "").replace(/\u00a0/g, " ");
    const m = s.match(/-?\d+(?:\.\d+)?/);
    if (!m) return null;
    const n = parseFloat(m[0]);
    return Number.isFinite(n) ? n : null;
  };
  const clickableByText = (regex) => {
    const els = safeAll('button, [role="button"], div[tabindex="0"], span[tabindex="0"], a');
    const seen = new Set();
    for (const el of els) {
      if (seen.has(el) || !isVisible(el)) continue;
      seen.add(el);
      const t = textOf(el) || String(el.value || "").trim();
      if (t && t.length <= 80 && regex.test(t)) return el;
    }
    return null;
  };
  const leafTexts = (regex, limit) => {
    const hits = [];
    try {
      const all = document.body ? document.body.querySelectorAll("*") : [];
      for (const el of all) {
        if (el.children && el.children.length > 0) continue;
        if (!isVisible(el)) continue;
        const t = textOf(el);
        if (t && t.length <= 80 && regex.test(t)) hits.push({tag: el.tagName, id: el.id || "", classes: Array.from(el.classList || []).join(" "), text: t, attrs: collectInfo(el).attrs});
        if (hits.length >= limit) break;
      }
    } catch (e) {}
    return hits;
  };

  // -- non-hero seats (name, action status, revealed SVG face cards) --------
  const withinAll = (root, selector) => {
    if (!root || !selector) return [];
    try { return Array.from(root.querySelectorAll(selector)); } catch (e) { return []; }
  };
  const firstVisibleText = (root, selector) => {
    for (const el of withinAll(root, selector)) {
      if (!isVisible(el)) continue;
      const t = textOf(el);
      if (t) return t;
    }
    return "";
  };
  const leafNodes = (root) => {
    const nodes = [];
    if (!root) return nodes;
    try {
      const all = root.querySelectorAll("*");
      for (const n of all) {
        if (n.children && n.children.length > 0) continue;
        if (!isVisible(n)) continue;
        const t = textOf(n);
        if (t) nodes.push({el: n, text: t});
        if (nodes.length >= 60) break;
      }
      if (!all.length && root.children && root.children.length === 0 && isVisible(root)) {
        const t = textOf(root);
        if (t) nodes.push({el: root, text: t});
      }
    } catch (e) {}
    return nodes;
  };
  const normalizeStatusLabel = (raw) => {
    if (raw === null || raw === undefined) return "";
    let s = String(raw).trim().toUpperCase().replace(/\s+/g, " ");
    if (!s) return "";
    const compact = s.replace(/[ _]/g, "-");
    if (compact === "ALL-IN" || compact === "ALLIN") return "ALL-IN";
    const aliases = {
      FOLD: "FOLD", FOLDS: "FOLD", FOLDED: "FOLD",
      CHECK: "CHECK", CHECKS: "CHECK", CHECKED: "CHECK",
      CALL: "CALL", CALLS: "CALL", CALLED: "CALL",
      BET: "BET", BETS: "BET", RAISE: "RAISE", RAISES: "RAISE",
      WINNER: "WINNER", WINNERS: "WINNER", WON: "WINNER",
      SPLIT: "SPLIT", SPLITS: "SPLIT", "SPLIT POT": "SPLIT", "SPLIT-POT": "SPLIT"
    };
    if (aliases[s]) return aliases[s];
    const m = s.match(/^(FOLD|CHECK|CALL|BET|RAISE|WINNER|SPLIT(?:\s+POT)?|ALL[\s_-]?IN)(?:$|[^A-Z])/);
    if (!m) return "";
    const token = m[1].replace(/[\s_]+/g, "-");
    if (token === "ALLIN" || token === "ALL-IN") return "ALL-IN";
    return aliases[token] || aliases[m[1]] || "";
  };
  const statusSelector = "[data-testid='seat-status'], [data-testid='player-status'], .seat-status, .player-status, .status, [data-status]";
  const nameSelector = "[data-testid='seat-name'], [data-testid='player-name'], .seat-name, .player-name, [data-player-name], [data-seat-name]";
  const stackLikeRe = /^[-+$€£]?\s*[\d,.]+\s*(?:bb|chips)?$/i;
  const readOpponentSeat = (root, source) => {
    if (!root || !isVisible(root)) return null;
    const leaves = leafNodes(root);
    let seatName = "";
    const explicitName = firstVisibleText(root, nameSelector);
    if (explicitName) seatName = explicitName;
    if (!seatName) {
      for (const leaf of leaves) {
        const t = leaf.text;
        if (!t || t.length < 2 || t.length > 40) continue;
        if (normalizeStatusLabel(t)) continue;
        if (stackLikeRe.test(t)) continue;
        if (/^(action|hero|you|dealer|button|waiting|thinking|winner|split(?:\s+pot)?|all[\s_-]?in)$/i.test(t)) continue;
        if (/^[\d,.\s$€£+-]+$/.test(t)) continue;
        if (!/[a-z]/i.test(t)) continue;
        seatName = t;
        break;
      }
    }
    let status = normalizeStatusLabel(root.getAttribute && root.getAttribute("data-status"));
    if (!status) {
      for (const el of withinAll(root, statusSelector)) {
        if (!isVisible(el)) continue;
        const candidate = normalizeStatusLabel(el.getAttribute("data-status") || textOf(el));
        if (candidate) { status = candidate; break; }
      }
    }
    if (!status) {
      for (const leaf of leaves) {
        const candidate = normalizeStatusLabel(leaf.text);
        if (candidate) { status = candidate; break; }
      }
    }
    // Revealed face-up cards are unlabelled SVG data URIs; card backs are PNGs
    // and are intentionally ignored.  Gambit renders the actual face as a CSS
    // background-image and keeps a transparent/opacity:0 <img> copy in the
    // seat wrapper, so scan child SVG images even when computed opacity is 0
    // and fall back to SVG background-image nodes.  Folded/winner seats are
    // faded but still contain the same markup.  `.card`/data-card is a
    // generic fallback for fixtures/tests that render card divs instead.
    const cardInfosOut = [];
    const seenSources = new Set();
    const seenCards = new Set();
    const addSvgCard = (src, info) => {
      if (!src || seenSources.has(src) || cardInfosOut.length >= 4) return;
      seenSources.add(src);
      cardInfosOut.push(info);
    };
    const cardScopes = withinAll(root, "[data-testid^='opponent-cards'], [data-testid='opponent-cards'], .opponent-hand");
    if (!cardScopes.length) cardScopes.push(root);
    for (const scope of cardScopes) {
      for (const img of withinAll(scope, "img[src^='data:image/svg+xml']")) {
        const src = img.getAttribute("src") || "";
        if (!src) continue;
        addSvgCard(src, collectInfo(img));
      }
    }
    for (const scope of cardScopes) {
      if (cardInfosOut.length >= 4) break;
      for (const el of withinAll(scope, "*")) {
        if (cardInfosOut.length >= 4) break;
        let bg = "";
        try { bg = window.getComputedStyle(el).backgroundImage || ""; } catch (e) { bg = ""; }
        if (bg.indexOf("data:image/svg+xml") < 0) continue;
        let uri = "";
        const quoted = bg.match(/url\(["'](data:image\/svg\+xml[^"']+)["']\)/);
        if (quoted) uri = quoted[1];
        else {
          const bare = bg.match(/url\((data:image\/svg\+xml[^)]+)\)/);
          if (bare) uri = bare[1];
        }
        if (!uri) continue;
        addSvgCard(uri, {
          text: "",
          attrs: {src: uri.slice(0, 200000)},
          classes: Array.from(el.classList || []).slice(0, 24)
        });
      }
    }
    if (!cardInfosOut.length) {
      for (const el of withinAll(root, ".card, [data-card]")) {
        if (!isVisible(el) || seenCards.has(el)) continue;
        seenCards.add(el);
        cardInfosOut.push(collectInfo(el));
        if (cardInfosOut.length >= 4) break;
      }
    }
    if (!seatName && !status && !cardInfosOut.length) return null;
    return {
      seat_name: seatName.slice(0, 60),
      status: status,
      card_infos: cardInfosOut,
      visible: true,
      source: source
    };
  };
  const collectOpponents = (selector) => {
    const seats = [];
    const seenRoots = [];
    const addSeat = (root, source) => {
      if (!root) return false;
      if (root.closest && root.closest("[data-testid='hero-seat-block']")) return false;
      if (root.getAttribute && root.getAttribute("data-testid") === "hero-seat-block") return false;
      for (const prev of seenRoots) {
        if (prev === root || prev.contains(root) || root.contains(prev)) return false;
      }
      const rec = readOpponentSeat(root, source);
      if (!rec || !rec.seat_name) return false;
      if (String(rec.seat_name).trim().toLowerCase() === "hero") return false;
      seenRoots.push(root);
      seats.push(rec);
      return true;
    };

    // 1. Configured/known selectors (mock table, future Gambit test ids).
    for (const root of safeAll(selector)) {
      if (!isVisible(root)) continue;
      addSeat(root, "selector");
    }

    // 2. Heuristic for Gambit's live DOM: every non-hero seat exposes a
    // data-testid="seat-stack" leaf without a dedicated seat wrapper attr.
    for (const stackEl of safeAll("[data-testid='seat-stack']")) {
      if (!isVisible(stackEl)) continue;
      if (stackEl.closest && stackEl.closest("[data-testid='hero-seat-block']")) continue;
      let root = stackEl.parentElement;
      let chosen = null;
      for (let depth = 0; root && root !== document.body && depth < 6; depth++, root = root.parentElement) {
        if (root.closest && root.closest("[data-testid='hero-seat-block']")) break;
        let stackCount = 0;
        try { stackCount = root.querySelectorAll("[data-testid='seat-stack']").length; } catch (e) { stackCount = 0; }
        if (stackCount > 1) break;
        const rec = readOpponentSeat(root, "heuristic");
        if (rec && rec.seat_name) {
          chosen = root;
          if (rec.status) break;
        } else if (chosen) {
          break;
        }
      }
      if (chosen) addSeat(chosen, "heuristic");
    }

    // 3. Fallback for seat wrappers that expose an opponent-cards-* container
    // without a seat-stack data-testid (or where the stack selector moved).
    for (const cardBox of safeAll("[data-testid^='opponent-cards-']")) {
      let root = cardBox.parentElement;
      let chosen = null;
      for (let depth = 0; root && root !== document.body && depth < 4; depth++, root = root.parentElement) {
        if (root.closest && root.closest("[data-testid='hero-seat-block']")) break;
        let stackCount = 0;
        try { stackCount = root.querySelectorAll("[data-testid='seat-stack']").length; } catch (e) { stackCount = 0; }
        if (stackCount > 1) break;
        const rec = readOpponentSeat(root, "heuristic");
        if (rec && rec.seat_name) {
          chosen = root;
          if (rec.status) break;
        } else if (chosen) {
          break;
        }
      }
      if (chosen) addSeat(chosen, "heuristic");
    }
    return seats;
  };

  try {
    out.hero_card_infos = cardInfos(sel.hero_cards);
    out.board_card_infos = cardInfos(sel.board_cards);

    const pot = moneyInfo(sel.pot_amount);
    out.pot_text = pot.text; out.pot_attr = pot.attr;
    const tc = moneyInfo(sel.to_call_amount);
    out.to_call_text = tc.text; out.to_call_attr = tc.attr;
    if (!out.pot_text && !out.pot_attr) {
      // Heuristic fallback: first leaf that looks like "Pot: 120 BB".
      const hits = leafTexts(/^\s*(total\s+)?pot\b/i, 1);
      if (hits.length) { out.pot_text = hits[0].text; out._pot_heuristic = true; }
    }
    if (!out.to_call_text && !out.to_call_attr) {
      // Heuristic fallback: "To call: 50" / "Bet to call ..." or Gambit's
      // action label "Call: 50" (the colon avoids matching seat tags like
      // "CALL 20" left over from earlier actions).
      const hits = leafTexts(/^\s*(?:(?:to|bet\s+to)\s+call\b[^a-z]|call\s*:)/i, 1);
      if (hits.length) { out.to_call_text = hits[0].text; out._to_call_heuristic = true; }
    }

    const turnEl = findBest(sel.turn_indicator);
    if (turnEl) {
      const visible = isVisible(turnEl);
      const text = textOf(turnEl);
      const classes = Array.from(turnEl.classList || []).map(c => String(c).toLowerCase());
      const classActive = classes.some(c => ["active", "your-turn", "is-active", "hero-turn", "turn-active", "show", "visible"].includes(c));
      const dataActive = turnEl.getAttribute("data-active");
      const negText = /(waiting|opponent|villain|not your|think)/i.test(text);
      const posText = /(your\s+turn|to\s+act|your_turn|your-turn|action)/i.test(text);
      const testid = String(turnEl.getAttribute("data-testid") || "").toLowerCase();
      let active;
      if (testid === "hero-seat-block") {
        // Gambit: hero is to act iff the blue "ACTION" pill is present in
        // the hero seat block; otherwise the block shows stack/status only.
        let hasAction = false;
        try {
          for (const node of Array.from(turnEl.querySelectorAll("*"))) {
            if (node.children && node.children.length > 0) continue;
            const nt = String(node.textContent || "").replace(/\s+/g, " ").trim().toUpperCase();
            if (nt === "ACTION") { hasAction = true; break; }
          }
        } catch (e) {}
        if (!hasAction) hasAction = /(^|\s)ACTION(\s|$)/.test(text.toUpperCase());
        active = visible && hasAction;
      } else if (dataActive !== null && dataActive !== undefined) active = String(dataActive).toLowerCase() === "true";
      else if (classActive) active = true;
      else if (negText) active = false;
      else if (posText) active = true;
      else active = visible;
      out.turn_indicator = {found: true, visible: visible, active: !!active, text: text};
    }

    // -- hero stack + bust / rebuy detection ------------------------------
    let heroStackText = "";
    let heroStackEl = findFirstVisible(sel.hero_stack);
    if (heroStackEl) heroStackText = textOf(heroStackEl);
    if (!heroStackText) {
      // Gambit's hero-seat-block shows the stack beside the ACTION pill.
      let root = findFirstVisible("[data-testid='hero-seat-block']");
      if (!root) root = findFirstVisible(sel.turn_indicator);
      if (root) {
        try {
          for (const node of Array.from(root.querySelectorAll("*"))) {
            if (node.children && node.children.length > 0) continue;
            const nt = textOf(node);
            if (!nt || /^(action|fold|check|call|bet|raise|all-in|waiting)$/i.test(nt)) continue;
            if (/^-?[$€£]?[ ]*[\d,]+(?:\.\d+)?[ ]*(?:bb|chips)?$/i.test(nt)) { heroStackText = nt; break; }
          }
        } catch (e) {}
      }
    }
    const stackValue = parseAmount(heroStackText);
    out.hero_stack_text = heroStackText.slice(0, 80);
    out.hero_stack = stackValue;

    const rebuyRe = /(^|[^a-z])(?:re-?buy|top\s+up|add\s+chips|reload|play\s+again|buy\s+in)([^a-z]|$)/i;
    const rebuyConfirmRe = /^(?:confirm|yes|ok|continue|confirm\s+re-?buy|confirm\s+buy\s+in)\s*$/i;
    let rebuyEl = findFirstVisible(sel.btn_rebuy);
    if (!rebuyEl) rebuyEl = clickableByText(rebuyRe);
    let rebuyConfirmEl = findFirstVisible(sel.rebuy_confirm);
    if (!rebuyConfirmEl) rebuyConfirmEl = clickableByText(rebuyConfirmRe);
    if (rebuyEl) {
      out.rebuy = {found: true, visible: isVisible(rebuyEl), enabled: isEnabled(rebuyEl), text: textOf(rebuyEl)};
    }
    if (rebuyConfirmEl) {
      out.rebuy_confirm = {found: true, visible: isVisible(rebuyConfirmEl), enabled: isEnabled(rebuyConfirmEl), text: textOf(rebuyConfirmEl)};
    }
    const promptVisible = !!((out.rebuy.found && out.rebuy.visible) || (out.rebuy_confirm.found && out.rebuy_confirm.visible));
    const stackView = heroStackText.trim();
    const stackKnown = stackView !== "" || (stackValue !== null && stackValue !== undefined);
    const stackBusted = stackKnown && stackValue !== null && stackValue <= 0;
    const turnActive = !!(out.turn_indicator && out.turn_indicator.found && out.turn_indicator.visible && out.turn_indicator.active);
    out.rebuy_prompt_visible = promptVisible;
    // A permanent "Top Up" / "Add Chips" / "Rebuy" control must never look
    // like a bust prompt while Hero still has chips; only a confirmed 0 stack
    // away from an active turn can trigger auto-rebuy.
    // Never arm auto-rebuy from a zero stack alone (e.g. Hero all-in while
    // the board is still running out): a visible rebuy prompt/modal is
    // required as well as a busted stack and no active hero turn.
    out.rebuy_available = !!(promptVisible && stackBusted && !turnActive);

    // -- non-hero seats + revealed face-up cards ---------------------------
    out.opponents = collectOpponents(sel.opponent_seats);

    // -- post-hand controls (Next Hand / Share / Review) -------------------
    const postHandRe = /^(?:next hand|share|review)$/i;
    const postControls = [];
    const seenPost = new Set();
    let nextHandEl = null;
    const collectPostControl = (el) => {
      if (!el || seenPost.has(el) || !isVisible(el)) return;
      const t = textOf(el);
      if (!t || !postHandRe.test(t)) return;
      seenPost.add(el);
      postControls.push({
        text: t,
        visible: true,
        enabled: isEnabled(el),
        tag: el.tagName,
        classes: Array.from(el.classList || []).join(" ").slice(0, 120)
      });
      if (!nextHandEl && /^next hand$/i.test(t)) nextHandEl = el;
    };
    for (const el of safeAll('button, [role="button"], div[tabindex="0"], span[tabindex="0"]')) {
      collectPostControl(el);
    }
    for (const el of safeAll(sel.post_hand_controls)) {
      collectPostControl(el);
    }
    for (const el of safeAll(sel.next_hand)) {
      if (!isVisible(el)) continue;
      const t = textOf(el);
      if (t && /^next hand$/i.test(t)) {
        if (!nextHandEl) nextHandEl = el;
        collectPostControl(el);
      }
    }
    out.post_hand_controls = postControls;
    out.post_hand_visible = postControls.length > 0;
    if (nextHandEl) {
      out.next_hand = {
        found: true,
        visible: isVisible(nextHandEl),
        enabled: isEnabled(nextHandEl),
        text: textOf(nextHandEl)
      };
    }

    // -- "See Result" / "See Results" / "Show Result" post-fold control ----
    // Same normalized-text matcher + bottom action-bar strip restriction.
    const seeResultRe = /^(?:see|show)\s+results?$/i;
    let seeResultEl = null;
    if (sel.btn_see_result) {
      const configured = findFirstInActionBar(sel.btn_see_result);
      if (configured) {
        const t = normalizeActionText(configured);
        if (t && t.length <= 60 && seeResultRe.test(t)) seeResultEl = configured;
      }
    }
    if (!seeResultEl) {
      seeResultEl = clickableInActionBarByText(seeResultRe);
    }
    if (seeResultEl) {
      out.see_result = {
        found: true,
        visible: isVisible(seeResultEl),
        enabled: isEnabled(seeResultEl),
        text: normalizeActionText(seeResultEl)
      };
      out.see_result_available = !!(out.see_result.visible && out.see_result.enabled);
    }

    const actionSelectors = {fold: sel.btn_fold, check: sel.btn_check, call: sel.btn_call, raise: sel.btn_raise};
    for (const key of Object.keys(actionSelectors)) {
      let el = findFirstInActionBar(actionSelectors[key]);
      if (!el) el = clickableByActionText(key);
      if (el) {
        out.buttons[key] = {found: true, visible: isVisible(el), enabled: isEnabled(el), text: normalizeActionText(el), selector: actionSelectors[key]};
      } else {
        out.buttons[key] = {found: false, visible: false, enabled: false, text: "", selector: actionSelectors[key]};
      }
    }

    const ri = findBest(sel.raise_input);
    if (ri) out.raise_input = {found: true, visible: isVisible(ri), enabled: isEnabled(ri), value: String(ri.value || ""), selector: sel.raise_input};
    const rc = findBest(sel.raise_confirm);
    if (rc) out.raise_confirm = {found: true, visible: isVisible(rc), enabled: isEnabled(rc), text: textOf(rc), selector: sel.raise_confirm};

    // Gambit action buttons are Pressable divs with tabindex="0" (no role);
    // keep only normalised action-label text so seat tags ("FOLD Wendy 200"),
    // sizing presets ("1/3", "Pot", bare hyphenated "All-In") and nav controls
    // are ignored.  Multi-line/nested labels ("Call\n138", "All-In\n293",
    // "All In", "Bet\n20", "Raise to\n45") normalise cleanly into actions.
    const btnEls = safeAll('button, [role="button"], input[type="button"], input[type="submit"], a.btn, a[role="button"], div[tabindex="0"], span[tabindex="0"]');
    const seenBtn = new Set();
    for (const el of btnEls) {
      if (seenBtn.has(el)) continue;
      if (!inBottomActionBar(el)) continue;
      const t = normalizeActionText(el) || String(el.value || "").trim();
      const isNative = el.tagName === "BUTTON" || el.tagName === "INPUT" || el.tagName === "A" || el.getAttribute("role") === "button";
      if (!isNative && !isActionLabel(t)) continue;
      seenBtn.add(el);
      out.visible_buttons.push({
        text: t.slice(0, 80), visible: true, enabled: isEnabled(el),
        tag: el.tagName, id: el.id || "", aria: el.getAttribute("aria-label") || "",
        classes: Array.from(el.classList || []).join(" ").slice(0, 120),
        data_action: el.getAttribute("data-action") || "", data_testid: el.getAttribute("data-testid") || ""
      });
      if (out.visible_buttons.length >= 80) break;
    }
  } catch (e) {
    out._error = String(e && e.message ? e.message : e);
  }
  return out;
}
"""

# JS used by --inspect to list visible buttons + card/pot/bet candidates.
_SUMMARY_JS = r"""
() => {
  const isVisible = (el) => {
    if (!el || !el.isConnected) return false;
    try {
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return false;
      const cs = window.getComputedStyle(el);
      return !!(cs && cs.visibility !== "hidden" && cs.display !== "none" && parseFloat(cs.opacity || "1") !== 0);
    } catch (e) { return false; }
  };
  const textOf = (el) => {
    let t = "";
    try { t = (el.innerText !== undefined && el.innerText !== null) ? el.innerText : (el.textContent || ""); } catch (e) {}
    if (!t && el.tagName === "INPUT") t = el.value || "";
    return String(t).replace(/\s+/g, " ").trim().slice(0, 160);
  };
  const attrsOf = (el) => {
    const out = {};
    try {
      for (const a of Array.from(el.attributes)) {
        if (a.name.indexOf("data-") === 0 || ["aria-label", "alt", "title", "name", "type", "id"].includes(a.name)) out[a.name] = String(a.value).slice(0, 120);
      }
    } catch (e) {}
    return out;
  };
  const buttons = [];
  const seen = new Set();
  const btnSel = 'button, [role="button"], input[type="button"], input[type="submit"], a.btn, a[role="button"]';
  for (const el of Array.from(document.querySelectorAll(btnSel))) {
    if (!isVisible(el)) continue;
    const text = textOf(el) || String(el.value || "").trim();
    const key = el.tagName + "|" + text + "|" + el.id + "|" + Array.from(el.classList || []).join(" ");
    if (seen.has(key)) continue;
    seen.add(key);
    buttons.push({
      tag: el.tagName, text: text.slice(0, 80), id: el.id || "",
      classes: Array.from(el.classList || []), aria_label: el.getAttribute("aria-label") || "",
      data_testid: el.getAttribute("data-testid") || "", data_action: el.getAttribute("data-action") || "",
      disabled: !!(el.disabled || el.getAttribute("aria-disabled") === "true"),
      attrs: attrsOf(el)
    });
  }

  const cardRe = /(^|[^a-z0-9])(10|[2-9tjqka])[shdc]([^a-z0-9]|$)/i;
  const cardWordRe = /(ace|king|queen|jack|ten|spade|heart|diamond|club|♠|♥|♦|♣)/i;
  const potBetRe = /\b(pot|to\s+call|to-call|call|bet|raise|bb|all[\s-]?in|fold|check)\b/i;
  const cards = [], potBet = [];
  const seenC = new Set();
  for (const el of Array.from(document.querySelectorAll("body *"))) {
    if (!isVisible(el)) continue;
    const tag = el.tagName;
    if (["SCRIPT", "STYLE", "NOSCRIPT", "HTML", "BODY"].includes(tag)) continue;
    const text = textOf(el);
    const attrs = attrsOf(el);
    const classes = Array.from(el.classList || []);
    const classStr = classes.join(" ");
    const attrStr = Object.entries(attrs).map(([k, v]) => k + "=" + v).join(" ");
    const blob = [classStr, attrStr, text].join(" | ");
    const rec = {tag: tag, id: el.id || "", classes: classes.slice(0, 8), text: text.slice(0, 120), attrs: attrs};
    const key = tag + "|" + el.id + "|" + classStr + "|" + attrStr + "|" + text;
    if (seenC.has(key)) continue;
    if (cardRe.test(blob) || ((el.children.length === 0) && cardWordRe.test(blob) && blob.length < 200)) {
      seenC.add(key);
      if (cards.length < 120) cards.push(rec);
    }
    if (potBetRe.test(text) && text.length <= 80 && (el.children.length === 0 || /pot|amount|call|bet/i.test(classStr + " " + attrStr))) {
      if (potBet.length < 120) potBet.push(rec);
    }
  }
  return {
    url: location.href, title: document.title || "",
    visible_buttons: buttons, card_elements: cards, pot_bet_elements: potBet,
    counts: {visible_buttons: buttons.length, card_elements: cards.length, pot_bet_elements: potBet.length}
  };
}
"""


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def load_selectors(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load ``bot/selectors.json``; fall back to built-ins if unreadable.

    Empty selector strings are allowed (feature disabled) and never raise.
    """
    target = Path(path) if path else SELECTORS_PATH
    selectors: dict[str, Any] = dict(_BUILTIN_SELECTORS)
    try:
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            for key, value in data.items():
                if key in REQUIRED_SELECTOR_KEYS or key in _BUILTIN_SELECTORS:
                    if isinstance(value, str):
                        selectors[key] = value
                    elif isinstance(value, list):
                        selectors[key] = value
            return selectors
    except FileNotFoundError:
        print(f"[warn] {target} not found; using built-in default selectors", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"[warn] could not read {target} ({exc}); using built-in default selectors", file=sys.stderr)
    return selectors


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def resolve_url(url: str | None) -> str:
    """Normalise ``--url``: empty -> about:blank, local paths -> file:// URI."""
    raw = (url or "").strip()
    if not raw:
        return "about:blank"
    if raw.startswith(("http://", "https://", "file://", "about:", "data:")):
        return raw
    candidate = Path(raw)
    if candidate.exists():
        return candidate.resolve().as_uri()
    return raw


def profile_dir_for(profile_dir: str | os.PathLike[str] | None = None) -> Path:
    """Persistent profile directory (``--profile-dir`` > env > ``./brave_profile``)."""
    if profile_dir:
        return Path(profile_dir).expanduser().resolve()
    env_dir = os.environ.get("GAMBIT_BOT_PROFILE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_PROFILE_DIR


def detect_brave() -> str | None:
    """Return the installed Brave executable path, or None if not found."""
    for name in BRAVE_BINARY_NAMES:
        path = shutil.which(name)
        if path:
            return path
    return None


def resolve_browser_path(
    browser_path: str | os.PathLike[str] | None = None,
    *,
    headless: bool = False,
) -> str | None:
    """Resolve the browser executable to hand to Playwright.

    Priority: explicit ``--browser-path`` > ``GAMBIT_BOT_BROWSER_PATH`` >
    auto-detected Brave.  When Brave is not installed, headless mode falls back
    to Playwright's bundled Chromium (``None``); headed mode raises a clear
    error so we never silently open the wrong browser.
    """
    explicit = str(browser_path).strip() if browser_path else os.environ.get("GAMBIT_BOT_BROWSER_PATH", "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"browser executable not found: {candidate}")
        return str(candidate)
    brave = detect_brave()
    if brave:
        return brave
    if headless:
        return None
    raise RuntimeError(
        "Brave browser not found (looked for 'brave' and 'brave-browser' on PATH). "
        "Install Brave or pass --browser-path /path/to/brave."
    )


# ---------------------------------------------------------------------------
# Browser lifecycle
# ---------------------------------------------------------------------------

def launch_context(
    playwright: Any,
    *,
    headless: bool | None = None,
    profile_dir: str | os.PathLike[str] | None = None,
    browser_path: str | os.PathLike[str] | None = None,
    slow_mo_ms: int | None = None,
) -> Any:
    """Launch a persistent Brave context (headed by default).

    Returns the Playwright ``BrowserContext``.  ``./brave_profile`` keeps the
    Gambit login cookies between runs without touching the user's main Brave
    profile.
    """
    if headless is None:
        headless = _env_flag("GAMBIT_BOT_HEADLESS", False)
    profile = profile_dir_for(profile_dir)
    profile.mkdir(parents=True, exist_ok=True)
    executable = resolve_browser_path(browser_path, headless=bool(headless))
    args = [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--start-maximized",
        "--disable-blink-features=AutomationControlled",
    ]
    launch_kwargs: dict[str, Any] = {
        "headless": bool(headless),
        "args": args,
        # Hide Playwright's automation banner so Google OAuth doesn't flag the session.
        "ignore_default_args": ["--enable-automation"],
        "viewport": None,
        "accept_downloads": False,
    }
    if executable:
        launch_kwargs["executable_path"] = executable
    if slow_mo_ms is not None:
        launch_kwargs["slow_mo"] = slow_mo_ms
    context = playwright.chromium.launch_persistent_context(str(profile), **launch_kwargs)
    context.set_default_timeout(int(os.environ.get("GAMBIT_BOT_TIMEOUT_MS", "5000")))
    context.set_default_navigation_timeout(30000)
    return context


def first_page(context: Any) -> Any:
    """Return the existing tab of a fresh persistent context or open a new one."""
    pages = list(getattr(context, "pages", []) or [])
    return pages[0] if pages else context.new_page()


def extract_snapshot(page: Any, selectors: Mapping[str, Any]) -> dict[str, Any]:
    """Run the extraction JS and return the raw snapshot dict.

    Never raises for DOM problems: returns an empty snapshot with ``_error``.
    """
    sel = {key: (selectors.get(key) or "") for key in REQUIRED_SELECTOR_KEYS}
    try:
        result = page.evaluate(_EXTRACT_JS, sel)
        if isinstance(result, dict):
            return result
        return {"_error": f"unexpected snapshot type {type(result).__name__}"}
    except Exception as exc:  # noqa: BLE001 - transient navigation / re-render
        return {"_error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Inspector (--inspect)
# ---------------------------------------------------------------------------

def build_dom_summary(page: Any) -> dict[str, Any]:
    """Collect visible buttons and card/pot/bet candidates from a live page."""
    try:
        summary = page.evaluate(_SUMMARY_JS)
    except Exception as exc:  # noqa: BLE001
        summary = {"error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(summary, dict):
        summary = {"error": "summary extraction returned no data"}
    summary["captured_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return summary


def write_inspection(page: Any, output_dir: str | os.PathLike[str] | None = None) -> tuple[Path, Path, dict[str, Any]]:
    """Write ``dom_snapshot.html`` + ``dom_summary.json`` and return their paths."""
    out_dir = Path(output_dir) if output_dir else BOT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = out_dir / "dom_snapshot.html"
    summary_path = out_dir / "dom_summary.json"

    try:
        html = page.content()
    except Exception as exc:  # noqa: BLE001
        html = f"<!-- snapshot failed: {type(exc).__name__}: {exc} -->"
    snapshot_path.write_text(html, encoding="utf-8")

    summary = build_dom_summary(page)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return snapshot_path, summary_path, summary


def _capture_once(page: Any, output_dir: str | os.PathLike[str] | None) -> tuple[Path, Path, dict[str, Any]]:
    """Write a fresh snapshot + summary and print the short confirmation lines."""
    try:
        page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception:  # noqa: BLE001
        pass
    snap_path, sum_path, summary = write_inspection(page, output_dir)
    counts = summary.get("counts", {}) if isinstance(summary, dict) else {}
    print(f"[ok] HTML snapshot  -> {snap_path}")
    print(f"[ok] DOM summary    -> {sum_path}")
    print(
        "[ok] visible buttons: {vb} | card candidates: {ce} | pot/bet candidates: {pb}".format(
            vb=counts.get("visible_buttons", 0),
            ce=counts.get("card_elements", 0),
            pb=counts.get("pot_bet_elements", 0),
        ),
        flush=True,
    )
    return snap_path, sum_path, summary


def _read_answer(ask: Any, question: str) -> tuple[str, str]:
    """Prompt once; return ``(text, reason)`` where reason is ok/eof/interrupt."""
    try:
        answer = ask(question)
    except EOFError:
        try:
            if not sys.stdin.isatty():
                print()
        except Exception:  # noqa: BLE001
            pass
        return "", "eof"
    except KeyboardInterrupt:
        print()
        return "", "interrupt"
    try:
        if not sys.stdin.isatty():
            print()  # piped ENTER is not echoed; keep the output tidy
    except Exception:  # noqa: BLE001
        pass
    return str(answer if answer is not None else "").strip(), "ok"


def inspect_mode(
    url: str | None = None,
    *,
    headless: bool | None = None,
    profile_dir: str | os.PathLike[str] | None = None,
    browser_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    prompt: bool = True,
    input_fn: Any = None,
) -> dict[str, Any]:
    """Open the table and keep capturing on ENTER until ``q`` + ENTER or Ctrl+C.

    Each ENTER writes fresh ``dom_snapshot.html`` + ``dom_summary.json`` (handy
    for capturing the table once it is actually the hero's turn).  The browser
    stays open between captures and is closed only on ``q`` + ENTER, Ctrl+C, or
    when piped input ends after at least one capture.
    """
    from playwright.sync_api import sync_playwright

    target = resolve_url(url)
    ask = input_fn or input
    captures = 0
    interrupted = False
    last: dict[str, Any] = {"snapshot_path": None, "summary_path": None, "summary": None}

    with sync_playwright() as p:
        try:
            context = launch_context(p, headless=headless, profile_dir=profile_dir, browser_path=browser_path)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[error] browser launch failed: {exc}", file=sys.stderr)
            return {
                "cancelled": True,
                "interrupted": False,
                "captures": 0,
                "error": str(exc),
                "snapshot_path": None,
                "summary_path": None,
                "summary": None,
            }
        try:
            page = first_page(context)
            try:
                page.goto(target, wait_until="domcontentloaded", timeout=30000)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] navigation to {target} failed: {exc}", file=sys.stderr)
            if target == "about:blank":
                print("[info] No --url given. In the opened Brave window, log in to Gambit and navigate to a Play Bots table.")
            try:
                if not prompt:
                    snap_path, sum_path, summary = _capture_once(page, output_dir)
                    captures = 1
                    last = {"snapshot_path": str(snap_path), "summary_path": str(sum_path), "summary": summary}
                else:
                    while True:
                        if captures == 0:
                            question = "Log in, sit at a Play Bots table, and press ENTER to capture DOM snapshot..."
                        else:
                            question = "Press ENTER to capture a fresh snapshot, or type q + ENTER to quit..."
                        answer, reason = _read_answer(ask, question)
                        if reason == "interrupt":
                            interrupted = True
                            print("[info] interrupted; closing browser.")
                            break
                        if reason == "eof":
                            if captures == 0:
                                print("[info] capture cancelled (no ENTER received); closing browser.")
                                return {
                                    "cancelled": True,
                                    "interrupted": interrupted,
                                    "captures": 0,
                                    "snapshot_path": None,
                                    "summary_path": None,
                                    "summary": None,
                                }
                            print("[info] input closed; closing browser.")
                            break
                        if answer.lower() in ("q", "quit", "exit"):
                            print("[info] closing browser (q received).")
                            break
                        snap_path, sum_path, summary = _capture_once(page, output_dir)
                        captures += 1
                        last = {"snapshot_path": str(snap_path), "summary_path": str(sum_path), "summary": summary}
                        print("[info] Press ENTER to capture again, or type q + ENTER to quit.", flush=True)
            except KeyboardInterrupt:
                interrupted = True
                print("\n[info] interrupted; closing browser.")
            return {
                "cancelled": False,
                "interrupted": interrupted,
                "captures": captures,
                **last,
            }
        finally:
            try:
                context.close()
            except Exception:  # noqa: BLE001
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gambit persistent Brave browser + DOM inspector")
    ap.add_argument("--inspect", action="store_true", help="capture bot/dom_snapshot.html + bot/dom_summary.json (Enter repeats, q quits)")
    ap.add_argument("--url", default="", help="table URL (default: blank tab, navigate manually)")
    ap.add_argument("--profile-dir", default=None, help="persistent profile directory (default ./brave_profile)")
    ap.add_argument("--browser-path", default=None, help="browser executable override (default: auto-detected Brave)")
    ap.add_argument("--headless", action="store_true", help="launch headless (for automated tests)")
    args = ap.parse_args(argv)
    if args.inspect:
        result = inspect_mode(
            args.url,
            headless=True if args.headless else None,
            profile_dir=args.profile_dir,
            browser_path=args.browser_path,
        )
        return 1 if result.get("cancelled") else 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
