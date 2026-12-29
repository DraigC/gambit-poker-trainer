"""Gambit Play Bots auto-player package.

Modules:
    selectors.json  Config-driven CSS selectors + card extraction rules
    parser.py       Pure DOM-to-game-state parsing helpers
    decision.py     Deterministic bridge from engine.equity/exploits to UI actions
    browser.py      Persistent Chromium launcher + --inspect DOM dumper
    autoplayer.py   CLI entry point and polling loop
"""

__all__ = ["autoplayer", "browser", "decision", "parser"]
