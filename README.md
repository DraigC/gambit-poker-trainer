# Gambit Bot-Exploit Trainer

Local-only poker equity calculator, exploitative playbook, and hand-log tracker.
Zero build step, no external CDN dependencies, served by Flask at **http://localhost:5000**.

## Launch

```bash
./run.sh
```

Then open **http://localhost:5000**.

`run.sh` activates `venv/` and starts `app.py`. Recreate the environment from scratch if needed:

```bash
python3 -m venv venv
./venv/bin/pip install flask treys
```

Environment overrides: `PORT` (default `5000`), `HOST` (default `0.0.0.0`).

## Project layout

```
app.py                  Flask API server, validation, atomic hand-log storage, static router
engine/equity.py        Thread-safe treys Monte Carlo equity + pot-odds + verdict logic
engine/exploits.py      Deterministic 80-cell exploit matrix (5 bots x 4 streets x 4 tiers)
engine/profiler.py      Persistent opponent profiler + learned-archetype classifier
storage/hands.json      Persistent local hand log (auto-created as [] when missing)
storage/bot_profiles.json  Learned per-bot profiles (auto-created; gitignored)
templates/index.html    Single-page dark-mode frontend (vanilla HTML/CSS/JS)
run.sh                  Executable launcher (activates venv, execs python app.py)
run_bot.sh              Executable auto-player launcher (activates venv, execs bot.autoplayer)
bot/                    Playwright auto-player (browser, parser, decision bridge, polling loop)
tests/                  pytest suite (parser, decision, profiler, autoplayer) + real-browser Playwright E2E
```

## Auto-Player (Playwright)

A modular, fault-tolerant Playwright auto-player reads a live Gambit Play Bots
table, computes the action with the same engine + exploit matrix as the web UI,
and (in live mode) clicks it with human-like pacing.

### Install

```bash
./venv/bin/pip install playwright pytest
# Optional headless-test fallback only (the bot launches your installed Brave):
./venv/bin/playwright install chromium
```

The bot auto-detects the installed Brave binary (`shutil.which("brave")` or
`shutil.which("brave-browser")`) and launches it with its own persistent
`./brave_profile` via `launch_persistent_context`, so it never touches your
main Brave profile. Use `--browser-path /path/to/brave` to override detection.
In headless mode (automated tests) missing Brave falls back to Playwright's
bundled Chromium.

### Commands

```bash
# 1. Inspect: open the table, log in / sit down, press ENTER to capture the DOM
cd /home/draig/opencode-lab/poker-trainer
./run_bot.sh --inspect --url <gambit-table-url>

# 2. Dry-run (default): read the table and print decisions, never click
./run_bot.sh --dry-run --bot-type calling_station --url <gambit-table-url>

# 3. Live: same, but waits 1.2–2.8 s, re-verifies, then clicks
./run_bot.sh --live --bot-type calling_station --url <gambit-table-url>
```

- `--inspect` opens the URL (or a blank tab when `--url` is omitted) in headed
  Brave using the dedicated `./brave_profile`, prompts
  `Log in, sit at a Play Bots table, and press ENTER to capture DOM snapshot...`,
  and writes `bot/dom_snapshot.html` + `bot/dom_summary.json` (visible buttons with
  text/id/classes/aria-label + card/pot/bet candidates). The browser stays open
  and **loops**: press ENTER again for a fresh snapshot/summary (e.g. once it is
  actually your turn), and type `q` + ENTER or press Ctrl+C to close Brave. Use
  the summary to tune `bot/selectors.json` if Gambit changes its markup.
- `--dry-run` is the default when neither `--dry-run` nor `--live` is given. It
  never moves the mouse or clicks. One HUD line per distinct table state:

  ```
  [FLOP] Hero: Ah Kd | Board: Qs Jh 2c | Eq: 63.3% vs Req: 33.3% | Action: RAISE 55.0 chips (27.5 bb) (DRY-RUN)
  ```

  followed by the archetype/tier/EV/verdict line, the playbook cell, and its
  reasoning. Action-bar controls (`button`, `div[tabindex="0"]`,
  `[role="button"]`) are normalised across whitespace/line breaks and nested
  spans, so multi-line labels such as `Call\n138`, `All-In\n293`, `All In`,
  `Bet\n20` and `Raise to\n45` parse as `call`/`raise` and are matched when
  clicking. If no safe action is available (`Action: NONE`), the bot logs the
  raw visible button labels and skips without locking the `TurnGuard`, so the
  next poll re-evaluates immediately.
- `--live` prints the same HUD with `(LIVE)`, waits a random 1.2–2.8 s, re-reads
  and re-parses the table (aborting the click if cards/pot/turn changed or the
  chosen button vanished), moves the pointer with jitter, and clicks. Each
  decision state is fingerprinted (`hero|board|pot|to_call`); a bounded
  `TurnGuard` guarantees the same turn is never clicked twice while the site
  is still re-rendering, even at the cost of skipping an ambiguous state.
- **Auto-rebuy:** `rebuy_available` is true only when Hero is actually busted
  (`hero_stack <= 0`) and it is not currently Hero's turn. Permanent
  Rebuy/Top Up/Add Chips/Reload/Play Again/Buy In controls are ignored while
  Hero still has chips. When a genuine bust is detected, `--dry-run` logs
  `[REBUY] Detected bust/rebuy prompt -> would click REBUY (DRY-RUN)` and
  `--live` waits a random 1.5–3.0 s, re-checks the prompt, clicks Rebuy (plus
  `rebuy_confirm` if a confirmation modal appears), logs the incremented
  counter, and enforces a 10 s cooldown before another rebuy.
- **Showdown / post-hand:** when `See Result`, `Next Hand`, `Share`, or
  `Review` controls are visible (or revealed opponent cards appear), the bot
  treats the hand as post-hand even if it is not Hero's turn or Hero folded
  earlier. If `See Result` is available it is clicked first (`--live` waits
  0.8–1.5 s; `--dry-run` logs `[SHOWDOWN] Would click See Result (DRY-RUN)`).
  Before clicking `Next Hand`, `--live` polls up to ~4.5 s for the final board
  and every seated opponent's hole/folded cards, or exits early once the card
  count stabilises across two polls. It then feeds every revealed hand into the
  profiler, logs `[SHOWDOWN] Revealed hands: Name cards (STATUS) | ...` once
  per hand (including faded `FOLD` and `WINNER` seats), waits a random
  1.5–2.8 s, re-checks that `Next Hand` is still present, and clicks it;
  `--dry-run` logs `[SHOWDOWN] Would click Next Hand (DRY-RUN)` without
  clicking. If cards never render, the bounded timeout falls back to whatever
  was captured and still advances.
- **Opponent profiling / auto-archetype:** every poll reads non-hero seats
  (`seat_name`, action status `FOLD`/`CHECK`/`CALL`/`BET`/`RAISE`/`ALL-IN`/`WINNER`,
  and all face-up opponent cards decoded from child Gambit SVG faces, including
  seats whose card images are `opacity: 0` or rendered as CSS background SVGs;
  card backs and hidden hands simply yield no revealed cards). Showdown reveals
  are captured on every poll even when it is not Hero's turn or Hero already
  folded, feeding `(seat_name, revealed_cards, board_cards, seat_action)` into
  bluff / trap / value tracking. Profiles are keyed by normalised seat name, persisted
  atomically to `storage/bot_profiles.json`, and track
  `hands_seen`, `vpip_hands`, `pfr_hands`, `bets_raises`, `calls`,
  `folds_to_bet`, `revealed_bluffs`, `revealed_traps`, `revealed_values`, and
  `revealed_hands_count`. Once a bot reaches 10 observed hands, `classify_bot`
  learns its archetype: high trap rate → `trapper`; VPIP ≥45% + AF <1.2 + low
  bluffs → `calling_station`; VPIP ≥40% + AF ≥2.0 (or high revealed bluffs) →
  `lag`; VPIP <22% + AF <1.5 → `nit`; otherwise `tag`. On each turn the active
  (non-`FOLD`) most-observed opponent's learned archetype is passed to
  `bot/decision.py` instead of the static `--bot-type`; below 10 hands it falls
  back to `--bot-type`. The HUD shows a live **Learning Meter** on every
  decision turn: confidence blends hands seen (up to 70%, saturating at 50
  hands) with revealed hands (up to 30%, saturating at 15 reveals), tiers are
  `Cold` (<10h or <20%), `Warming` 20–49%, `Solid` 50–79%, and `Locked` ≥80%,
  rendered as a 10-slot bar, e.g.
  `vs Alexandra [████████░░ 82% Locked] · TAG (102h, 18 rev | VPIP 17% AF 2.6 Bluff 0%)`.
  When a showdown adds reveal data or changes the tier/archetype, a compact
  delta line is printed: `[LEARN] Jade [███████░░░ 74% Solid] (+1h, +1 rev -> Calling Station)`.
  Every 25 observed hands and on clean shutdown (including Ctrl+C) the bot
  prints a compact **Session Learning Table** with Name, Meter, Tier,
  Archetype, Hands, Reveals, and VPIP/AF/Bluff% for every bot observed in the
  session.
- Flags: `--bot-type nit|calling_station|tag|lag|trapper` (default
  `calling_station`), `--opponents N` (default `1`; used as fallback when no
  non-hero seats are parsed — live decisions dynamically count non-folded
  opponents clamped to `1..5`), `--big-blind N` (default `2.0` for Gambit
  $1/$2 tables; used to convert chip amounts for `stack_bb`, `to_call_bb`,
  raise sizing/shove bounds, and the `>= 4 bb` / `>= 12 bb` preflop
  raise-defense thresholds), `--poll-ms MS` (default
  `800`, minimum `50`), `--url`, `--browser-path PATH` (override auto-detected
  Brave), `--auto-rebuy` (default) / `--no-auto-rebuy`, `--max-rebuys N`
  (default `10`; `0` = unlimited), `--auto-profile` (default) /
  `--no-auto-profile` (force static `--bot-type`), `--profiles-path PATH`,
  plus extras `--once`, `--seed N`, `--profile-dir DIR`, `--headless`, `--json`.
- **PokerStars hand-history import:**
  `./venv/bin/python -m engine.profiler --import-hh <hand_history_gambit.txt>`
  parses PokerStars-format Gambit histories into `storage/bot_profiles.json`
  for every non-hero bot seen and prints a summary table of learned archetypes
  and VPIP / PFR / AF / bluff / trap / value stats. `--profiles-path PATH`
  overrides the output JSON.

### Decision rules

Built on `engine.equity.monte_carlo_equity(..., iterations=2500)` +
`required_equity_pct` + `call_ev_bb` + `get_exploit(bot_type, street, tier)`:

- **Value raise** (playbook line is a value bet/raise and a Raise button is
  available) → `raise` sized in table chips by the midpoint of the playbook's
  `%` range (fallback by sizing label), clamped to
  `[max(1 bb, to_call), max(..., 1.5 × pot)]` and to Hero's live stack; BB
  constants are converted once with `1 bb = --big-blind` chips (typically
  `2` chips on Gambit $1/$2 tables). Bets at ≥75% of the stack (or leaving
  ≤4 bb behind) become a clean all-in shove. Raise logs show both units, e.g.
  `Action: RAISE 7.0 chips (3.5 bb)` and
  `[live] clicked RAISE 7.0 chips (3.5 bb)`. Before typing, the raise input is
  fully cleared (Ctrl+A + Backspace, then `fill("")` fallback) and its value is
  verified against the intended chip amount; a mismatch aborts before clicking.
- **Leak guards:** preflop weak offsuit trash (`Q6o`, `T5o`, `J5o`, etc.)
  folds instead of open-limping; playable hands (`22+`, `A2s+`, `ATo+`,
  `KTs+`, `KJo+`, `QTs+`, `JTs`, `T9s`, `98s`, `87s`) never fold solely because
  raw 6-way equity is low — strong/medium hands (`66+`, `ATs+`, `AJo+`, `KQs`,
  `KQo`, `QJs`, `JTs`) open-raise to `2.5–3 bb`, while small pairs, suited
  aces/connectors call or iso-raise in unopened/single-limped pots. Facing a
  preflop raise (≥4 bb) adds a +10% required-equity range-tightness penalty;
  facing a preflop 3-bet or all-in (≥12 bb) the penalty scales by the learned
  opponent archetype: `nit`/`trapper`/`calling_station` +18%, `tag` +12%,
  `lag` +8% (the decision `Note:` logs the exact penalty and archetype), and
  only continues with strong hands (pairs, broadways, suited
  aces/connectors), with premium-only deep 50–180 bb call-offs (e.g. `Td Qd`
  defends vs a `lag` 3-bet at +8% but folds vs `calling_station`/`trapper` at
  +18%); turn/river bets ≥60% pot or all-in add a +12% polarized-range
  penalty. Hero stack comes from
  `[data-testid="hero-seat-block"] [data-testid="seat-stack"]` and the HUD shows
  `Stack: N bb | SPR: X`. Short stacks (≤20 bb) use preflop push/fold and
  commit at SPR ≤2 with top pair+; deep stacks (≥80 bb) tighten one-pair
  stack-offs at SPR ≥5.
- **Call / +EV / free check** → prefer `check` when `to_call == 0` and Check is
  available, otherwise `call`.
- **−EV Fold** with `to_call > 0` → `fold`. The bot **never folds when a check
  is free** (falls back to `check`, or refuses to act if only Fold exists).
- Calling stations have zero bluff frequency: their only raises are value
  bets/raises (stab/steal lines from other archetypes are downgraded to check).
- Chosen actions are validated against the visible, enabled buttons with
  fallback `raise → call → check → fold` (or `none` rather than an unsafe click).

### Architecture

| File | Role |
| --- | --- |
| `bot/selectors.json` | Configurable selectors (`turn_indicator`, `hero_cards`, `board_cards`, `pot_amount`, `to_call_amount`, `btn_fold/check/call/raise`, `raise_input`, `raise_confirm`, `btn_rebuy`, `rebuy_confirm`, `hero_stack`, `opponent_seats`, `next_hand`, `post_hand_controls`, `btn_see_result`): Gambit Play Bots `data-testid`/`aria-label`/Pressable action labels first, generic mock-matching fallbacks after. Button selectors use Playwright `:has(:text-matches(...))` for dynamic `Bet:`/`Raise:`/`Call:`/`All-In:` labels and case-insensitive rebuy text matching |
| `bot/browser.py` | Persistent headed Brave context (`./brave_profile`, auto-detected Brave or `--browser-path`), URL normalisation, in-page snapshot extraction (SVG face `src`s, role=img `aria-label` pot, hero-seat `ACTION` pill, exact action-label filtering, hero stack / `rebuy_available`, non-hero seat names/statuses/revealed SVG cards via selector + Gambit `seat-stack` heuristic), looping `--inspect` capture |
| `bot/parser.py` | Pure DOM → `GameState` parser: Gambit unlabelled SVG face cards decoded via a 52-entry SHA-1 table (`parse_svg_card`), cards from text/alt/aria-label/data-card/CSS classes (`A♠`, `Ah`, `ace_of_spades`, `10d`), opponent seats (`parse_opponents`) with status normalisation and revealed-card decoding, odometer-pot protection, `Call: N` to-call derivation, currency/BB-stripped numbers, turn detection, available buttons, duplicate/street validation, `turn_fingerprint` |
| `bot/decision.py` | Bridges parsed state to `engine/` and maps verdict + exploit cell to a safe, button-validated action |
| `engine/profiler.py` | Atomic persistent `BotProfiler` (`storage/bot_profiles.json`), incremental per-hand action/revealed-card observation (bluff/trap detection via treys), threshold classifier (`classify_bot`), HUD stat formatter |
| `bot/autoplayer.py` | CLI, HUD printer (including learned-profile tag), `TurnGuard`, `HumanPointer`, bounded raise flow (fill sizing → Raise → optional confirm), auto-rebuy loop with `--no-auto-rebuy`/`--max-rebuys`/10 s cooldown, opponent observation + active-opponent archetype selection (`--auto-profile` default / `--no-auto-profile`), per-cycle exception isolation, clean SIGINT/SIGTERM shutdown |
| `tests/mock_gambit.html` | Self-contained interactive mock table with scenarios (including bust/rebuy modal + sticky/confirm variants, dynamic opponent seats/status/revealed cards), `window.__mock`, `window.__lastAction`, action telemetry |
| `tests/` | `test_parser.py`, `test_decision.py`, `test_profiler.py`, `test_autoplayer.py`, `test_e2e_playwright.py`, captured Gambit face fixture (`tests/fixtures/gambit_face_cards.json`) + local HTTP harness (`conftest.py`) |

Environment overrides for automation/tests: `GAMBIT_BOT_HEADLESS=1`,
`GAMBIT_BOT_BROWSER_PATH=<path>`, `GAMBIT_BOT_PROFILE_DIR=<dir>`,
`GAMBIT_BOT_PROFILES_PATH=<file>`, `GAMBIT_BOT_COLOR=0/1`, `NO_COLOR=1`.

### Tests

```bash
cd /home/draig/opencode-lab/poker-trainer
./venv/bin/python -m pytest -q
```

The suite covers parser card/number/state edge cases (including non-hero seats
with revealed SVG faces), decision mapping across all 80 playbook cells,
never-fold-free behavior, button fallbacks, profiler counter/atomic-persistence
/classification tests (all five archetypes + bluff/trap detection + min-hands
fallback), auto-profile HUD/active-opponent behavior, and real headless Brave
E2E runs against `tests/mock_gambit.html` (dry-run does not click, live waits
≥1.2 s, clicks the exact button/amount, never double-clicks a sticky turn,
advances flop→turn→river→fold, handles two-step raise confirm, uses a learned
profile to override static `--bot-type`, `--inspect` captures repeatedly until
`q`/Ctrl+C, and exits cleanly on SIGINT).

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Enter` (fast entry, pot, bet, opponents) | Calculate immediately |
| `/` | Focus + select the fast-entry field |
| `Esc` | Clear all cards and reset results |
| `Alt+W` / `Alt+L` | Log the current hand as a Win / Loss |
| Click a card | Fill the active slot; selected cards are disabled in the matrix |
| Click a filled slot | Select it for replacement; click it again to remove the card |

Fast-entry format: `Ah Kd + Qs Jh 2c` (hero first, board after `+`; case-insensitive). Board length must be 0, 3, 4, or 5.

## API

### `POST /api/equity`

```bash
curl -s -X POST http://localhost:5000/api/equity \
  -H 'Content-Type: application/json' \
  -d '{"hero":["Ah","Kd"],"board":["Qs","Jh","2c"],"opponents":1,"pot":100,"to_call":50,"bot_type":"calling_station","iterations":4000}'
```

Response fields: `street`, `win_pct`, `tie_pct`, `equity_pct`, `required_equity_pct`, `ev_bb`, `verdict`, `exploit{action,sizing,bluff_frequency,reasoning}` plus helpers `verdict_tone`, `tier`, `iterations`, `bot_type`.

- **Validation (HTTP 400 + `{"error": ...}`):** invalid card syntax, duplicate cards anywhere in hero + board, board length not in {0, 3, 4, 5}, `opponents` outside 1–8, unknown `bot_type`, non-numeric/negative pot or bet, bad JSON.
- **Math:** `equity_pct = win_pct + tie_pct / 2`; `required_equity_pct = to_call / (pot + to_call) * 100`; `ev_bb = equity * (pot + to_call) - to_call`. With `to_call = 0`, required equity is `0.0` and the verdict is **Free Check / Value Bet Opportunity**.
- **Verdict bands:** edge ≥ +2 pts → `+EV Call` (green); (−2, +2) → `Marginal Call` (amber); ≤ −2 → `-EV Fold` (red).
- **Tiers:** Nutted ≥ 75%, Strong 55–74%, Medium/Draw 35–54%, Weak < 35% (evaluated on the rounded equity returned to the client).
- `iterations` defaults to 4000 and is clamped to 200–20000.

### `GET /api/hands`

Returns the recent 20 hands (newest first), per-archetype stats, and overall stats:

```json
{
  "hands": [{"id": "...", "timestamp": "2026-12-29T21:00:00Z", "hero": ["Ah","Kd"], "board": ["Qs","Jh","2c"], "bot_type": "calling_station", "result": "win", "bb_delta": 12.5}],
  "stats": {"calling_station": {"hands_played": 2, "win_rate_pct": 50.0, "total_bb": 7.5, "bb_per_hand": 3.75, "label": "Calling Station", "style": "Loose-Passive"}, "...": {}},
  "overall": {"hands_played": 4, "win_rate_pct": 50.0, "total_bb": 11.25, "bb_per_hand": 2.81},
  "total_hands": 4,
  "recent_limit": 20
}
```

Stats aggregate **all** stored hands; only the `hands` list is truncated to the latest 20.

### `POST /api/hands`

```bash
curl -s -X POST http://localhost:5000/api/hands \
  -H 'Content-Type: application/json' \
  -d '{"hero":["Ah","Kd"],"board":["Qs","Jh","2c"],"bot_type":"calling_station","result":"win","bb_delta":12.5}'
```

Returns `201` with `{"hand": {...}}`. `id` and UTC `timestamp` are server-generated; the sign of `bb_delta` is normalised from `result` (wins are positive, losses negative). Writes are serialised with a lock and persisted atomically (`tempfile` in `storage/` + `fsync` + `os.replace`), so concurrent posts never lose updates.

### Other routes

- `GET /api/meta` — archetypes, streets, tiers for the UI.
- `GET /api/health` — `{"status": "ok"}`.
- Unknown `/api/*` routes → JSON `404`; wrong method → JSON `405`.

## Exploit matrix

`engine/exploits.py` is an explicit, deterministic lookup table: `EXPLOIT_MATRIX[bot_type][street][tier] -> {action, sizing, bluff_frequency, reasoning}`.

| Archetype | Style | Core exploit |
| --- | --- | --- |
| `nit` | Tight-Passive | Steal relentlessly when checked to; overfold to turn/river raises |
| `calling_station` | Loose-Passive | Thin value relentlessly; zero bluffs; fold to rare aggression |
| `tag` | Tight-Aggressive | Balanced play; attack capped check-back ranges; respect 3-bets |
| `lag` | Loose-Aggressive / Maniac | Trap strong hands; call down lighter; let them hang themselves |
| `trapper` | Slow-Player | Pot-control medium hands; beware sudden check-raises on dry boards |

Sizings are one of `None`, `Small`, `Medium`, `Large`, `Overbet`.

## Notes

- Monte Carlo uses a private RNG and private deck copy per request; treys' evaluator is read-only after import-time construction and its lazy deck cache is pre-warmed at import.
- A corrupt `storage/hands.json` is backed up as `storage/hands.corrupt-<UTC>.json` and re-initialised as `[]` rather than crashing the app.
- Learned bot profiles live in `storage/bot_profiles.json` (gitignored, written atomically via temp file + `fsync` + `os.replace`). A corrupt profile file is treated as empty rather than crashing the auto-player; override the path with `--profiles-path` or `GAMBIT_BOT_PROFILES_PATH`.
- If port 5000 is busy, start with `PORT=5001 ./run.sh`.
