"""Unit tests for persistent opponent profiling + learned-archetype classification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.profiler import (
    DEFAULT_MIN_HANDS,
    PROFILE_FIELDS,
    BotProfiler,
    classify_bot,
    default_profiles_path,
    empty_profile,
    evaluate_revealed_hand,
    format_learned_stats,
    format_learning_meter,
    format_learning_stats,
    format_profile_table,
    format_session_learning_table,
    learning_metrics,
    import_hand_history,
    main as profiler_main,
    normalize_seat_name,
    parse_hand_history,
    profile_summary,
)


# ---------------------------------------------------------------------------
# Stat updates + normalisation + persistence
# ---------------------------------------------------------------------------

def test_profile_counters_start_at_zero_and_seat_names_normalise() -> None:
    assert tuple(empty_profile()) == PROFILE_FIELDS
    assert all(v == 0 for v in empty_profile().values())
    assert normalize_seat_name("  Calling   Station ") == "calling station"
    assert normalize_seat_name("WENDY") == normalize_seat_name("wendy")
    assert normalize_seat_name(None) == "" and normalize_seat_name(42) == ""


def test_record_hand_updates_all_stats_and_saves_atomically(tmp_path: Path) -> None:
    path = tmp_path / "bot_profiles.json"
    profiler = BotProfiler(path)
    stats = profiler.record_hand(
        "  Bot   Alpha ",
        vpip=True,
        pfr=True,
        aggressive=True,
        bets_raises=3,
        calls=2,
        folds_to_bet=1,
        revealed_bluff=True,
        revealed_trap=False,
    )
    assert stats == {
        "hands_seen": 1,
        "vpip_hands": 1,
        "pfr_hands": 1,
        "bets_raises": 3,
        "calls": 2,
        "folds_to_bet": 1,
        "revealed_bluffs": 1,
        "revealed_traps": 0,
        "revealed_values": 0,
        "revealed_hands_count": 1,
    }
    assert profiler.get("bot alpha") == stats
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == {"bot alpha": stats}
    # No temp file left behind by the atomic replace.
    assert [p.name for p in tmp_path.iterdir()] == ["bot_profiles.json"]

    reloaded = BotProfiler(path)
    assert reloaded.get("BOT ALPHA") == stats
    assert reloaded.profiles == profiler.profiles
    # Returned dicts are copies; mutating them cannot corrupt the store.
    stats["hands_seen"] = 999
    assert profiler.get("bot alpha")["hands_seen"] == 1


def test_observe_dedupes_repeated_polls_and_tracks_actions_per_hand(tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    profiler = BotProfiler(path)
    # Repeated same poll status is counted once.
    profiler.observe("Wendy", "CALL", hand_id="h1", street="Preflop")
    profiler.observe("Wendy", "CALL", hand_id="h1", street="Preflop")
    p = profiler.get("Wendy")
    assert p["hands_seen"] == 1 and p["vpip_hands"] == 1 and p["calls"] == 1
    # New action within the same hand updates the action counters.
    p = profiler.observe("Wendy", "RAISE", hand_id="h1", street="Preflop")
    assert p["pfr_hands"] == 1 and p["bets_raises"] == 1
    # Folding while facing a bet increments folds_to_bet once.
    p = profiler.observe("Wendy", "FOLD", hand_id="h1", street="Flop", facing_bet=True)
    assert p["folds_to_bet"] == 1 and p["hands_seen"] == 1
    p = profiler.observe("Wendy", "FOLD", hand_id="h1", street="Flop", facing_bet=True)
    assert p["folds_to_bet"] == 1
    # Same status on a later street is a new action, not a duplicate poll.
    p = profiler.observe("Wendy", "FOLD", hand_id="h1", street="Turn", facing_bet=True)
    assert p["folds_to_bet"] == 1  # fold_counted once per hand
    # A new hand increments hands_seen once and accumulates.
    p = profiler.observe("Wendy", "CHECK", hand_id="h2", street="Preflop")
    assert p["hands_seen"] == 2 and p["bets_raises"] == 1 and p["calls"] == 1
    # record_action is a friendly alias for observe.
    p = profiler.record_action("Wendy", "BET", hand_id="h2", street="Flop")
    assert p["bets_raises"] == 2
    assert path.exists() and json.loads(path.read_text(encoding="utf-8"))["wendy"]["hands_seen"] == 2


def test_profiler_tolerates_corrupt_file_and_env_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GAMBIT_BOT_PROFILES_PATH", str(tmp_path / "env_profiles.json"))
    assert default_profiles_path() == tmp_path / "env_profiles.json"
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    profiler = BotProfiler(corrupt)
    assert profiler.profiles == {}
    profiler.record_hand("FreshBot")
    assert json.loads(corrupt.read_text(encoding="utf-8"))["freshbot"]["hands_seen"] == 1

    # Wrapped {"profiles": ...} files and malformed entries load gracefully.
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"profiles": {"Wendy": {"hands_seen": 4, "junk": 9}, "bad": "x"}}), encoding="utf-8")
    loaded = BotProfiler(wrapped)
    assert loaded.get("wendy")["hands_seen"] == 4
    assert loaded.get("wendy")["vpip_hands"] == 0
    assert loaded.get("bad")["hands_seen"] == 0


def test_profiler_prunes_and_ignores_split_pseudo_profile(tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({
        "split": {"hands_seen": 7, "calls": 2},
        "SPLIT POT": {"hands_seen": 3},
        "Wendy": {"hands_seen": 4},
    }), encoding="utf-8")
    profiler = BotProfiler(path)
    assert "split" not in profiler.profiles and "split pot" not in profiler.profiles
    assert profiler.profiles == {"wendy": empty_profile() | {"hands_seen": 4}}
    assert profiler.get("SPLIT") == empty_profile()
    # Stale "split" entries are removed from disk on normalization.
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert "split" not in on_disk and "split pot" not in on_disk
    assert on_disk["wendy"]["hands_seen"] == 4
    # Recording/observing SPLIT never creates a profile.
    assert profiler.record_hand("SPLIT", vpip=True) == empty_profile()
    assert profiler.observe("split pot", "SPLIT", hand_id="h1") == empty_profile()
    profiler.save()
    assert "split" not in json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Classification thresholds + min_hands fallback
# ---------------------------------------------------------------------------

def _profile(**overrides) -> dict[str, int]:
    p = empty_profile()
    p.update({k: int(v) for k, v in overrides.items()})
    return p


def test_classify_falls_back_until_min_hands_reached() -> None:
    below = _profile(hands_seen=DEFAULT_MIN_HANDS - 1, vpip_hands=9, bets_raises=20, calls=1)
    assert classify_bot(below, "nit") == "nit"
    assert classify_bot(below, "calling_station", min_hands=0) != "calling_station"
    at_min = dict(below, hands_seen=DEFAULT_MIN_HANDS)
    assert classify_bot(at_min, "nit") == "lag"
    assert classify_bot(None, "trapper") == "trapper"
    assert classify_bot(_profile(hands_seen=5), "bogus") == "calling_station"


def test_classify_all_five_archetypes() -> None:
    # Trapper: high revealed-trap rate (strong passive showdowns).
    trapper = _profile(
        hands_seen=10, revealed_hands_count=4, revealed_traps=2,
        vpip_hands=3, bets_raises=2, calls=10,
    )
    assert classify_bot(trapper, "tag") == "trapper"

    # Calling station: high VPIP >=45%, low AF <1.2 and low bluff rate.
    station = _profile(hands_seen=10, vpip_hands=5, calls=12, bets_raises=2)
    assert profile_summary(station)["vpip_pct"] == 50.0
    assert profile_summary(station)["af"] < 1.2
    assert classify_bot(station, "nit") == "calling_station"

    # LAG: high VPIP >=40% + high AF >=2.0.
    lag = _profile(hands_seen=10, vpip_hands=4, bets_raises=10, calls=5)
    assert profile_summary(lag)["af"] == 2.0
    assert classify_bot(lag, "nit") == "lag"

    # LAG also via high revealed-bluff rate even without loose stats.
    bluff_lag = _profile(
        hands_seen=10, vpip_hands=1, bets_raises=1, calls=4,
        revealed_hands_count=3, revealed_bluffs=1,
    )
    assert classify_bot(bluff_lag, "nit") == "lag"

    # Nit: tight VPIP <22% and low AF <1.5.
    nit = _profile(hands_seen=10, vpip_hands=1, bets_raises=2, calls=3)
    assert classify_bot(nit, "lag") == "nit"

    # TAG: everything else.
    tag = _profile(hands_seen=10, vpip_hands=3, bets_raises=4, calls=3)
    assert classify_bot(tag, "nit") == "tag"


def test_observer_detects_revealed_bluffs_and_traps_from_cards(tmp_path: Path) -> None:
    assert evaluate_revealed_hand(["7c", "2d"], ["As", "Ks", "Qh", "9d", "4c"])["is_weak"] is True
    strong = evaluate_revealed_hand(["As", "Ad"], ["Qh", "7c", "2d"])
    assert strong["is_strong"] is True and strong["is_weak"] is False
    assert evaluate_revealed_hand(["Ah", "Kd"], [])["valid"] is False

    # Aggressive player shows a high-card hand -> revealed bluff.
    profiler = BotProfiler(tmp_path / "p.json")
    profiler.observe("Bluffer", "BET", hand_id="1", street="Flop")
    profiler.observe(
        "Bluffer", "BET", hand_id="1", street="Flop",
        revealed_cards=["7c", "2d"], board_cards=["As", "Ks", "Qh", "9d", "4c"],
    )
    p = profiler.get("Bluffer")
    assert p["revealed_hands_count"] == 1 and p["revealed_bluffs"] == 1 and p["revealed_traps"] == 0

    # Passive player shows a strong hand -> revealed trap (counted once).
    profiler.observe("Trapper", "CHECK", hand_id="1", street="Flop")
    for _ in range(2):
        profiler.observe(
            "Trapper", "CHECK", hand_id="1", street="Flop",
            revealed_cards=["As", "Ad"], board_cards=["Qh", "7c", "2d"],
        )
    p = profiler.get("Trapper")
    assert p["revealed_hands_count"] == 1 and p["revealed_traps"] == 1 and p["revealed_bluffs"] == 0

    # record_hand evaluates supplied cards with the same rules.
    rec = profiler.record_hand(
        "SummaryBluffer", aggressive=True,
        revealed_cards=["7c", "2d"], board_cards=["As", "Ks", "Qh", "9d", "4c"],
    )
    assert rec["revealed_bluffs"] == 1 and rec["revealed_traps"] == 0
    rec = profiler.record_hand(
        "SummaryTrapper", aggressive=False,
        revealed_cards=["As", "Ad"], board_cards=["Qh", "7c", "2d"],
    )
    assert rec["revealed_traps"] == 1 and rec["revealed_bluffs"] == 0


def test_format_learned_stats_matches_hud_example() -> None:
    profile = _profile(
        hands_seen=24, vpip_hands=13, bets_raises=28, calls=10,
        revealed_hands_count=8, revealed_bluffs=3,
    )
    assert format_learned_stats(profile) == "24h | VPIP 54% AF 2.8 Bluff 38%"
    assert format_learning_stats(profile) == "24h, 8 rev | VPIP 54% AF 2.8 Bluff 38%"


def test_learning_metrics_tiers_bar_blend_and_clamping() -> None:
    cold = learning_metrics(None)
    assert cold == {"confidence_pct": 0, "tier": "Cold", "bar": "░░░░░░░░░░"}

    # Under min_hands stays Cold even though confidence is nonzero.
    ten = learning_metrics(_profile(hands_seen=10))
    assert ten["confidence_pct"] == 14 and ten["tier"] == "Cold"
    assert ten["bar"] == "█░░░░░░░░░"
    assert learning_metrics(_profile(hands_seen=10), min_hands=5)["tier"] == "Cold"

    # 25 hands (35%) + 5 reveals (10%) = 45% -> Warming.
    warming = learning_metrics(_profile(hands_seen=25, revealed_hands_count=5))
    assert warming["confidence_pct"] == 45 and warming["tier"] == "Warming"
    assert warming["bar"] == "█████░░░░░"

    # 40 hands (56%) + 9 reveals (18%) = 74% -> Solid, 7 filled slots.
    solid = learning_metrics(_profile(hands_seen=40, revealed_hands_count=9))
    assert solid == {"confidence_pct": 74, "tier": "Solid", "bar": "███████░░░"}

    # 50+ hands and 15+ reveals saturate at 100% Locked.
    locked = learning_metrics(_profile(hands_seen=120, revealed_hands_count=40))
    assert locked == {"confidence_pct": 100, "tier": "Locked", "bar": "██████████"}

    # Exact tier boundary: 50% Solid, 80% Locked.
    assert learning_metrics(_profile(hands_seen=50, revealed_hands_count=4))["confidence_pct"] == 78
    assert learning_metrics(_profile(hands_seen=50, revealed_hands_count=4))["tier"] == "Solid"
    assert learning_metrics(_profile(hands_seen=50, revealed_hands_count=5))["confidence_pct"] == 80
    assert learning_metrics(_profile(hands_seen=50, revealed_hands_count=5))["tier"] == "Locked"

    profile = _profile(hands_seen=40, revealed_hands_count=9)
    assert format_learning_meter(profile) == "███████░░░ 74% Solid"


def test_format_session_learning_table_contains_all_columns() -> None:
    profiles = {
        "Alexandra": _profile(
            hands_seen=102, vpip_hands=17, bets_raises=26, calls=10,
            revealed_hands_count=18, revealed_bluffs=0,
        ),
        "Jade": _profile(hands_seen=40, revealed_hands_count=9, vpip_hands=20, calls=8),
    }
    table = format_session_learning_table(profiles)
    assert "Name" in table and "Meter" in table and "Tier" in table
    assert "Archetype" in table and "Hands" in table and "Rev" in table
    assert "Alexandra" in table and "Jade" in table
    assert "100%" in table and "Locked" in table and "Solid" in table
    assert "Calling Station" in table and "TAG" in table
    assert "17%/2.6/0%" in table

# ---------------------------------------------------------------------------
# Showdown helper + PokerStars hand-history import
# ---------------------------------------------------------------------------

def test_observe_showdown_records_bluff_trap_and_value(tmp_path: Path) -> None:
    profiler = BotProfiler(tmp_path / "p.json")
    board = ["As", "Ks", "Qh", "9d", "4c"]
    profiler.observe_showdown("Bluffy", ["7c", "2d"], board, "BET", hand_id="1", street="River")
    profiler.observe_showdown("Trappy", ["Ah", "Ad"], board, "CHECK", hand_id="2", street="River")
    profiler.observe_showdown("Valuer", ["Qs", "Qc"], board, "BET", hand_id="3", street="River")
    assert profiler.get("Bluffy")["revealed_hands_count"] == 1
    assert profiler.get("Bluffy")["revealed_bluffs"] == 1
    assert profiler.get("Trappy")["revealed_traps"] == 1
    assert profiler.get("Valuer")["revealed_values"] == 1
    assert profiler.get("Valuer")["revealed_bluffs"] == 0


POKERSTARS_SAMPLE = """PokerStars Hand #1: Hold'em No Limit ($1/$2) - 2026/12/29 16:54:05 UTC
Table 'Gambit Bots' 6-max Seat #2 is the button
Seat 1: tryhard4159 (200 in chips)
Seat 2: Wendy (200 in chips)
Seat 3: Jade (200 in chips)
Seat 4: Nelson (200 in chips)
Nelson: posts small blind 1
Jade: posts big blind 2
*** HOLE CARDS ***
Dealt to tryhard4159 [8d 9d]
Wendy: folds
tryhard4159: raises 3 to 5
Jade: calls 3
Nelson: folds
*** FLOP *** [Qh 6d 5s]
Jade: checks
tryhard4159: bets 6
Jade: folds
tryhard4159 collected 12 from pot
*** SUMMARY ***
Total pot 12 | Rake 0
Board [Qh 6d 5s]
Seat 1: tryhard4159 collected (12)
Seat 2: Wendy folded before Flop (didn't bet)
Seat 3: Jade folded on the Flop
Seat 4: Nelson folded before Flop

PokerStars Hand #2: Hold'em No Limit ($1/$2) - 2026/12/29 17:01:00 UTC
Table 'Gambit Bots' 6-max Seat #2 is the button
Seat 1: tryhard4159 (200 in chips)
Seat 2: Wendy (200 in chips)
Seat 3: Jade (200 in chips)
Wendy: posts small blind 1
Jade: posts big blind 2
*** HOLE CARDS ***
Dealt to tryhard4159 [Ah Kd]
tryhard4159: raises 4 to 6
Wendy: calls 4
Jade: folds
*** FLOP *** [As 7c 2d]
Wendy: checks
tryhard4159: bets 8
Wendy: calls 8
*** TURN *** [As 7c 2d] [9h]
Wendy: checks
tryhard4159: checks
*** RIVER *** [As 7c 2d 9h] [4s]
Wendy: bets 20
tryhard4159: calls 20
*** SHOW DOWN ***
tryhard4159: shows [Ah Kd] (a pair of Aces)
Wendy: shows [5c 6d] (high card Ace)
tryhard4159 collected 68 from pot
*** SUMMARY ***
Total pot 68 | Rake 0
Board [As 7c 2d 9h 4s]
Seat 1: tryhard4159 showed [Ah Kd] and won (68) with a pair of Aces
Seat 2: Wendy showed [5c 6d] and lost with high card Ace
Seat 3: Jade folded before Flop
"""


def test_parse_pokerstars_hand_history_extracts_seats_actions_and_reveals() -> None:
    hands = parse_hand_history(POKERSTARS_SAMPLE)
    assert len(hands) == 2
    first, second = hands
    assert first["hero"] == "tryhard4159"
    assert set(first["bots"]) == {"Wendy", "Jade", "Nelson"}
    assert first["stats"]["Jade"]["vpip"] is True
    assert first["stats"]["Jade"]["calls"] == 1
    assert first["stats"]["Jade"]["folds_to_bet"] == 1
    assert first["stats"]["Nelson"]["folds_to_bet"] == 1
    assert second["board"] == ["As", "7c", "2d", "9h", "4s"]
    assert second["revealed"]["Wendy"] == ["5c", "6d"]
    assert second["stats"]["Wendy"]["vpip"] is True
    assert second["stats"]["Wendy"]["calls"] == 2
    assert second["stats"]["Wendy"]["bets_raises"] == 1
    assert parse_hand_history("") == [] and parse_hand_history(None) == []


def test_import_hand_history_updates_profiles_and_cli_prints_summary(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    hh_path = tmp_path / "hand_history_gambit_test.txt"
    hh_path.write_text(POKERSTARS_SAMPLE, encoding="utf-8")
    profiles_path = tmp_path / "bot_profiles.json"

    rc = profiler_main(["--import-hh", str(hh_path), "--profiles-path", str(profiles_path)])
    assert rc == 0
    output = capsys.readouterr().out
    assert "Wendy" in output and "Jade" in output and "Nelson" in output
    assert "Archetype" in output and "tryhard4159" not in output

    on_disk = json.loads(profiles_path.read_text(encoding="utf-8"))
    assert set(on_disk) == {"wendy", "jade", "nelson"}
    assert "tryhard4159" not in on_disk
    wendy = on_disk["wendy"]
    assert wendy["hands_seen"] == 2
    assert wendy["vpip_hands"] == 1 and wendy["pfr_hands"] == 0
    assert wendy["calls"] == 2 and wendy["bets_raises"] == 1
    assert wendy["folds_to_bet"] == 1
    assert wendy["revealed_hands_count"] == 1 and wendy["revealed_bluffs"] == 1
    jade = on_disk["jade"]
    assert jade["hands_seen"] == 2 and jade["vpip_hands"] == 1
    assert jade["calls"] == 1 and jade["folds_to_bet"] == 2
    nelson = on_disk["nelson"]
    assert nelson["hands_seen"] == 1 and nelson["folds_to_bet"] == 1

    # Re-importing accumulates (does not reset) existing profiles.
    merged = import_hand_history(hh_path, profiles_path=profiles_path)
    assert merged["Wendy"]["hands_seen"] == 4
    assert json.loads(profiles_path.read_text(encoding="utf-8"))["wendy"]["hands_seen"] == 4

    # Table helper remains usable directly for already-loaded profiles.
    table = format_profile_table({"Wendy": on_disk["wendy"]})
    assert "Wendy" in table and "Archetype" in table

