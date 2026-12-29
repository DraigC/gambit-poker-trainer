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
    normalize_seat_name,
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
