"""Tests for scripts/fetch_scores.py (no network)."""
import csv
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
import fetch_scores as fs  # noqa: E402

REGULAR = {"school": "Perryville", "opponent": "Bel Air", "home_team": "Bel Air",
           "away_team": "Perryville", "home_score": 0, "away_score": 1, "result": "Win",
           "game_date": "2026-10-23", "classification": "1A", "region": "East I",
           "status": "completed", "row_number": 581}
POST = {"home_team": "Catonsville", "away_team": "Chesapeake-AA", "home_score": 1,
        "away_score": 1, "winning_school": "Chesapeake-AA", "ot_result": "4-3 PK",
        "classification": "Class 3A", "round": "State Finals", "game_date": "2026-11-21",
        "home_contact": "a@example.org", "visiting_contact": "b@example.org",
        "status": "completed", "row_number": 19}


def feed(regular, post=()):
    def get_json(url):
        parts = urlparse(url)
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        games = list(post if "/games/" in parts.path else regular)
        offset = int(q["offset"])
        return {"total": len(games), "games": games[offset:offset + int(q["limit"])]}
    return get_json


@pytest.mark.parametrize("date,expected", [
    ("2026-10-31", "2026-27"), ("2026-05-04", "2025-26"),
    ("2026-06-30", "2025-26"), ("2026-07-01", "2026-27"), ("2099-12-01", "2099-00")])
def test_school_year(date, expected):
    assert fs.school_year(date) == expected


def test_parse_sports():
    html = 'x = {"restUrl":"u","sports":{"tennis":{"name":"Tennis","bracket":""}}};</script>'
    assert fs.parse_sports(html) == {"tennis": {"name": "Tennis", "bracket": ""}}
    with pytest.raises(fs.FetchError):
        fs.parse_sports("<html></html>")


def test_regular_winner_comes_from_the_reporting_school():
    row = fs.normalize(REGULAR, "boys-soccer", "regular")
    assert (row["winner"], row["home_score"], row["away_score"]) == ("Perryville", "0", "1")
    assert fs.normalize({**REGULAR, "result": "Loss"}, "s", "regular")["winner"] == "Bel Air"


def test_unscored_and_cancelled_games_stay_blank():
    row = fs.normalize({**REGULAR, "home_score": None, "away_score": None,
                        "result": "Cancelled"}, "s", "regular")
    assert (row["home_score"], row["winner"], row["result_note"]) == ("", "", "Cancelled")


def test_postseason_drops_contacts():
    row = fs.normalize(POST, "boys-soccer", "postseason")
    assert set(row) == set(fs.FIELDS)
    assert not any("@" in v for v in row.values())
    assert (row["winner"], row["result_note"], row["classification"]) == (
        "Chesapeake-AA", "4-3 PK", "3A")


def test_email_in_a_kept_field_stops_the_run():
    with pytest.raises(fs.FetchError):
        fs.normalize({**POST, "game_site": "ask a@example.org"}, "s", "postseason")


def test_fetch_all_pages_and_rejects_short_feeds(monkeypatch):
    monkeypatch.setattr(fs, "PAGE_SIZE", 2)
    games = [{"row_number": i} for i in range(5)]
    assert fs.fetch_all(feed(games), "recent-results", {}) == games
    with pytest.raises(fs.FetchError):
        fs.fetch_all(lambda url: {"total": 5, "games": []}, "recent-results", {})


def test_collect_leaves_out_last_seasons_bracket():
    old = {**POST, "game_date": "2026-03-12"}
    rows, older = fs.collect_sport(feed([REGULAR], [old]), "boys-basketball", "abc")
    assert [r["stage"] for r in rows] == ["regular"] and older == 1


def test_write_refuses_to_shrink(tmp_path):
    rows, _ = fs.collect_sport(feed([REGULAR] * 10), "boys-soccer", "")
    path = fs.write_rows(rows, tmp_path)
    assert path == tmp_path / "2026-27" / "boys-soccer.csv"
    with pytest.raises(fs.FetchError):
        fs.write_rows(rows[:5], tmp_path)
    fs.write_rows(rows[:5], tmp_path, allow_shrink=True)
    assert len(list(csv.DictReader(path.open()))) == 5


def test_mistyped_date_is_kept_verbatim_in_the_current_season():
    rows, older = fs.collect_sport(feed([REGULAR, {**REGULAR, "game_date": "1/52027"}]), "s", "")
    assert older == 0
    assert {(r["game_date"], r["school_year"]) for r in rows} == {
        ("2026-10-23", "2026-27"), ("1/52027", "2026-27")}


def test_undated_game_in_last_seasons_bracket_is_left_out():
    old = {**POST, "game_date": "2026-03-12"}
    rows, older = fs.collect_sport(feed([REGULAR], [old, {**old, "game_date": None}]), "s", "abc")
    assert [r["stage"] for r in rows] == ["regular"] and older == 2
