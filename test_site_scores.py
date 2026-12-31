"""Tests for current-season scores on the site (site_scores.py)."""
import csv
import re

import pytest

import build_site as bs
import site_scores as ss
from scripts.fetch_scores import FIELDS


def row(home, away, hs="", as_="", winner="", **kw):
    return {**dict.fromkeys(FIELDS, ""), "sport": "football", "stage": "regular",
            "game_date": "2026-10-31", "home_team": home, "away_team": away,
            "home_score": hs, "away_score": as_, "winner": winner,
            "modified_at": "2026-12-07T18:38:22Z", **kw}


def write(tmp_path, rows, year="2026-27", sport="football"):
    path = tmp_path / year / f"{sport}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture(scope="module")
def registry():
    am, cd = bs.load_aliases()
    return bs.build_school_index(bs.load_books(), bs.make_normalizer(am), cd)


@pytest.mark.parametrize("hs,as_,winner,expected", [
    ("42", "3", "A", "home"), ("9", "10", "", "away"), ("13", "11", "B", "conflict"),
    ("1", "1", "", "tie"), ("1", "1", "B", "away"), ("", "", "A", "home"),
    ("", "", "", ""), ("7 - FFT", "0", "A", "home")])
def test_outcome(hs, as_, winner, expected):
    assert ss.outcome(row("A", "B", hs, as_, winner)) == expected


def test_load_uses_latest_year_and_drops_non_games(tmp_path):
    write(tmp_path, [row("Old", "Older", "1", "0")], year="2025-26")
    write(tmp_path, [row("Allegany", "Fort Hill", "3", "42"), row("Sherwood", "Bye"),
                     row("Bowie", "Laurel", game_date="1/52027")])
    entry = ss.load_scores(tmp_path)["football"]
    assert entry["school_year"] == "2026-27"
    assert [g["home_team"] for g in entry["games"]] == ["Allegany"]
    assert (entry["last_date"], entry["updated"]) == ("Oct 31, 2026", "Dec 7, 2026")


def test_links_only_schools_that_report_to_mpssaa(tmp_path, registry):
    write(tmp_path, [row("Allegany", "Fort Hill", "3", "42", "Fort Hill"),
                     row("Fort Hill", "Salisbury School", "5", "0")])
    scores = ss.load_scores(tmp_path)
    by_school = ss.link_schools(scores, registry[0])
    assert set(by_school) == {"allegany", "fort-hill"}
    first = by_school["allegany"][0]["games"][0]
    assert (first["letter"], first["score"], first["opponent_slug"]) == ("L", "3–42", "fort-hill")
    assert by_school["fort-hill"][0]["games"][1]["opponent_slug"] == ""


def test_site_build_with_and_without_scores(tmp_path, registry):
    reg, report = registry
    books = bs.load_books()
    write(tmp_path / "d", [row("Allegany", "Fort Hill", "3", "42", "Fort Hill"),
                           row("Fort Hill", "Bowie", "13", "11", "Bowie")])
    plain = bs.build_site(reg, report, tmp_path / "plain", books)
    assert not (tmp_path / "plain" / "scores").exists()
    assert "scores/index.html" not in (tmp_path / "plain" / "index.html").read_text()

    out = tmp_path / "site"
    counts = bs.build_site(reg, report, out, books, ss.load_scores(tmp_path / "d"))
    assert counts["pages"] == plain["pages"] + 2
    page = (out / "scores" / "football" / "index.html").read_text()
    assert re.search(r'<strong><a href="../../schools/fort-hill/index.html">Fort Hill</a></strong>', page)
    assert page.count('<span class="tag">winner unclear</span>') == 1
    assert (out / "scores" / "football.csv").exists()
    assert "L 3–42" in (out / "schools" / "allegany" / "index.html").read_text()
    assert "scores/football/index.html" in (out / "sports" / "football" / "index.html").read_text()


def test_committed_scores_have_no_email_addresses():
    for path in ss.SCORES_DIR.glob("*/*.csv"):
        assert "@" not in path.read_text(encoding="utf-8"), path
