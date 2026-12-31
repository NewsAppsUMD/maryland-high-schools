"""Current-season scores for the static site.

Reads ``data/scores/<school year>/<sport>.csv`` (written by
``scripts/fetch_scores.py``) and shapes it for the /scores/ pages and the scores
section of each school page. Only the latest school year of each sport is used.

Team names are shown exactly as MPSSAA lists them. A name links to a school page
only if it resolves to a known school that MPSSAA lists as a home team somewhere in
the scores; that keeps private and out-of-state opponents with similar names
("Salisbury School") from linking to the wrong school.

No win-loss records are computed: some games are unscored, listed twice, or name a
winner that contradicts the score, so MPSSAA's standings remain the reference.
"""
from __future__ import annotations

import csv
import datetime
import re
from pathlib import Path

SCORES_DIR = Path(__file__).resolve().parent / "data" / "scores"

# score slug -> (display name, season, sport page slug or None)
SPORTS = {
    "football": ("Football", "fall", "football"),
    "boys-soccer": ("Boys Soccer", "fall", "boys-soccer"),
    "girls-soccer": ("Girls Soccer", "fall", "girls-soccer"),
    "field-hockey": ("Field Hockey", "fall", "field-hockey"),
    "girls-volleyball": ("Volleyball", "fall", "volleyball"),
    "girls-flag-football": ("Girls Flag Football", "fall", None),
    "boys-basketball": ("Boys Basketball", "winter", "boys-basketball"),
    "girls-basketball": ("Girls Basketball", "winter", "girls-basketball"),
    "dual-wrestling": ("Dual Wrestling", "winter", "wrestling"),
    "baseball": ("Baseball", "spring", "baseball"),
    "softball": ("Softball", "spring", "softball"),
    "boys-lacrosse": ("Boys Lacrosse", "spring", "boys-lacrosse"),
    "girls-lacrosse": ("Girls Lacrosse", "spring", "girls-lacrosse"),
}

_NOT_A_GAME = re.compile(r"^(bye|no game.*)$", re.IGNORECASE)
_DULL_NOTES = {"", "0", "n/a", "tie"}


def _parse_date(text: str) -> datetime.date | None:
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        return None


def short_date(date: datetime.date) -> str:
    return f"{date:%b} {date.day}, {date.year}"


def outcome(row: dict) -> str:
    """'home', 'away', 'tie', 'conflict' (listed winner contradicts score) or ''."""
    listed = {row["home_team"]: "home", row["away_team"]: "away"}.get(row["winner"], "")
    home, away = row["home_score"], row["away_score"]
    if not (home.isdigit() and away.isdigit()):
        return listed
    if int(home) == int(away):
        return listed or "tie"  # level with a winner: penalties, criteria, etc.
    scored = "home" if int(home) > int(away) else "away"
    return "conflict" if listed and listed != scored else scored


def load_scores(scores_dir: Path = SCORES_DIR) -> dict[str, dict]:
    """{sport slug: {..., games}} for each sport's latest school year on file."""
    sports: dict[str, dict] = {}
    for slug, (name, season, sport_page) in SPORTS.items():
        paths = sorted(scores_dir.glob(f"*/{slug}.csv"))
        if not paths:
            continue
        path = paths[-1]
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        games = []
        for row in rows:
            date = _parse_date(row["game_date"])
            if date is None or any(_NOT_A_GAME.match(row[t]) for t in ("home_team", "away_team")):
                continue
            note = row["result_note"]
            games.append({
                **row, "date": date, "date_label": short_date(date),
                "outcome": outcome(row),
                "has_score": bool(row["home_score"] and row["away_score"]),
                "note": "" if note.lower() in _DULL_NOTES else note,
            })
        if not games:
            continue
        games.sort(key=lambda g: (g["date"], g["home_team"]))
        modified = max(r["modified_at"] for r in rows)[:10]
        updated = _parse_date(modified)
        sports[slug] = {
            "slug": slug, "name": name, "season": season, "sport_page": sport_page,
            "school_year": path.parent.name, "csv_path": path, "games": games,
            "scored": sum(g["has_score"] for g in games),
            "last_date": games[-1]["date_label"],
            "updated": short_date(updated) if updated else "",
        }
    return sports


def link_schools(sports: dict[str, dict], registry) -> dict[str, list[dict]]:
    """Attach school links to every game; return {school slug: [sport, ...]}.

    Each sport entry holds that school's games in date order, from its point of view.
    """
    def resolve(name: str):
        return registry.by_key.get(registry.norm(name))

    members = {s.slug for e in sports.values() for g in e["games"]
               if (s := resolve(g["home_team"]))}
    by_school: dict[str, list[dict]] = {}
    for entry in sports.values():
        per_school: dict[str, list[dict]] = {}
        for g in entry["games"]:
            for side, other in (("home", "away"), ("away", "home")):
                school = resolve(g[f"{side}_team"])
                slug = school.slug if school and school.slug in members else ""
                g[f"{side}_slug"] = slug
                if slug:
                    per_school.setdefault(slug, []).append((g, side, other))
        for slug, items in per_school.items():
            by_school.setdefault(slug, []).append({
                "slug": entry["slug"], "name": entry["name"],
                "school_year": entry["school_year"],
                "games": [_school_view(g, side, other) for g, side, other in items],
            })
    return by_school


def _school_view(g: dict, side: str, other: str) -> dict:
    letter = {side: "W", other: "L", "tie": "T"}.get(g["outcome"], "")
    return {
        "date_label": g["date_label"], "letter": letter,
        "opponent": g[f"{other}_team"], "opponent_slug": g[f"{other}_slug"],
        "score": f"{g[f'{side}_score']}–{g[f'{other}_score']}" if g["has_score"] else "",
        "conflict": g["outcome"] == "conflict",
        "note": g["note"], "round": g["round"],
    }
