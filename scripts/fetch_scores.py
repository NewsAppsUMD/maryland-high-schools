#!/usr/bin/env python3
"""Fetch current-season game scores from MPSSAA's Schedules & Live Results page.

Collected with permission, for the current season of each sport. The page at
https://www.mpssaa.org/live-scores/ is backed by two JSON routes:

  recent-results?sport=<slug>   regular season
  games/<bracket id>            postseason (ids are embedded in the page)

One CSV is written per sport: ``data/scores/<school year>/<sport>.csv``. The site
only shows each sport's latest season, so a new school year starts a new file and
earlier files are left alone.

* Only the columns in ``FIELDS`` are written. The postseason feed also carries
  school contacts' email addresses; those are never saved.
* A sport is written only if every game the feed reports was received, and an
  existing file is not replaced by a much smaller one (see ``--allow-shrink``).
* Requests are sequential with a pause, and any HTTP error stops the run.

Games the site lists as completed can lack a score (not reported, or cancelled).
They are kept with blank scores. ``winner`` is what the source states, not derived
from the score. A mistyped date is kept as the site has it and
counted as "bad date" in the output. ``mismatch`` is the feed's own flag, passed through unchanged.

Usage:
  uv run scripts/fetch_scores.py                      # every sport
  uv run scripts/fetch_scores.py --sport football --sport baseball
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PAGE_URL = "https://www.mpssaa.org/live-scores/"
API_URL = "https://www.mpssaa.org/wp-json/smartsheet-sports/v1/"
USER_AGENT = "maryland-scores-fetcher/1.0"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "scores"
PAGE_SIZE = 500  # the API's maximum
SHRINK_LIMIT = 0.9
DATE_RE = re.compile(r"20\d\d-\d\d-\d\d")

FIELDS = (
    "sport", "school_year", "stage", "game_date", "home_team", "away_team",
    "home_score", "away_score", "winner", "status", "result_note",
    "classification", "region", "round", "week", "home_seed", "away_seed",
    "game_site", "mismatch", "source_row", "modified_at",
)


class FetchError(RuntimeError):
    """The feed did not return what it said it would."""


def parse_sports(html: str) -> dict[str, dict]:
    """The page's embedded {slug: {name, state, bracket}} configuration."""
    start = html.find('"sports":{')
    if start < 0:
        raise FetchError("sports configuration not found in the scores page")
    sports, _ = json.JSONDecoder().raw_decode(html[start + len('"sports":'):])
    return sports


def school_year(game_date: str) -> str:
    """'2026-10-31' -> '2026-27'; the school year turns over on July 1."""
    year, month = int(game_date[:4]), int(game_date[5:7])
    first = year if month >= 7 else year - 1
    return f"{first}-{(first + 1) % 100:02d}"


def _text(value) -> str:
    return "" if value is None else " ".join(str(value).split())


def normalize(game: dict, sport: str, stage: str) -> dict[str, str]:
    """Map one feed game onto FIELDS. Anything not named here is dropped."""
    if stage == "regular":
        result = _text(game.get("result"))
        winner = {"Win": game.get("school"), "Loss": game.get("opponent")}.get(result)
        note = "" if result in ("Win", "Loss") else result
        classification = game.get("classification")
    else:
        winner = game.get("winning_school")
        note = game.get("ot_result")
        classification = _text(game.get("classification")).removeprefix("Class ")
    date = _text(game.get("game_date"))
    row = {
        "sport": sport, "school_year": school_year(date) if DATE_RE.fullmatch(date) else "",
        "stage": stage, "game_date": date, "winner": winner, "result_note": note,
        "classification": classification,
        "mismatch": "true" if game.get("mismatch") else "",
        "source_row": game.get("row_number"),
    }
    for field in ("home_team", "away_team", "home_score", "away_score", "status",
                  "region", "round", "week", "home_seed", "away_seed", "game_site",
                  "modified_at"):
        row[field] = game.get(field)
    row = {field: _text(row[field]) for field in FIELDS}
    leaked = [f for f, v in row.items() if "@" in v]
    if leaked:
        raise FetchError(f"{sport}: possible email address in {', '.join(leaked)}")
    return row


def fetch_all(get_json, path: str, params: dict) -> list[dict]:
    """Page through a route until every game it reports has been received."""
    games: list[dict] = []
    while True:
        query = {**params, "limit": PAGE_SIZE, "offset": len(games)}
        data = get_json(f"{API_URL}{path}?{urllib.parse.urlencode(query)}")
        batch = data.get("games") or []
        games.extend(batch)
        if len(games) >= data["total"] or not batch:
            break
    if len(games) != data["total"]:
        raise FetchError(f"{path}: received {len(games)} of {data['total']} games")
    return games


def fill_season(rows: list[dict]) -> list[dict]:
    """Give undated games the latest season among the rest of their own feed.

    A blank or mistyped date ("1/52027") can't place a game by itself. The date is
    left exactly as the source has it. Regular season and postseason are filled
    separately because the postseason feed can still hold last year's bracket.
    """
    latest = max((r["school_year"] for r in rows), default="")
    for r in rows:
        r["school_year"] = r["school_year"] or latest
    return rows


def collect_sport(get_json, sport: str, bracket: str) -> tuple[list[dict], int]:
    """Current-season rows for a sport, and how many older games were left out."""
    rows = fill_season([normalize(g, sport, "regular") for g in fetch_all(
        get_json, "recent-results", {"sport": sport, "status": "completed"})])
    if bracket:
        rows += fill_season([normalize(g, sport, "postseason") for g in fetch_all(
            get_json, f"games/{bracket}", {"status": "completed"})])
    if not rows:
        return [], 0
    current = max(r["school_year"] for r in rows)
    if not current:
        raise FetchError(f"{sport}: no game has a usable date")
    kept = [r for r in rows if r["school_year"] == current]
    kept.sort(key=lambda r: (r["game_date"], r["stage"] == "postseason",
                             r["home_team"], r["away_team"], int(r["source_row"] or 0)))
    return kept, len(rows) - len(kept)


def write_rows(rows: list[dict], out_dir: Path, *, allow_shrink: bool = False) -> Path:
    path = out_dir / rows[0]["school_year"] / f"{rows[0]['sport']}.csv"
    if path.exists() and not allow_shrink:
        with path.open(newline="", encoding="utf-8") as f:
            before = sum(1 for _ in csv.DictReader(f))
        if len(rows) < before * SHRINK_LIMIT:
            raise FetchError(f"{path.name}: feed has {len(rows)} games but the saved file "
                             f"has {before}; check the site, then use --allow-shrink")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_getter(delay: float):
    def get(url: str) -> str:
        time.sleep(delay)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed host)
            return resp.read().decode("utf-8")
    return get


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sport", action="append", help="sport slug; repeatable (default: all)")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--allow-shrink", action="store_true",
                        help="replace a saved file even if the feed now has far fewer games")
    args = parser.parse_args(argv)

    get = make_getter(args.delay)
    try:
        sports = parse_sports(get(PAGE_URL))
        unknown = set(args.sport or ()) - set(sports)
        if unknown:
            parser.error(f"unknown sport(s) {sorted(unknown)}; choose from {sorted(sports)}")
        for sport in args.sport or sports:
            rows, older = collect_sport(lambda u: json.loads(get(u)), sport,
                                        sports[sport].get("bracket") or "")
            if not rows:
                print(f"{sport:20} no games")
                continue
            path = write_rows(rows, args.out, allow_shrink=args.allow_shrink)
            post = sum(r["stage"] == "postseason" for r in rows)
            scored = sum(bool(r["home_score"] and r["away_score"]) for r in rows)
            bad = sum(not DATE_RE.fullmatch(r["game_date"]) for r in rows)
            print(f"{sport:20} {rows[0]['school_year']}  regular {len(rows) - post:5}  "
                  f"postseason {post:4}  with score {scored:5}  older skipped {older:4}  "
                  f"bad date {bad}")
    except (FetchError, urllib.error.URLError, OSError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
