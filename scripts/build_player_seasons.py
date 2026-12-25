"""
Build data/marts/player_seasons.csv: one row per (season, team, player) with the
number of matches the player was named in that team's XI.

This mirrors MARTS.PLAYER_SEASONS in sql/05_agent_setup.sql, so the local
DuckDB backend has the same table the Snowflake agent queries.

Usage:
    python scripts/build_player_seasons.py            # reads data/ipl_json/*.json
"""
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict

SRC = "data/ipl_json/*.json"
OUT = "data/marts/player_seasons.csv"

matches: dict[tuple[int, str, str], set[str]] = defaultdict(set)
for path in sorted(glob.glob(SRC)):
    with open(path) as f:
        match = json.load(f)
    info = match["info"]
    season = int(info["dates"][0][:4])
    match_id = path.rsplit("/", 1)[-1].removesuffix(".json")
    for team, players in info.get("players", {}).items():
        for player in players:
            matches[(season, team, player)].add(match_id)

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["SEASON", "TEAM", "PLAYER", "MATCHES"])
    for (season, team, player), ids in sorted(matches.items()):
        writer.writerow([season, team, player, len(ids)])

print(f"Wrote {len(matches)} rows to {OUT}")
