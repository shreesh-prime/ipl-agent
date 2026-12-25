"""Player name lookup, run before SQL generation.

Why: the eval's v3 run asked for "Kohli's strike rate by phase". Told to match
names with ILIKE, the model wrote BATTER ILIKE '%Kohli%', which also caught
T Kohli, a different player, and silently added his balls in. A prompt rule
can't fix that reliably, because the model doesn't know which names exist.

So this step finds the real player names that share a word with the question
("Kohli" -> V Kohli, T Kohli) and hands them to the model with enough context
(matches, seasons) to pick the right one and write an exact WHERE BATTER = '...'.
It's a plain lookup, with no extra model call.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .db import Backend

# Words that appear in questions but should never be treated as part of a player's name.
_STOP = {
    "the", "and", "for", "who", "what", "which", "how", "many", "much", "most", "least", "best", "worst",
    "has", "had", "have", "did", "does", "was", "were", "with", "his", "her", "their", "than", "that",
    "this", "from", "into", "each", "every", "all", "any", "across", "career", "season", "seasons",
    "ipl", "runs", "run", "wickets", "wicket", "balls", "ball", "over", "overs", "death", "middle",
    "powerplay", "phase", "phases", "rate", "strike", "economy", "average", "score", "scored", "team",
    "teams", "played", "play", "player", "players", "match", "matches", "innings", "highest", "lowest",
    "top", "minimum", "least", "between", "combined", "history", "single", "batter", "bowler",
    "franchise", "franchises", "different", "percentage", "boundaries", "boundary", "dot", "centuries",
    "kings", "super", "royal", "challengers", "indians", "capitals", "riders", "knight", "sunrisers",
    "titans", "giants", "royals", "chargers", "lions", "warriors", "daredevils", "punjab", "mumbai",
    "chennai", "delhi", "kolkata", "rajasthan", "hyderabad", "gujarat", "lucknow", "pune", "bangalore",
    "bengaluru", "deccan", "kochi", "tuskers", "kerala", "rising", "supergiant", "supergiants",
}

MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Player:
    name: str
    matches: int
    first_season: int
    last_season: int


class NameIndex:
    def __init__(self, players: list[Player]) -> None:
        self.players = players
        self._by_word: dict[str, list[Player]] = {}
        for p in players:
            for word in re.findall(r"[A-Za-z]+", p.name):
                if len(word) >= 3:  # skip initials like 'V', 'MS', 'AB'
                    self._by_word.setdefault(word.lower(), []).append(p)
        for group in self._by_word.values():
            group.sort(key=lambda p: -p.matches)

    @classmethod
    def from_backend(cls, backend: Backend) -> "NameIndex":
        result = backend.run(
            """SELECT PLAYER, SUM(MATCHES) AS MATCHES, MIN(SEASON) AS FIRST_SEASON, MAX(SEASON) AS LAST_SEASON
               FROM MARTS.PLAYER_SEASONS GROUP BY PLAYER""",
            max_rows=10_000,
        )
        return cls([Player(str(n), int(m), int(f), int(l)) for n, m, f, l in result.rows])

    def lookup(self, question: str) -> dict[str, list[Player]]:
        """Map each name-like word in the question to the players whose name contains it."""
        found: dict[str, list[Player]] = {}
        for word in re.findall(r"[A-Za-z]+", question):
            key = word.lower()
            if len(key) < 3 or key in _STOP or key in found:
                continue
            if key in self._by_word:
                found[key] = self._by_word[key]
        return found

    def hint(self, question: str) -> str:
        """Text appended to the question for the model; empty if no names matched."""
        found = self.lookup(question)
        if not found:
            return ""
        lines = ["Players in the data whose names match words in the question:"]
        for word, players in found.items():
            shown = ", ".join(
                f"'{p.name}' ({p.matches} matches, {p.first_season}-{p.last_season})"
                for p in players[:MAX_CANDIDATES]
            )
            more = f", and {len(players) - MAX_CANDIDATES} more" if len(players) > MAX_CANDIDATES else ""
            lines.append(f"- {word}: {shown}{more}")
        lines.append(
            "Decide which of these the question means and filter on that exact name with '='. "
            "Never use ILIKE on a player name, since it can add up different players who share a surname."
        )
        return "\n".join(lines)
