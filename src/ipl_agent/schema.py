"""The schema the agent is allowed to see: the four MARTS tables."""
from __future__ import annotations

SCHEMA = """\
MARTS.BATTER_PHASE_STATS  -- one row per (SEASON, BATTER, PHASE)
  SEASON       INT      IPL season year, 2008-2026
  BATTER       VARCHAR  player name in Cricsheet format, e.g. 'V Kohli', 'AB de Villiers'
  PHASE        VARCHAR  'Powerplay' (overs 1-6), 'Middle' (7-15) or 'Death' (16-20)
  BALLS_FACED  INT      balls faced, excluding wides
  RUNS         INT      runs scored off the bat
  DOT_BALLS    INT      balls faced with no runs off the bat
  BOUNDARIES   INT      fours plus sixes
  DISMISSALS   INT      times dismissed

MARTS.BOWLER_PHASE_STATS  -- one row per (SEASON, BOWLER, PHASE)
  SEASON         INT
  BOWLER         VARCHAR  same name format as BATTER
  PHASE          VARCHAR  'Powerplay', 'Middle' or 'Death'
  LEGAL_BALLS    INT      balls bowled, excluding wides and no-balls
  RUNS_CONCEDED  INT      runs charged to the bowler (bat + wides + no-balls; not byes or leg byes)
  DOT_BALLS      INT      deliveries with no runs at all
  WICKETS        INT      wickets credited to the bowler (run outs and retirements excluded)

MARTS.BATTER_FORM  -- one row per batter per innings they faced at least one ball
  MATCH_ID      VARCHAR/INT  Cricsheet match id
  MATCH_DATE    DATE
  BATTER        VARCHAR
  RUNS          INT      runs in that innings
  BALLS         INT      balls faced in that innings
  ROLLING_SR_5  FLOAT    strike rate over this innings and the previous four (sum of runs / sum of balls * 100)

MARTS.PLAYER_SEASONS  -- one row per (SEASON, TEAM, PLAYER): who played for whom
  SEASON   INT
  TEAM     VARCHAR  franchise name as recorded that season, e.g. 'Chennai Super Kings'
  PLAYER   VARCHAR  same name format as BATTER / BOWLER
  MATCHES  INT      matches the player was in that team's XI
"""

TABLES = ["BATTER_PHASE_STATS", "BOWLER_PHASE_STATS", "BATTER_FORM", "PLAYER_SEASONS"]
