-- 05_agent_setup.sql
-- Adds the team mart the agent needs, then a read-only role and a key-pair
-- service user for the agent. Run as ACCOUNTADMIN after 01-04.

USE ROLE ACCOUNTADMIN;
USE WAREHOUSE ipl_wh;
USE DATABASE ipl;

-- Who played for which team each season, from each match's named XIs.
CREATE OR REPLACE TABLE marts.player_seasons AS
SELECT
  YEAR(m.data:info:dates[0]::DATE)          AS season,
  t.key::STRING                             AS team,
  p.value::STRING                           AS player,
  COUNT(DISTINCT m.data:match_id::STRING)   AS matches
FROM raw.matches m,
  LATERAL FLATTEN(input => m.data:info:players) t,   -- object: team name -> list of players
  LATERAL FLATTEN(input => t.value) p
GROUP BY 1, 2, 3;

-- Read-only role: can query the marts and nothing else.
CREATE ROLE IF NOT EXISTS ipl_reader;
GRANT USAGE ON WAREHOUSE ipl_wh TO ROLE ipl_reader;
GRANT USAGE ON DATABASE ipl TO ROLE ipl_reader;
GRANT USAGE ON SCHEMA ipl.marts TO ROLE ipl_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA ipl.marts TO ROLE ipl_reader;
GRANT SELECT ON FUTURE TABLES IN SCHEMA ipl.marts TO ROLE ipl_reader;

-- Service user for the agent. TYPE = SERVICE means no password login at all,
-- only the key pair. Paste the public key printed by scripts/generate_keypair.py
-- (the base64 body only, without the BEGIN/END lines).
CREATE USER IF NOT EXISTS ipl_agent
  TYPE = SERVICE
  DEFAULT_ROLE = ipl_reader
  DEFAULT_WAREHOUSE = ipl_wh
  DEFAULT_NAMESPACE = ipl.marts
  RSA_PUBLIC_KEY = 'PASTE_PUBLIC_KEY_HERE';
GRANT ROLE ipl_reader TO USER ipl_agent;

-- Guardrails: a runaway query stops after 30 seconds.
ALTER USER ipl_agent SET STATEMENT_TIMEOUT_IN_SECONDS = 30;

-- Check: should list SELECT privileges only.
SHOW GRANTS TO ROLE ipl_reader;
