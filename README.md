# IPL Cricket Analytics: AI SQL Agent on a Snowflake Warehouse

A website where you ask about any IPL match from 2008 to 2026 in plain English and get a one-line answer. Behind it is an AI agent that writes SQL against a Snowflake warehouse I modeled from 1,243 matches of ball-by-ball data, repairs its own failed queries, and says how it read a question when the wording allows more than one answer.

| | |
|---|---|
| **Accuracy** | 63/63 on two hand-checked test sets (40 core questions, 23 hard ones) |
| **Model choice** | Claude Sonnet, Claude Haiku and two OpenAI models benchmarked on the same questions; each step uses the cheapest model that held up |
| **Main finding** | Every miss on the hard set came from a question with two fair readings, not from bad SQL |
| **Data** | 1,243 matches → 295,557 ball-by-ball rows, checked against official records for 17 seasons |
| **Stack** | Python, LangGraph, Claude API, OpenAI API, RAG, Snowflake, SQL, DuckDB, FastAPI, Docker, AWS, Tableau |

```
Q: Who scored the most runs in 2023?
A: Shubman Gill scored the most runs in 2023, with 890.

Q: what about 2024?
A: V Kohli scored the most runs in the 2024 IPL season, with 741.

Q: his strike rate?
A: Virat Kohli's strike rate in the 2024 IPL season was 154.70.
```

## How the agent works

```
question ─▶ classify ─┬─ data ──────▶ find players ─▶ retrieve examples ─▶ write SQL ─▶ run SQL ──ok──▶ answer
  (Haiku)             │                               (OpenAI embeddings)   (Sonnet)     │   ▲          (Haiku)
                      │                                                                  └───┘
                      │                                                    errors go back to the model, up to 3 tries
                      ├─ definition ─▶ retrieve glossary passages ─▶ answer (Haiku)
                      └─ off-topic ──▶ refusal, no model call
```

The agent is a LangGraph state machine (`src/ipl_agent/graph.py`).

1. **Follow-ups** like "what about 2024?" are first rewritten into a standalone question from the conversation, so every later step sees a self-contained question.
2. **Classify.** Claude Haiku decides whether the question needs the database, asks what a term means, or is off-topic.
3. **Find players.** A plain lookup matches words in the question to real player names ("Kohli" → `V Kohli`, `T Kohli`), so the model filters on the exact player.
4. **Retrieve examples (RAG).** The question is embedded with OpenAI's `text-embedding-3-small`, and the three closest of 44 verified question-and-SQL pairs go into the prompt. A script confirms none of them overlaps a test question.
5. **Write SQL.** Claude Sonnet returns one query, plus a one-line statement of its reading when the question is ambiguous.
6. **Run SQL** under a read-only Snowflake role. Errors and empty results go back to the model to fix.
7. **Answer.** Haiku writes one or two sentences using only the numbers the query returned.

## How I evaluated it

I wrote every test question and its correct SQL, ran each one, and pinned several to official records, such as Kohli's 973 runs in 2016. The grader compares result sets, ignoring column names, extra columns, row order and rounding. Ambiguous questions list every fair reading, and any one counts. Each run records accuracy, retries, tokens, cost and latency.

**Core set, 40 questions** (Snowflake, one run each, cost to write and repair the SQL):

| Model | Prompt | Correct | Right first try | Cost per question |
|---|---|---|---|---|
| Claude Sonnet 5.6 | v4: rules and player lookup | 40/40 | 39/40 | $0.0027 |
| Claude Sonnet 5.6 | v5: plus RAG examples | 40/40 | 39/40 | $0.0036 |
| Claude Sonnet 5.6 | v7: plus stated readings | 40/40 | 39/40 | $0.0040 |
| Claude Haiku 5.5 | v5 | 40/40 | 39/40 | $0.0002 |
| Claude Haiku 5.5 | v6: plan before SQL (chain of thought) | 39/40 | 38/40 | $0.0003 |
| OpenAI gpt-6.2-sol | v5 | 39/40 | 38/40 | $0.0018 |
| OpenAI gpt-6-luna | v5 | 40/40 | 39/40 | $0.0001 |

**Hard set, 23 questions, 6 of them deliberately ambiguous:**

| Model | Prompt | Correct | Flags ambiguous questions | False alarms on clear ones | Cost per question |
|---|---|---|---|---|---|
| Claude Sonnet 5.6 | v5 | 23/23 | 0 of 6 | 0 of 17 | $0.0050 |
| Claude Sonnet 5.6 | **v7 (site)** | **23/23** | **5 of 6** | **1 of 17** | $0.0059 |
| Claude Haiku 5.5 | v7 | 23/23 | 5 of 6 | 12 of 17 | $0.0005 |
| OpenAI gpt-6-luna | v5 | 20/23 | 0 of 6 | 0 of 17 | $0.0002 |
| OpenAI gpt-6-luna | v7 | 22/23 | 5 of 6 | 3 of 17 | $0.0003 |

### What the evaluation found

- **The misses were ambiguous questions, not bad SQL.** On the first run of the hard set, every configuration scored 85 to 90%, and every miss came from the same three questions, each a defensible reading that differed from mine ("relative to" as a ratio rather than a difference; one figure per season rather than a combined one). I gave those questions their alternative readings, wrote three more ambiguous ones, and added prompt v7, which has the model state its reading only when a real choice exists.
- **That's where the models differ.** Sonnet flags ambiguous questions and stays quiet on clear ones; Haiku is just as accurate but flags 12 of 17 clear questions too. So Sonnet writes the SQL and Haiku handles routing and the answer text, at about a cent per question all in.
- **Stating its reading made the cheapest model more accurate:** gpt-6-luna went from 20 to 22 out of 23.
- **Chain of thought didn't help.** Asking Haiku to plan before writing SQL made replies longer and cost one question.
- **RAG didn't change accuracy here**, because the models were already at the ceiling, and it adds about a third to Sonnet's cost. I kept it because adding a verified example is the cheapest way to teach the agent a new pattern.
- **A prompt rule caused a silent wrong answer.** An early prompt matched names loosely (`ILIKE '%Kohli%'`), which also caught T Kohli, a different player, and mixed his 19 balls into Virat Kohli's numbers. No error was raised, so the retry loop couldn't catch it. The player lookup step replaced the rule.
- **More instructions made it worse at first.** Asking for supporting counts led the model to write `SUM(LEGAL_BALLS) AS LEGAL_BALLS`, which Snowflake reads in `HAVING` as the new column, breaking the query.
- **My grader was wrong once too.** Kohli has two innings of 113, so a correct query returning both was marked wrong. The grader now compares result sets, with a test for ties.

## The data pipeline

```
Cricsheet JSON (1,243 matches)
        ▼
Snowflake RAW.MATCHES          one JSON value per match
        │  LATERAL FLATTEN (innings → overs → deliveries)
        ▼
STAGING.DELIVERIES             one row per ball, 295,557 rows
        │  aggregation and window functions
        ▼
MARTS                          batting and bowling by phase, rolling form, team rosters
        ├──▶ Tableau dashboard
        └──▶ AI agent
```

- Raw data stays as JSON until staging, so the raw layer is an exact copy of the source.
- Super overs are excluded, because they are tiebreakers rather than normal play.
- Balls faced exclude wides but include no-balls; bowlers aren't charged for byes, leg byes or run outs, following standard scoring.
- Tables store raw counts rather than rates, so rates are always ratios of sums and a short innings never counts as much as a full season.
- Virat Kohli's season totals match the official records in all 17 seasons from 2008 to 2024.

The agent queries Snowflake under a read-only service role with key-pair login. I tested it by bypassing my own code: Snowflake itself refused `DELETE`, `CREATE TABLE` and reads of the raw data.

## Dashboard and findings

![Dashboard](images/dashboard.png)

The [Tableau dashboard](https://public.tableau.com/views/IplDeathOversDashboard/IPLDeathOversDashboard?:language=en-US&:sid=&:redirect=auth&publish=yes&showOnboarding=true&:display_count=n&:origin=viz_share_link) asks who wins the death overs (overs 16 to 20).
- AB de Villiers has the highest death-over strike rate among batters with 400+ balls (222.9) while playing only 21% dot balls. Andre Russell nearly matches him (195.9) despite 36% dot balls, because he hits so many boundaries.
- Sunil Narine has the lowest career death-over economy among bowlers with 600+ balls (7.25), ahead of Lasith Malinga and Jasprit Bumrah.
- Scoring rose sharply from 2023, when the Impact Player rule added an extra batter to every lineup.

## Limitations

- I wrote both test sets myself and each configuration ran once, so a one-question difference is within noise.
- The kinds of ambiguity named in prompt v7 came from studying the hard set's misses, so "5 of 6 flagged" is optimistic; the false-alarm rate on clear questions is the more trustworthy number.
- The agent sees season and innings totals, not single deliveries.

## Data and license

Ball-by-ball data from [Cricsheet](https://cricsheet.org), used under its attribution license.
