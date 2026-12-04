# Undervisited Radar — Rank the Next Roblox Breakout

Reads one snapshot of Roblox game records and ranks the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within 30 days.

## Method

17 robust features per game (growth slopes, level vs. distance to 100k,
favorites share, session length, age, spike shape, week-over-week change,
new-launch interactions, platform drift, damped 30-day projection) feed
three rankers — a logistic model for P(breakout), a ridge model for log
30-day gain, and the damped projection — combined by average rank. The
pick count (1–10) follows how many games are growing fast, and a
dead-week gate returns an empty list when the platform is flat and
almost nothing is growing. New launches (at most 4 days of history)
are only ranked when their early engagement is strong (favorites
share >= 0.04 and session >= 16 minutes), because weak new launches
fade instead of breaking out. Weights were fitted on the kit's 12 practice
snapshots. Python 3.13 stdlib only, deterministic, no network.

## Run

    python3 main.py <snapshot.in> <answer.out>

With no arguments it reads the single `*.in` file in `/input` and writes
`/output/<id>.out`; with no file input it reads stdin and writes stdout.
On any error it writes `{"ranked": []}` and exits 0.
