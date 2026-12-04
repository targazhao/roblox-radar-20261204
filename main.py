#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (games with 14 days of daily visits) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25,000),
likeliest breakout first.

Method: 17 robust features per eligible game feed three rankers --
a logistic model for P(breakout), a ridge model for log 30-day gain,
and a damped 30-day projection -- combined by average rank. The pick
count follows how many games are growing fast, and a dead-week gate
returns an empty list when the platform is flat and almost nothing
is growing. New launches (at most 4 days of history) are only ranked
when their early engagement is strong -- favorites share >= 0.04 and
session >= 16 minutes -- because weak new launches fade instead of
breaking out. Weights were fitted on the kit's 12 practice snapshots
(2,325 eligible games, 68 breakouts). Stdlib only, deterministic,
no network. On any error it writes {"ranked": []} and exits 0.
"""

import glob
import json
import math
import os
import sys

# Standardization (mean / sd) of the 17 features, from the practice fit.
MU = [0.010269, 0.173938, -3.072245, 4.655143, 0.052467, 13.898710,
      3.572775, 8.059432, 0.667311, 11.931613, 0.665594, 0.706038,
      0.006615, 1.700387, 0.236141, -3.341573, -2.469107]
SD = [0.079923, 0.403885, 1.161466, 1.486011, 0.029847, 7.748136,
      1.581743, 1.316321, 0.801776, 4.027760, 1.267420, 1.319365,
      0.020598, 5.228282, 0.212167, 1.632546, 1.213392]
# Logistic model for P(breakout): L2=2.0, 800 gradient steps, lr=0.5.
LOG_W = [0.494922, -0.213031, 0.592684, 0.454692, 0.436453, 0.179768,
         -0.083371, -0.603839, -0.219382, 0.527983, 0.160999, -0.242030,
         0.000347, 0.267669, 0.601369, 0.652675, 0.549505]
LOG_B = -5.262762
# Ridge model for log(30-day gain + 1): L2=2.0, closed form.
LIN_W = [0.056684, -0.125640, -0.403969, 1.071641, 0.059988, 0.043591,
         0.041404, -0.825921, -0.183052, 0.491045, 0.091872, -0.030777,
         0.064697, 0.115246, 0.131446, 0.579665, 0.963961]
LIN_B = 8.009470


def median(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2:
        return float(v[n // 2])
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return num / den


def features(game, drift):
    daily = [float(v) for v in game["daily_visits"]]
    visits = float(game["visits"])
    nz_days = [v for v in daily if v > 0]
    nz = len(nz_days)
    if nz:
        med_nz = median(nz_days)
        cap = 3.0 * med_nz
        capped = [min(v, cap) for v in daily]
    else:
        med_nz = 0.0
        capped = list(daily)
    # Growth slope: log-linear fit on nonzero days only (spike-capped),
    # with the single biggest day dropped first -- one-day spikes
    # otherwise dominate the fit.
    sl = list(capped)
    if sl and max(sl) > 0:
        sl[sl.index(max(sl))] = 0.0
    xs = [i for i, v in enumerate(sl) if v > 0]
    slope = ols_slope(xs, [math.log(sl[i]) for i in xs])
    # Last-7-days slope: every day enters, zeros floored at 1 (log 1 = 0).
    last7 = capped[-7:]
    slope7 = ols_slope(list(range(len(last7))),
                       [math.log(max(v, 1.0)) for v in last7])
    # Current level: median of the last 3 capped days (nonzero ones,
    # else the nonzero median), 0 when the game has no history yet.
    last3_nz = [v for v in capped[-3:] if v > 0]
    if last3_nz:
        level = median(last3_nz)
    elif nz:
        level = med_nz
    else:
        level = 0.0
    need = max(1.0, 100000.0 - visits)
    log_level_need = math.log((level + 20.0) / (need / 30.0 + 20.0))
    log_level = math.log(level + 1.0)
    fav = (game["favorites"] / visits) if visits > 0 else 0.0
    sess = float(game["avg_session_min"])
    log_age = math.log(max(1.0, float(game["days_since_release"])))
    log_visits = math.log(max(1.0, visits))
    spike = math.log((max(daily) + 1.0) / (med_nz + 1.0)) if nz else 0.0
    log_w2w1 = math.log((sum(capped[7:14]) + 50.0) /
                        (sum(capped[:7]) + 50.0))
    log_l3f3 = math.log((median(capped[-3:]) + 20.0) /
                        (median(capped[:3]) + 20.0))
    fav_x_new = fav if nz <= 4 else 0.0
    sess_x_new = sess if nz <= 4 else 0.0
    # Damped 30-day projection: growth decays by 0.85 each day.
    r = min(0.25, max(-0.05, slope))
    proj = 0.0
    cur = level
    for t in range(1, 31):
        cur = cur * (1.0 + r * (0.85 ** t))
        proj += cur
    proj_ratio = math.log((proj + 1.0) / need)
    proj_total = math.log((visits + proj + 1.0) / 100000.0)
    return [slope, slope7, log_level_need, log_level, fav, sess, log_age,
            log_visits, spike, float(nz), log_w2w1, log_l3f3, fav_x_new,
            sess_x_new, drift, proj_ratio, proj_total]


def rank(snapshot):
    games = snapshot["games"]
    # Platform drift: week-2 daily visits over week-1, all games.
    w1 = sum(sum(g["daily_visits"][:7]) for g in games)
    w2 = sum(sum(g["daily_visits"][7:14]) for g in games)
    drift = (w2 / w1 - 1.0) if w1 > 0 else 0.0
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats = {}
    for g in elig:
        feats[g["id"]] = features(g, drift)
    # Dead-week gate: flat platform and almost nothing growing.
    n_growing = sum(1 for g in elig if feats[g["id"]][0] > 0.05)
    if drift < 0.07 and n_growing / len(elig) < 0.18:
        return []
    # New-launch quality gate: a game with at most 4 days of history is
    # mostly noise -- only rank it when its early engagement is strong
    # (favorites share >= 0.04 and session >= 16 min, the best grid on
    # the practice snapshots). Weak new launches fade instead of
    # breaking out, and their high early level fools the projection.
    # Leave-one-week-out check: 11/12 practice weeks pass at 0.4 with
    # this gate, 8/12 without it, so it is kept.
    # Feature indices: 9 = nz, 4 = fav, 5 = sess.
    pool = [g["id"] for g in elig
            if feats[g["id"]][9] > 4
            or (feats[g["id"]][4] >= 0.04 and feats[g["id"]][5] >= 16)]
    if not pool:
        return []
    # Three rankers: logistic P, linear predicted log gain, proj_ratio.
    scores = {}
    for gid in pool:
        f = feats[gid]
        z = [ (f[j] - MU[j]) / SD[j] for j in range(17) ]
        logp = LOG_B + sum(w * x for w, x in zip(LOG_W, z))
        lin = LIN_B + sum(w * x for w, x in zip(LIN_W, z))
        scores[gid] = (logp, lin, f[15])
    avg_rank = {gid: 0.0 for gid in pool}
    for k in range(3):
        ordered = sorted(pool, key=lambda gid: (-scores[gid][k], gid))
        for pos, gid in enumerate(ordered):
            avg_rank[gid] += pos
    ordered = sorted(pool, key=lambda gid: (avg_rank[gid], gid))
    # Pick count follows the number of fast growers, 1 to 10.
    n_slope10 = sum(1 for g in elig if feats[g["id"]][0] >= 0.10)
    k = round(min(10, max(1, n_slope10 / 4.5)))
    return ordered[:k]


def read_input():
    """Return (snapshot, stem or None)."""
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            data = json.load(fh)
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        return data, stem
    ins = sorted(glob.glob("/input/*.in"))
    if ins:
        with open(ins[0], "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data, os.path.splitext(os.path.basename(ins[0]))[0]
    data = json.load(sys.stdin)
    return data, None


def write_output(ranked, stem):
    text = json.dumps({"ranked": ranked})
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        return
    if stem is not None:
        os.makedirs("/output", exist_ok=True)
        with open("/output/%s.out" % stem, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        return
    sys.stdout.write(text + "\n")


def main():
    try:
        snapshot, stem = read_input()
        ranked = rank(snapshot)
    except Exception:
        ranked = []
        stem = None
        try:
            stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        except Exception:
            pass
    try:
        write_output(ranked, stem)
    except Exception:
        try:
            sys.stdout.write(json.dumps({"ranked": []}) + "\n")
        except Exception:
            pass
    sys.exit(0)


if __name__ == "__main__":
    main()
