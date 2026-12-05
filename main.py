"""Undervisited Radar: Rank the Next Roblox Breakout.

Reads one snapshot (JSON) per case from the input directory and writes a
ranked list of at most 10 eligible game ids (visits < 25,000) expected to
pass 100,000 visits within the 30 days after the snapshot.

Method (fitted offline on the 12 public practice snapshots, logistic
regression, pure standard library):
  * per-game features: recent daily level (last 1/3/7 days), level vs the
    daily rate the game still needs, log-linear growth slope over the last
    10 days, robust median slope, 3-day slope, fit volatility and R^2,
    acceleration, favorites ratio, session length, age, days of history,
    spike ratios, and the snapshot's platform drift (last-7 vs first-7
    total daily visits across all games);
  * games whose daily series is one spike that fades score low (high
    volatility, high spike ratio), steady growers with staying power
    (favorites + session length) score high, new launches score on their
    few rising days;
  * list length adapts to the week kind read off platform drift: a flat /
    falling platform (drift < 1.07) means a no-breakout week, so the
    answer is the empty list (which scores 1 there and 0 otherwise);
    middling drift takes the top 4, strong drift (viral week) takes 10.

Deterministic: fixed weights, ties broken by game id, no randomness,
no network, no wall-clock use. Runs in well under a second per case.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 practice snapshots
# (features in the order built by build_features below).
MU = [4.712229, 4.624823, 4.727516, 8.046106, 0.099921, 0.085605, 0.147724,
      -0.015331, 0.601462, 0.500345, 0.396325, 1.631403, 0.052467, 0.536423,
      3.651685, 0.852258, 1.681613, 1.071303, 1.236141, 0.078951, 0.891365,
      0.248077]
SD = [1.546112, 1.50224, 1.571009, 0.071453, 0.167301, 0.127134, 0.283406,
      0.131089, 1.713925, 0.585394, 0.300923, 2.534658, 0.029847, 0.266068,
      1.480906, 0.287697, 2.173654, 0.423574, 0.212167, 0.177564, 1.775336,
      0.168566]
W = [0.581615, 0.440757, 0.608046, 0.136127, -0.073609, -0.08704, -0.01182,
     0.839122, 0.218143, -0.568681, 0.219999, -0.212082, -0.027849, 0.364989,
     -0.076948, -0.099976, -0.276195, 0.296721, 0.527337, 0.120406, 0.025894,
     0.369405]
B = -3.992146

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _log_slope(days):
    """OLS slope of log(daily+1) over the given daily counts."""
    ys = [math.log(v + 1) for v in days]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den <= 0:
        return 0.0, 0.0, 0.0
    ls = sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den
    inter = my - ls * mx
    resid = [y - (inter + ls * x) for x, y in enumerate(ys)]
    vol = math.sqrt(sum(r * r for r in resid) / n)
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - sum(r * r for r in resid) / ss_tot if ss_tot > 1e-9 else 0.0
    return ls, vol, r2


def build_features(game, plat_all):
    d = game["daily_visits"]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    last1 = float(d[-1])
    visits = game["visits"]
    req = (BREAKOUT_VISITS - visits) / 30.0
    tail = d[-10:]
    ls, vol, r2 = _log_slope(tail)
    diffs = [math.log(d[i] + 1) - math.log(d[i - 1] + 1)
             for i in range(len(d) - 6, len(d))]
    rslope = _median(diffs) if diffs else 0.0
    prev = sum(d[-7:-3]) / 4.0 if len(d) >= 7 else last3
    accel = last3 / prev if prev > 0 else (1.5 if last3 > 0 else 0.0)
    prev3 = sum(d[-6:-3]) / 3.0 if len(d) >= 6 else last3
    slope3 = math.log((last3 + 1.0) / (prev3 + 1.0))
    favr = game["favorites"] / visits if visits else 0.0
    favr_c = min(favr, 0.2)
    med = _median(d)
    spike = (max(d[-3:]) / med) if med > 0 else 0.0
    endspike = (d[-1] / last3) if last3 > 0 else 0.0
    ndays = sum(1 for v in d if v > 0)
    sess = min(game["avg_session_min"], 25.0) / 25.0
    log_last3 = math.log1p(last3)
    return [
        log_last3,
        math.log1p(last7),
        math.log1p(last1),
        math.log1p(req),
        last3 / req if req > 0 else 0.0,
        last7 / req if req > 0 else 0.0,
        ls,
        rslope,
        slope3,
        vol,
        r2,
        accel,
        favr_c,
        sess,
        math.log1p(game["days_since_release"]),
        ndays / 14.0,
        min(spike, 10.0),
        min(endspike, 3.0),
        plat_all,
        ls * favr_c * 10.0,
        log_last3 * ls,
        favr_c * log_last3,
    ]


def breakout_probability(game, plat_all):
    feats = build_features(game, plat_all)
    z = B
    for w, x, mu, sd in zip(W, feats, MU, SD):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez) if z > -30 else 0.0

def platform_drift(games):
    """Total daily visits, last 7 days vs first 7 days, over all games."""
    if not games:
        return 1.0
    first = 0.0
    last = 0.0
    for g in games:
        d = g["daily_visits"]
        first += sum(d[:7])
        last += sum(d[-7:])
    if first <= 0:
        return 1.0
    return last / first


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    plat = platform_drift(games)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        p = breakout_probability(g, plat)
        scored.append((-p, g["id"]))
    scored.sort()
    # The no-breakout gate only applies to full snapshots (240-340 games,
    # 14 daily counts). The brief's example has 2 games and 7 counts and
    # must never be answered empty: its only eligible game is the answer.
    if len(games) >= 100 and plat < 1.07:
        k = 0  # no-breakout week: empty list scores 1, any pick scores 0
    elif plat < 1.25:
        k = 4  # quiet / normal week: 2-8 breakouts, short list wins
    else:
        k = MAX_PICKS  # viral week: 11-18 breakouts, take the full 10
    return [gid for _, gid in scored[:k]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) > 1:
        in_files = argv[1:]
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        for in_path in in_files:
            base = os.path.basename(in_path)
            stem = base[:-3] if base.endswith(".in") else base
            process_file(in_path, os.path.join(out_dir, stem + ".out"))
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
