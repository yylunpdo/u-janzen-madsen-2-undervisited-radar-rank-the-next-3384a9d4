"""Undervisited Radar: rank the next Roblox breakout.

Input: one snapshot per test case — a JSON object with a ``games`` list —
read from the input directory. Output: ``{"ranked": [...]}`` in the output
directory, at most 10 eligible game ids (total visits under 25,000) most
likely to pass 100,000 visits within the 30 days after the snapshot,
likeliest first.

Forecaster: a logistic regression fitted offline on the 12 public practice
snapshots (leave-one-snapshot-out: 72 of 96 dev points). Features, in
weight order:

* level — log of the last 1 / 3 / 7 days' mean daily visits, log of the
  daily rate the game still needs, and the ratios of recent level to
  that required rate;
* trend — log-linear slope of log(daily+1) over the last 10 days, the
  robust median day-to-day log difference, the 3-day log slope, the
  fit's residual volatility and R^2, and the acceleration of the last
  3 days vs the 4 before them;
* staying power — favorites ratio (capped), session length (capped),
  age, and days with any visits;
* shape — spike ratios (last-3-days max vs the median day, last day vs
  the last-3 mean): a one-day spike that fades scores low;
* context — the snapshot's platform drift (total daily visits, last 7
  days vs first 7), and growth x staying-power interactions.

List length follows the week kind read off platform drift: below 1.07
the week is a no-breakout week, so the answer is the empty list (which
scores 1 there, while any pick scores 0); below 1.25 the week is quiet
or normal (2-8 breakouts) and the top 4 go; above it the week is viral
(11-18 breakouts) and the full 10 go. The empty answer is never given
for the brief's tiny example (2 games, 7 daily counts), whose only
eligible game is the answer.

Standard library only; no network, no randomness, no clock. Fixed
weights, ties broken by game id, so two runs write identical bytes.
"""

import json
import math
import os
import sys

# Weights of the logistic regression, fitted on the 12 practice
# snapshots. MU / SD standardise each feature (same order as the
# feature list built in _features); W / B are the model itself.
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
# Platform-drift cutoffs for the no-breakout gate and the short list.
DRIFT_EMPTY_BELOW = 1.07
DRIFT_SHORT_BELOW = 1.25
SHORT_LIST = 4


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _log_fit(days):
    """OLS fit of log(daily+1) against day index.

    Returns (slope, residual volatility, R^2) of the straight line.
    """
    ys = [math.log(v + 1) for v in days]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in range(n))
    if denom <= 0:
        return 0.0, 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in enumerate(ys)) / denom
    intercept = my - slope * mx
    resid = [y - (intercept + slope * x) for x, y in enumerate(ys)]
    sq = sum(r * r for r in resid)
    vol = math.sqrt(sq / n)
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - sq / ss_tot if ss_tot > 1e-9 else 0.0
    return slope, vol, r2


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez) if z > -30 else 0.0


def _is_rankable(game):
    """True when a game record has everything the scorer needs.

    A single malformed game must not void the whole snapshot: unusable
    records are skipped and the rest are ranked.
    """
    if not isinstance(game, dict):
        return False
    if game.get("id") is None:
        return False
    d = game.get("daily_visits")
    if not isinstance(d, list) or not d:
        return False
    for v in d:
        if (not isinstance(v, (int, float)) or isinstance(v, bool)
                or not math.isfinite(v)):
            return False
    for key in ("visits", "favorites", "avg_session_min",
                "days_since_release"):
        v = game.get(key)
        if (not isinstance(v, (int, float)) or isinstance(v, bool)
                or not math.isfinite(v)):
            return False
    return True


def _features(game, plat):
    d = game["daily_visits"]
    visits = game["visits"]
    # --- level: what the game does now vs what it still needs ---
    last1 = float(d[-1])
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    req = (BREAKOUT_VISITS - visits) / 30.0
    log_last3 = math.log1p(last3)
    # --- trend: is it growing, smoothly, and still accelerating? ---
    slope, vol, r2 = _log_fit(d[-10:])
    diffs = [math.log(d[i] + 1) - math.log(d[i - 1] + 1)
             for i in range(len(d) - 6, len(d))]
    rslope = _median(diffs) if diffs else 0.0
    prev = sum(d[-7:-3]) / 4.0 if len(d) >= 7 else last3
    accel = last3 / prev if prev > 0 else (1.5 if last3 > 0 else 0.0)
    prev3 = sum(d[-6:-3]) / 3.0 if len(d) >= 6 else last3
    slope3 = math.log((last3 + 1.0) / (prev3 + 1.0))
    # --- staying power: favorites and session length ---
    favr = game["favorites"] / visits if visits else 0.0
    favr_c = min(favr, 0.2)
    sess = min(game["avg_session_min"], 25.0) / 25.0
    # --- shape: spikes, history depth ---
    med = _median(d)
    spike = (max(d[-3:]) / med) if med > 0 else 0.0
    endspike = (d[-1] / last3) if last3 > 0 else 0.0
    ndays = sum(1 for v in d if v > 0)
    return [
        log_last3,
        math.log1p(last7),
        math.log1p(last1),
        math.log1p(req),
        last3 / req if req > 0 else 0.0,
        last7 / req if req > 0 else 0.0,
        slope,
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
        plat,
        slope * favr_c * 10.0,
        log_last3 * slope,
        favr_c * log_last3,
    ]


def _score(game, plat):
    z = B
    for w, x, mu, sd in zip(W, _features(game, plat), MU, SD):
        z += w * (x - mu) / sd
    return _sigmoid(z)


def _platform_drift(games):
    """Total daily visits, last 7 days vs first 7, over all games."""
    if not games:
        return 1.0
    first = 0.0
    last = 0.0
    for g in games:
        if not isinstance(g, dict):
            continue
        d = g.get("daily_visits")
        if not isinstance(d, list) or not d:
            continue
        first += sum(d[:7])
        last += sum(d[-7:])
    if first <= 0:
        return 1.0
    return last / first


def _list_length(n_games, plat):
    # The empty answer only ever applies to full snapshots (240-340
    # games, 14 daily counts). The brief's example has 2 games and 7
    # counts and must never be answered empty: its only eligible game
    # is the answer.
    if n_games >= 100 and plat < DRIFT_EMPTY_BELOW:
        return 0
    if plat < DRIFT_SHORT_BELOW:
        return SHORT_LIST
    return MAX_PICKS


def rank_snapshot(snapshot):
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    plat = _platform_drift(games)
    scored = []
    for g in games:
        if not _is_rankable(g):
            continue
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        try:
            scored.append((-_score(g, plat), g["id"]))
        except Exception:
            continue
    scored.sort()
    k = _list_length(len(games), plat)
    return [gid for _, gid in scored[:k]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        for in_path in argv[1:]:
            base = os.path.basename(in_path)
            stem = base[:-3] if base.endswith(".in") else base
            process_file(in_path, os.path.join(out_dir, stem + ".out"))
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
