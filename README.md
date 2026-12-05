# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yylunpdo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yylunpdo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout"](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
from one snapshot of Roblox games, rank the at most 10 eligible games
(total visits under 25,000) most likely to pass 100,000 visits within the
next 30 days. Pure `main.py` (Python 3.13, standard library only — no
network, no randomness, deterministic).

## Method

A logistic-regression forecaster fitted offline on the 12 public practice
snapshots (leave-one-snapshot-out: 72/96 dev points). Per-game features:

- recent daily level (last 1 / 3 / 7 days) vs the daily rate the game still
  needs to reach 100,000 visits in 30 days;
- growth: log-linear slope over the last 10 days, robust median slope,
  3-day slope, fit volatility and R² — one-day spikes that fade score low;
- staying power: favorites ratio and session length, interacted with growth;
- age and days of history (new launches score on their few rising days).

List length adapts to the week kind, read off the platform's drift (total
daily visits, last 7 vs first 7 days): drift below 1.07 means a no-breakout
week, so the answer is the empty list (scores 1 there, any pick scores 0);
middling drift takes the top 4 (quiet / normal weeks, 2–8 breakouts);
strong drift takes the full 10 (viral weeks, 11–18 breakouts).

## Verification

- Local grade (grader-layout simulation, `cwd=/`, output to `/output`,
  run twice): byte-identical outputs on all 13 public examples, exit 0.
- Kit checker scores: **76/100 points** — ex1 1.0, p03–p05, p07–p09 pass
  (≥0.4), p10–p12 score 1.0 each (empty list on no-breakout weeks).
  p01 scores 0 (both breakouts are a fading launch and a flat grower the
  snapshot cannot show) and p02 0.39, p06 0.31 — just under the bar.
- Runtime: ~0.05 s per case locally, far inside the 2 s cap.
- Round 2 rebuild (5 Dec 2026): the first submission was rejected on
  `transcripts_witnessed` because the kit that sealed it (level 97)
  kept the builder session's unwitnessed start; the entry was rebuilt
  from scratch in a fresh recording under the current kit (level 127),
  same forecaster and same local grade.
- Round 3 rebuild (5 Dec 2026): round 2's seal was held because its
  builder session began before the recording, so its messages predated
  the recording by more than the 300 s lag the seal allows; the entry
  was rewritten fresh in a new session started after recording #3
  (kit level 127), same forecaster, same weights, same local grade,
  with a stricter malformed-game guard (non-numeric / non-finite
  fields are skipped instead of voiding the snapshot).
