# exp10 — the organisers' convention on external data, and the broadcast ball

Written for: the team. Builds on exp08 (current best) and the IDSSE harness in exp06.

```bash
python experiments/exp10_convention/skillcorner.py     # build the 20 SkillCorner scenes, rhythm stats
python experiments/exp10_convention/broadcast.py       # align the broadcast ball, fill report
python experiments/exp10_convention/tune10.py --grid base && python experiments/exp10_convention/tune10.py --grid ext
python experiments/exp10_convention/sc_check.py        # SkillCorner with the real dead-ball classifier
python experiments/exp10_convention/run.py             # -> evaluation/results/exp10.csv
```

**What ships:** exp08 plus the broadcast recording's ball on frames where the tactical ball is
missing. With the fill switched off (`--no-fill`) the output is exp08's, byte for byte.

## 1. Tuning in the organisers' convention

IDSSE's flags change hands on any touch, 8.4 times per live minute; the organisers' labels imply
3.4 (LEARNINGS 0e). Between 75% and 90% of IDSSE's possessions of 2 s or less contain no pass, shot
or claim by that team: exactly the "touch without control" CHALLENGE.md excludes.

Two targets in that convention:

| target | what | possessions / live min | median | 2 s or less |
|---|---|---|---|---|
| IDSSE as delivered | DFL flags | 8.4 | 3.7 s | 30% |
| IDSSE strict (`relabel.STRICT`) | possession kept only if its team passes, shoots or claims | 3.9 | 10.6 s | 3% |
| **IDSSE mid** (`relabel.MID`) | + other ball actions (clearances, ...) | 5.4 | 7.0 s | 12% |
| **SkillCorner** (`skillcorner.py`) | provider's team possessions, 20 A-League matches, broadcast tracking | 5.4 | 6.9 s | 17% |
| public window (reference) | organisers | 4.2 | 7.6 s | 12% |

SkillCorner's convention is defined by the provider, not by us, so it chose between the IDSSE
variants: mid. SkillCorner's stoppages are not marked frame by frame, so its stoppage gaps are X
(unscored) and the pipeline gets them as an oracle; `sc_check.py` repeats it with exp08's real
dead-ball classifier.

**Result (`tune10.py`, rule written before the grid ran: adopt only if the held-out gain is
positive and above 2 standard errors on both targets).** The same setting (margin 0.5 m, fallback
25 frames, touch off, minimum possession 3 s) won every fold, an interior optimum on a plateau:

| | SkillCorner held out | IDSSE-mid held out | adopted |
|---|---|---|---|
| first grid | +0.077 (se 0.007), 20/20 | +0.021 (se 0.009), 5/7 | — |
| extended grid (past three edges) | +0.075 (se 0.007), 20/20 | **+0.017 (se 0.009)**, 5/7 | **no** |
| SkillCorner, real dead-ball classifier | +0.080 (se 0.006), 20/20 | | |

It misses the bar on IDSSE, so exp08's values stay. `--values retuned` reproduces it.

On the match (report only, nothing chosen on it) the re-tune splits the windows:

| | public (official) | win1 | win2 | win3 | pooled | macroF1 | possessions |
|---|---|---|---|---|---|---|---|
| exp08 / exp10 | 0.503 | 0.637 | 0.463 | 0.375 | 0.483 | 0.837 | 325 / 332 |
| re-tuned | 0.607 | 0.667 | 0.296 | 0.284 | 0.442 | 0.855 | 280 |

The 3 s minimum merges the match's short possessions away: matched at IoU 0.5, under 2 s 0/11
against 3/11, 2–5 s 1/14 against 4/14. On SkillCorner the same setting loses none (0–2 s 26%
against 25%). The external data and this match differ on short possessions, the same gap that
sank exp09.

## 2. The broadcast ball (`broadcast.py`)

The broadcast ATD is the same match on a second clock. Replays replace the live picture rather
than delay it, so one offset per half aligns it: tactical = broadcast + 4014 (first half), + 26920
(second half). It is found from the data on every run; 30 of 31 chunks agree within a median
0.86 m. A broadcast ball fills a tactical gap only where the broadcast homography is valid, the
two balls agree within 3 m over the surrounding 10 s, and the filled stretch joins the tactical
ball at its edges within 3 m.

- Coverage: 29% of the tactical ball's gaps in live play (as exp08 calls it), 2.3% in stoppages.
- Without the edge check, 41% of gaps were filled but 10% of stretches started 8 m or more off.
  The simulator had assumed exact fills and priced it at +0.020; the match showed nothing.
- With the edge check, and simulated fills displaced by the measured edge errors (median 0.9 m):
  **+0.012 spellF1 on IDSSE-mid (se 0.002), 13/14 runs; +0.012 on IDSSE as delivered, 14/14.
  Adopted.**
- On the match it changes 704 frames, none inside the four windows (the fills there never flip a
  decision), and adds 7 possessions.

## Data

SkillCorner open data (github.com/SkillCorner/opendata, MIT): 20 matches of A-League 2024/25
broadcast tracking at 10 fps, in `data/external/skillcorner/matches/` (git-ignored). Credit
SkillCorner in the technical document. IDSSE as in exp06.
