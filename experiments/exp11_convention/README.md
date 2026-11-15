# exp11 — the organisers' convention on external data, and the broadcast ball (shipped)

**What ships:** exp08's pipeline, plus the broadcast recording's ball on frames where the tactical
ball is missing. `run.py --no-fill` gives exp08's output, byte for byte.

| file | role |
|---|---|
| `broadcast.py` | aligns the broadcast ATD to the tactical timeline and builds the ball fill |
| `run.py` | the submission pipeline (`reproduce.py` calls it) |
| `skillcorner.py` | SkillCorner open data as scenes the pipeline and scorer run on |
| `relabel.py` | IDSSE's possession flags relabelled to "controlled" possessions |
| `tune11.py` | re-tunes the possession layer on SkillCorner and relabelled IDSSE |
| `sc_check.py` | the same comparison on SkillCorner with the real dead-ball classifier |

## 1. The broadcast ball

The broadcast ATD is the same match on a second clock. Replays and close-ups replace the live
picture rather than delay it, so one offset per half aligns it: tactical = broadcast + 4014 frames
(first half), + 26920 (second half). The offsets are found from the data on every run, by matching
the two balls where both are seen; 30 of 31 chunks agree, at a median of 0.86 m.

A broadcast ball fills a tactical gap only where:
- the broadcast homography is valid on that frame (it is invalid on replays, close-ups, crowd shots);
- the two balls agree within 3 m over the surrounding 10 s;
- the filled stretch joins the tactical ball at its edges within 3 m. Without this test, 10% of
  filled stretches started 8 m or more off.

It fills 29% of the tactical ball's gaps in live play and 2.3% in stoppages; kept fills meet the
tactical ball at a median of 0.9 m. Simulated on IDSSE (`tune11.py`: the same share of hidden
frames revealed, each run displaced by an error drawn from the measured edge errors), it is worth
**+0.012 spellF1 against relabelled IDSSE (se 0.002, 13/14 runs) and +0.012 against IDSSE's own
flags (14/14)**. Adopted.

## 2. Tuning in the organisers' convention (not adopted)

IDSSE's flags change hands on any touch, 8.4 times per live minute, about twice the organisers'
rate. Between 75% and 90% of IDSSE's possessions of 2 s or less contain no pass, shot or claim by
that team: the "touch without control" the challenge excludes.

| target | possessions per live min | median | 2 s or less |
|---|---|---|---|
| IDSSE as delivered | 8.4 | 3.7 s | 30% |
| IDSSE, kept only if the team passes, shoots or claims (`relabel.STRICT`) | 3.9 | 10.6 s | 3% |
| **IDSSE, + other ball actions such as clearances (`relabel.MID`)** | 5.4 | 7.0 s | 12% |
| **SkillCorner, provider's team possessions** (20 matches) | 5.4 | 6.9 s | 17% |

SkillCorner's possessions are defined by the provider, which makes them an independent arbiter
between the IDSSE variants: MID. SkillCorner does not mark stoppages frame by frame, so its
stoppage gaps are unscored and given to the pipeline as an oracle. `sc_check.py` repeats the
comparison with exp08's real classifier.

Adoption rule, written before the grid ran: adopt only if the held-out gain is positive and above
two standard errors on both targets. The same setting won every fold, an interior optimum on a
plateau: margin 0.5 m, fallback 25 frames, touch path off, minimum possession 3 s.

| | SkillCorner, held out | IDSSE-MID, held out | adopted |
|---|---|---|---|
| first grid | +0.077 (se 0.007), 20/20 | +0.021 (se 0.009), 5/7 | — |
| grid extended past three edges | +0.075 (se 0.007), 20/20 | +0.017 (se 0.009), 5/7 | **no** |
| SkillCorner with the real dead-ball classifier | +0.080 (se 0.006), 20/20 | | |

It clears the bar on SkillCorner but not on IDSSE, so exp08's values stay. `run.py --values
retuned` builds it. It also merges more: 280 possessions over the match against 332.

## Reproduce

```bash
python experiments/exp11_convention/broadcast.py            # alignment and fill report
python experiments/exp11_convention/skillcorner.py          # build the SkillCorner scenes
python experiments/exp11_convention/tune11.py --grid base
python experiments/exp11_convention/tune11.py --grid ext
python experiments/exp11_convention/sc_check.py
python experiments/exp11_convention/run.py                  # -> evaluation/results/exp11.csv
```

Data: SkillCorner open data (github.com/SkillCorner/opendata, MIT) and IDSSE (CC BY 4.0); see
`data/README.md`.
