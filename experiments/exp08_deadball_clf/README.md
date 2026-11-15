# exp08 — dead-ball classifier and the referee's whistle

Stoppages come from a classifier trained on IDSSE instead of hand-written rules, and the referee's
whistle, found in the tactical recording's audio, sharpens where they start. The possession layer
is exp06's.

| file | role |
|---|---|
| `deadfeat.py` | 23 per-frame features, tracking only, identical on IDSSE and the ATD |
| `deadclf.py` | L2 logistic regression fitted by Newton's method in numpy; training, decoding, leave-one-match-out evaluation |
| `model.json` | the final model, trained on all 7 IDSSE matches (committed: reproduction needs no external data) |
| `whistle.py` | the whistle detector on the tactical audio (PyAV) |
| `retune.py` | re-tunes the possession layer around the classifier on IDSSE |
| `run.py` | the match pipeline with classifier and whistle; exp11 builds on it |

## The classifier

Features: player speed now and over the past and next 3 and 8 s, the collective slowdown, the share
of players walking or sprinting, team spread, how often the ball is seen, ball outside the pitch,
ball speed, distance to the nearest line, and the nearest player's distance. Labels are IDSSE
`BallStatus`, on tracking degraded by exp06's simulator at a 1.5% team-flip rate. After Lang et al.
(Scientific Reports 2022), who reach 0.92 frame accuracy for in-game status from player positions
alone.

| leave-one-match-out on IDSSE | dead F1 | precision | recall | spellF1 | macroF1 |
|---|---|---|---|---|---|
| tuned rules (exp06) | 0.896 | 0.92 | 0.87 | 0.405 | 0.812 |
| **classifier** | **0.953** | 0.95 | 0.95 | **0.422** | **0.845** |

It wins on all 7 held-out matches (worst 0.941 against 0.832). Decoding: probabilities smoothed
±12 frames, stoppages of at least 100 frames, live gaps of at least 25, all chosen on held-out
IDSSE probabilities.

## The whistle

A referee's pea whistle is a narrow tone at 2–4.5 kHz with warble sidebands, starting abruptly,
lasting half a second or more, louder than any other tonal sound in the stadium, and not inside a
chorus of crowd whistling. `whistle.py` tests each of these on the tactical audio (which is on the
submission's timeline: no alignment, no replays). The loudness cut sits at the knee of the
recording's own loudness distribution (35 dB), leaving 24 whistles.

In the decode the classifier's threshold is 0.6, dropping to 0.3 for the 10 s after a whistle. A
stoppage lasts while the probability stays above the threshold that started it, and one that
begins inside a whistle's window starts at the whistle. IDSSE has no audio, so the whistle cannot
be measured there; the 0.6 threshold alone costs 0.003 dead F1 on IDSSE.

## Reproduce

```bash
python experiments/exp08_deadball_clf/deadclf.py              # leave-one-out report, writes model.json
python experiments/exp08_deadball_clf/retune.py --classifier  # possession layer around it
python experiments/exp08_deadball_clf/whistle.py --rebuild    # decode the audio, list whistles
```

Do not import opencv in the same process as PyAV: they bundle different FFmpeg builds.
