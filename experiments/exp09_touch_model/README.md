# exp09 — a learned touch model, trained on IDSSE (not shipped)

Replaces exp02's hand-set touch detector with a logistic regression that answers "did team T touch
the ball at this approach?". It is trained on degraded IDSSE, where the clean 3D tracking gives
the answer, and decides every possession switch through a `touch_hook` in exp04.

| file | role |
|---|---|
| `events.py` | aligns the IDSSE event log to scene frames and recovers the person behind each column |
| `labels.py` | true touches on the clean 3D ball: a velocity change free flight cannot make (gravity removed when airborne, so a bounce is not a touch but a header is), with a player within 1.5 m; every team in reach is credited, flagged `contested` when both are |
| `touchfeat.py` | candidates (each team's closest approaches within 4 m) and 40 features from ATD-like signals |
| `touchclf.py` | dataset, leave-one-match-out evaluation, training (exp08's Newton solver) |
| `hook.py` | scored candidates -> a touch_hook, with an optional second-touch check |
| `run.py` | the IDSSE grid and the match file |

## Measured on IDSSE

- **Labels.** 94–96% of possession flips have a touch by the new team within ±0.5 s; 90–94% of
  logged events have a touch by the same team within ±2 s (the event log is hand-timed).
- **Touch level, held out.** At the rule detector's precision (0.845) the model finds 0.72 of real
  team-change touches against the rule's 0.49. AUC 0.84 overall, 0.77 when both teams are within
  1.5 m of the ball.
- **Pipeline, every piece held out, 3 seeds.** spellF1 0.418 -> 0.487 (+0.068), 7 of 7 matches; a
  second-touch check (a change stands only if the other side does not touch next within 1 s) adds
  +0.011, 6 of 7.
- **Label-free check on the ATD.** 33 candidate claims per live minute against 37.5 on IDSSE, mean
  probability 0.71 against 0.73, no feature median shifted by more than 0.23 sd.

## Why it is not shipped

On the provided match it splits play into **430 possessions** (mean 8.5 s), well above the ~360
the organisers' convention implies (about 3.4 per live minute), through 1–3 s flip-and-backs in
contested play. IDSSE's own convention changes hands about twice as often as the organisers'
(exp06), so a model that is right about touches on IDSSE also imports IDSSE's rhythm. Its weakest
case on IDSSE, both teams within 1.5 m, is exactly where those extra switches happen. The
information that separates a touch from a near miss is not in a 2D ball smoothed over 2 s.

```bash
python experiments/exp09_touch_model/labels.py --report
python experiments/exp09_touch_model/touchclf.py --lomo
python experiments/exp09_touch_model/run.py --idsse
```
