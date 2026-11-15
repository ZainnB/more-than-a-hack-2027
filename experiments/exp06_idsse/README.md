# exp06 — tuning on IDSSE (Bundesliga, corrected tracking)

Every tuned value in the pipeline is chosen here, on external data, never on the provided match.

**Data.** IDSSE (Bassek et al. 2025, CC BY 4.0): 7 Bundesliga matches at 25 Hz with DFL's
per-frame `BallPossession` and `BallStatus`, the same kind of signal as the challenge's ground
truth (corrected tracking, labelled mechanically). On corrected tracking the gaining team's
nearest player is within 1.5 m on 96–99% of possession flips, and ball-out stoppages go dead
within about 0.15 s of the ball crossing the line. IDSSE's flags change hands about twice as often
per live minute as the organisers' convention, which exp11 addresses.

| file | role |
|---|---|
| `idsse.py` | parses the DFL XML (stdlib + numpy) |
| `scene.py` | one match as a scene laid out like the provided one: halves trimmed to live play, an X gap between them |
| `adapter.py` | scene -> the feature dict the pipeline consumes, key for key |
| `noise.py` | degrades a scene to look like the provided automatic tracking |
| `validity.py` | label-free comparison of the degraded scenes with the provided tracking |
| `harness.py` | scene -> degrade -> pipeline -> the organisers' scorer; `with_params(...)` sets values for one run |
| `tune.py`, `tuned.py` | staged grid search and its chosen values |
| `whatif.py`, `scenarios.py` | what better tracking would be worth |

## The simulator, checked against the provided tracking (no labels)

The ATD ball is a near-exact smooth curve, so the clean ball is smoothed with a 51-frame
Savitzky-Golay filter, chosen so the touch detector fires at the ATD's rate. Ball gaps are a
two-state chain keyed on live and dead play; each ball that leaves the pitch is hidden after a
lognormal keep time matched to the ATD; team labels flip on a fraction of player-frames in 4 s
segments; players drop out for 2 s stretches.

| input statistic | provided ATD | IDSSE degraded, 7 matches |
|---|---|---|
| ball missing | 40.7% | 40.5% (37.7–42.7) |
| ball outside the pitch, of seen | 4.2% | 3.0% (1.3–4.2) |
| nearest player, median | 1.91 m | 1.96 m |
| team margin p25 / p50 / p75 | 1.51 / 3.63 / 7.59 m | 1.52 / 3.70 / 7.81 m |
| touches per visible minute | 32.8 | 37.1 |
| restarts per minute | 0.52 | 0.52 |

## Tuning

7 matches x 2 noise seeds per configuration. The possession layer (margin, fallback length, touch
path), then the dead-ball rules, then the possession layer again. The top of each stage is a flat
plateau, so ties go to the plateau's centre (`tuned.py`).

| configuration | IDSSE spellF1 |
|---|---|
| a priori values (exp04) | 0.330 |
| tuned on IDSSE | **0.355**, held-out match 0.353 |

Chosen: touch path on, margin 1.0 m, fallback 75 frames (3 s), and the dead-ball rule values
later replaced by exp08's classifier.

## What would better tracking be worth? (`whatif.py`)

Same tuned pipeline, one kind of noise turned down at a time, paired against the baseline:

| what gets better | spellF1 | vs baseline |
|---|---|---|
| baseline (ATD-like) | 0.350 | — |
| ball missing 41% -> 32% | 0.363 | +0.013 |
| team labels exact within 1.5 m of the ball | 0.408 | +0.057 |
| ball not smoothed (sharp kicks) | 0.361 | +0.011 |
| perfect tracking | 0.450 | +0.099 |

At the later, lower team-flip rate (exp08), team identity is worth much less (+0.012), and the
ball and the kicks matter most.

```bash
python experiments/exp06_idsse/validity.py
python experiments/exp06_idsse/tune.py
python experiments/exp06_idsse/whatif.py
```
