# Experiment 10 — a Viterbi decoder over H / A / D (not adopted)

Builds on exp08 (dead-ball classifier) and exp09 (touch model); tuned with the IDSSE harness from
exp06.

```bash
python experiments/exp10_viterbi/decode.py          # unit test of the decoder
python experiments/exp10_viterbi/idsse_eval.py      # choose values on IDSSE (~10 min first run)
python experiments/exp10_viterbi/run.py             # -> evaluation/results/exp10_viterbi.csv
python experiments/exp10_viterbi/run.py --no-touch  # ablations: --no-touch, --no-tagging, --a-priori
```

## Why

Every other stage switches teams locally: the challenger has to lead by a margin for k frames. A
strict setting merges real interceptions, and a loose one makes flicker. A global decoder can in
principle keep a short possession when its evidence is strong and drop it when it is weak. A
switch pays off when the evidence over its frames exceeds two switch costs (`config.py`
explains this).

## What it is

| file | role |
|---|---|
| `emissions.py` | Per-frame log-scores for H, A and D, built only from existing evidence:<br>• exp08 classifier log-odds (smoothed ±12 frames, as exp08 does)<br>• the signed nearest-player margin through a logistic, clipped at 2 m<br>• neutral (0) when the ball is unseen, in flight, or more than 5 m from every player<br>• exp09 touch candidates as a bonus for the touching team<br>• Smart Tagging transitions, which lower the switch cost into the team gaining the ball |
| `decode.py` | Log-space Viterbi with back-pointers, O(n×9), run on each half separately. Includes a unit test |
| `config.py` | Every parameter with its reason, the a priori fallback, and the IDSSE choice |
| `idsse_eval.py` | Grid with leave-one-match-out on 7 degraded IDSSE matches × 3 seeds, paired against exp08 on identical inputs. Dead-ball and touch models are held out too |
| `run.py` | Builds the submission. It is deterministic: rerunning gives a byte-identical CSV |

## Values and how they were chosen (IDSSE only)

The first grid's best cell sat on three edges, so the grid was extended, as in exp06 and exp09.
The extended surface is a flat ridge: the top 8 cells score 0.423–0.426.

Chosen: **c_switch 8, ha_scale 0.05, c_dead 60, touch_gain 8**. Smart Tagging relief (3 s window,
half the switch cost) is set a priori, because IDSSE has no tagging.

| IDSSE, 7 matches × 3 seeds | spellF1 | macroF1 | possessions (true 437) |
|---|---|---|---|
| exp08 | 0.418 | 0.841 | 277 |
| **exp10 (chosen)** | 0.426 | 0.840 | 288 |
| exp10, best without touch | 0.387 | 0.826 | 321 |
| exp10 a priori | 0.411 | 0.837 | 298 |

Held out (choose on 6, score the 7th), the gain over exp08 is **+0.004 spellF1, 4/7 matches**,
with a seed sd of about 0.01. That is inside seed noise, so under the adoption rule (a held-out gain
beyond seed noise) **exp08 stays the incumbent**.

## Limitations and what this suggests

- **The emissions, not the decoder, are the bottleneck.** Without touches, proximity alone needs
  so much evidence per switch that the chosen costs merge play into 151 possessions. With
  touches, the touch bonus drives most switches. Its ±0.5 s spread and the logistic margin both
  move evidence earlier than the true contact. A global
  decoder only helps if the evidence for a 1 s interception is stronger than that of a 1 s press,
  and these features do not separate the two.
- **The `--no-touch` ablation keeps the touch-on costs.** IDSSE's own best no-touch configuration
  is different (c_switch 2, ha_scale 0.1). It isolates removing the evidence, not a retuned
  no-touch decoder.
- **First-order HMMs have geometric durations.** A semi-Markov decoder with an explicit
  possession-length prior, built from the official convention's lengths, is the obvious next
  step. So is placing touch evidence at its candidate frame instead of spreading it.
