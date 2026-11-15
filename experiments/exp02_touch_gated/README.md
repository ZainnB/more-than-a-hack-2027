# exp02 — the touch-gated possession state machine

The possession layer, after Link & Hoernig (PLOS ONE 2017) and Vidal-Codina et al. (Sports
Engineering 2022).

| file | role |
|---|---|
| `features.py` | Savitzky-Golay ball kinematics (speed, acceleration, heading change) and the per-team distance margin |
| `touch.py` | touches: a bend in the smoothed ball track (acceleration >= 4 m/s^2 or heading change >= 10 deg with >= 10 cm displacement) within 2 m of a player; contested when both teams are inside the duel zone |
| `team.py` | the state machine, per half |
| `config.py` | every threshold with its source |

The rules:
- Possession changes at a **touch** by the other team, confirmed when that team is nearest on at
  least 60% of the next second's judgeable frames, and **dated to the touch**.
- A touch inside a **duel** never transfers possession (duel prevails).
- With no detected touch, the **fallback** changes possession after the other team has been nearer
  by the margin for K frames of visible ball, **backdated** to where that evidence began.
- A ball above 8 m/s with no touch is **in flight** and is evidence for nobody.
- Loose and contested balls stay with the last team; the state resets at every stoppage and is
  re-acquired from the first clear nearest team after the restart.

The margin, K and the touch switch are set at run time from exp06's IDSSE tuning.
