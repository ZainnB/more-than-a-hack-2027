# exp03 — goalkeeper slot correction

The tracker re-uses track slots, and the away keeper's slot in particular is re-used for other
players on 10-13% of its sightings. Near the ball that puts a player in the wrong team, for
example when the ball is played back to the home keeper.

Slot identity is unreliable frame by frame but reliable in aggregate: a slot that spends most of
the match inside one penalty area is a keeper slot. `keeper.py` finds those slots automatically
from the tracking and, on any frame where a keeper slot is tracking somebody, assigns that
person the team defending the end they are standing at. `features.py` is exp01's feature pass
with the corrected teams; it affects 1,680 frames (1.06%) where a wrong-side keeper slot is within
5 m of the ball.

`features.extract(..., ball_fill=...)` also accepts a ball track for frames where the ATD has none
(exp11's broadcast fill); without it the output is unchanged.

```bash
python experiments/exp03_keeper_fix/keeper.py --report
```
