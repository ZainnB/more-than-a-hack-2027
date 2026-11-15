# exp01 — geometry features and the dead-ball rules

The first layer of the pipeline. It reads the tactical ATD once into per-frame arrays and supplies
the rule-based dead-ball detector and the basic team-call logic that later layers build on.

| file | role |
|---|---|
| `features.py` | one pass over the raw ATD: ball position, distance from the ball to each team's nearest player, players of each team within 3 m and 5 m, players tracked, mean player speed |
| `deadball.py` | dead ball from geometry: ball outside the pitch, then the restart (a settled ball struck above 6 m/s); a slowing pitch (fouls); a lost ball together with a slow pitch |
| `team.py` | hysteresis team call and the Smart Tagging team vote used where the ball is untracked |
| `config.py` | every threshold, each with its physical or rule-based reason |

In the shipped pipeline the dead-ball rules are replaced by exp08's classifier; the features, the
restart logic and the tagging vote are used as they are.
