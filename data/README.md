# Data

Nothing in this folder is committed. The match assets are licensed for the competition only; the
external datasets are free but large.

## The match bundle (required)

Unpack the organisers' bundle here, keeping its names, or point `MTAH_DATA_DIR` at it.
`reproduce.py` reads:

```
data/tactical/BAR-ATH_tactical_atd.txt           tracking, players and ball
data/tactical/BAR-ATH_tactical_atd.xml           track slots -> teams
data/tactical/BAR-ATH_tactical_smart_tagging.xml tactical phases (team vote where the ball is untracked)
data/tactical/BAR-ATH_tactical*.mp4              audio only: the referee's whistle
data/broadcast/BAR-ATH_broadcast_atd.txt         second recording's tracking: fills tactical ball gaps
data/broadcast/BAR-ATH_broadcast_homography.csv  its validity column gates that fill
```

## External data (only to re-run the tuning)

Reproducing the submission needs none of this: the trained dead-ball model is committed
(`experiments/exp08_deadball_clf/model.json`).

| dataset | licence | where | used for |
|---|---|---|---|
| IDSSE (Bassek et al. 2025): 7 Bundesliga matches, 25 Hz tracking, possession and ball-status flags, events | CC BY 4.0 | [figshare 10.6084/m9.figshare.28196177](https://doi.org/10.6084/m9.figshare.28196177), all 21 files into `data/external/idsse/` | every tuned value; the dead-ball classifier |
| SkillCorner open data: 20 A-League 2024/25 matches, 10 fps broadcast tracking, provider possessions | MIT | `git clone https://github.com/SkillCorner/opendata` (needs git-lfs), copy `data/matches/` to `data/external/skillcorner/matches/` | second external target (exp11) |
