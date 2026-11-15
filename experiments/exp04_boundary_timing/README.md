# exp04 — the pipeline entry point

`run.py` holds `labels_from_features`, which every later stage calls: features, dead ball,
touches, the possession state machine, minimum-possession merge, and the final H / A / D / X
labels. It accepts two hooks, `dead_hook` (exp08's classifier and whistle) and `touch_hook`
(exp09's learned touches), so the same code runs on the match and on external data.

`config.py` holds a priori values for the settings exp01 and exp02 left open; exp06's IDSSE tuning
replaces the possession ones at run time. `refine.py` can snap each boundary onto the nearest
touch; it is off, as there is no a priori value for its search radius.
