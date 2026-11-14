"""IDSSE's possession flags relabelled to "controlled" possessions.

CHALLENGE.md: a change of possession needs controlled possession; a simple touch, a deflection,
or an aerial duel won without subsequent control does not count. IDSSE's flags change hands on
any touch, about twice as often as the organisers' labels (LEARNINGS 0e).

A flag possession survives here only if its team has a ball action in the DFL event log inside it
(+-PAD frames, the log is hand-timed). A possession that fails is given to the team that had the
ball before it -- possession stays with the last team (CHALLENGE.md) -- or, at the start of a
half or after a stoppage, to the next team that keeps one.

  MID     pass, cross, shot, ball claim, other ball action (clearances, dribbles, ...)
  STRICT  pass, cross, shot, ball claim

TacklingGame is in neither: winning a duel is not control. MID is the one used: its rhythm
matches SkillCorner's provider-defined possessions (tune10.py docstring).
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
ROOT = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, os.path.join(EXPERIMENTS, "exp09_touch_model"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import events  # noqa: E402  (exp09: DFL events aligned to scene frames)
import possession_metrics as pm  # noqa: E402

# Params
PAD = 12
MID = frozenset({"Play", "ShotAtGoal", "BallClaiming", "OtherBallAction"})
STRICT = frozenset({"Play", "ShotAtGoal", "BallClaiming"})

_EVENTS = {}


def _events(match):
    if match not in _EVENTS:
        ev = events.load(match)
        _EVENTS[match] = (np.array([e["frame"] for e in ev]), np.array([e["team"] for e in ev]),
                          np.array([e["type"] for e in ev]))
    return _EVENTS[match]


def controlled(match, gt, kinds=MID):
    ef, et, ety = _events(match)
    ok = np.isin(ety, list(kinds))
    out = gt.copy()
    for a, b in pm.valid_runs(gt):
        segs = pm.segments(gt, [(a, b)])
        keep = []
        for s, e, k in segs:
            if k not in (pm.H, pm.A):
                keep.append(True)
                continue
            tm = 0 if k == pm.H else 1
            keep.append(bool(np.any(ok & (et == tm) & (ef >= s - PAD) & (ef < e + PAD))))
        for i, (s, e, k) in enumerate(segs):
            if keep[i]:
                continue
            if i > 0 and segs[i - 1][2] in (pm.H, pm.A):
                out[s:e] = out[s - 1]
            else:
                nxt = next((segs[j][2] for j in range(i + 1, len(segs))
                            if segs[j][2] in (pm.H, pm.A) and keep[j]), k)
                out[s:e] = nxt
    return out
