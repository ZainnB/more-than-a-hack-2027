"""Re-tune the possession layer for the organisers' convention, with the broadcast ball fill simulated.

    python experiments/exp10_convention/tune10.py            # first grid, ~3 min on 8 workers
    python experiments/exp10_convention/tune10.py --grid ext   # past the first grid's edges
    python experiments/exp10_convention/tune10.py --report   # re-read results/grid_base.csv

Targets (both are "controlled possession": a team keeps the ball through passes and loose balls,
and loses it only when the other team plays it):
  sc     SkillCorner open data, 20 A-League matches, the provider's team possessions. Broadcast
         tracking, so closest to ours. Stoppages are given as an oracle (see skillcorner.py), so
         this target judges the possession layer alone.
  mid    IDSSE, 7 matches, BallPossession relabelled: a possession counts only if its team plays
         the ball in it (pass, cross, shot, ball claim, other ball action), else it goes to the team
         that had the ball before (relabel.py). Stoppages come from exp08's classifier, held out
         per match, exactly as in the shipped pipeline.
  orig   IDSSE's flags as delivered, for reference only (the convention exp06/exp08 were tuned on).

Why mid and not strict (pass/shot/claim only): SkillCorner's possessions, defined by the
provider, run at 5.4 per live minute in scorer terms, median 6.9 s, 17% of 2 s or less. IDSSE-mid
gives 5.4, 7.0 s, 12%; IDSSE-strict 3.9, 10.6 s, 3%. The choice is made on the external
provider's convention, not on a score.

Simulation: exp06's ATD-like degradation at exp08's 1.5% team-flip rate. For the possession
layer only, the broadcast fill is then simulated by revealing hidden ball frames in short runs:
29% of the hidden in-play frames and 2.3% of the hidden dead ones, the rates broadcast.py measures
on the match (label-free: live and dead as exp08 calls them). Each revealed run is displaced by an
error drawn from the fills' measured edge errors (median 0.9 m), in a random direction: a first
version revealed the exact ball, and priced the fill at +0.020 where the match showed nothing. The dead-ball classifier keeps the
unfilled ball, as in run.py. SkillCorner already misses the ball on only 5% of possession frames,
so extra in-play gaps are added to reach the filled ATD's level (16% x 0.59 = 9.4%).

Adoption rule, written before the grid was run (PLAN.md protocol, extended to two targets):
  For each held-out match of either dataset, the configuration is chosen on all the other
  matches by the mean of (sc spellF1, mid spellF1). It is adopted over exp08's values only if the
  held-out gain is positive on BOTH targets and larger than twice its standard error on each.
  Otherwise exp08's possession values stay, and only the fill is evaluated.
"""

import argparse
import csv
import itertools
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
ROOT = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, HERE)
sys.path.insert(0, EXPERIMENTS)
sys.path.insert(0, os.path.join(EXPERIMENTS, "exp06_idsse"))
sys.path.insert(0, os.path.join(EXPERIMENTS, "exp08_deadball_clf"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
sys.path.insert(0, os.path.join(ROOT, "starter"))

import harness  # noqa: E402  (registers the IDSSE game, knob table)
import adapter  # noqa: E402
import idsse  # noqa: E402
import noise  # noqa: E402
import tune  # noqa: E402
import possession_metrics as pm  # noqa: E402
from exp04_boundary_timing import run as run04  # noqa: E402
import skillcorner  # noqa: E402
import relabel  # noqa: E402

# Params
FLIP_RATE = 0.015
FILL_LIVE = 0.29
FILL_DEAD = 0.023
FILL_RUN_FRAMES = 15                  # broadcast.py: median fill run
SC_EXTRA_LIVE_MISSING = 0.05          # SkillCorner 5% + this ~ 9.4% in play
IDSSE_SEEDS = (0, 1)
SC_SEEDS = (0,)
DEAD_RULES = {"slow_speed": 1.5, "slow_min_frames": 500, "max_dead": 250,
              "ball_lost_frames": 125}                    # unused once the dead hook replaces them
EXP08 = {"margin_m": 1.0, "k_fallback": 75, "use_touch": True, "min_possession_s": 0.3}
GRID = {"margin_m": [0.5, 0.75, 1.0, 1.5],
        "k_fallback": [25, 50, 75, 125, 250, 375],
        "use_touch": [True, False],
        "min_possession_s": [0.3, 1.0, 2.0, 3.0]}
# The first grid's optimum sat on three edges (margin 0.5, k 25, min possession 3.0), so a second
# grid extends past each of them, keeping exp08's values in it for the paired comparison.
GRIDS = {"base": GRID,
         "ext": {"margin_m": [0.25, 0.5, 0.75, 1.0],
                 "k_fallback": [5, 10, 15, 25, 35, 75],
                 "use_touch": [True, False],
                 "min_possession_s": [0.3, 2.0, 3.0, 4.0, 5.0, 6.0]}}
RESULTS = os.path.join(HERE, "results")
GRID_CSV = os.path.join(RESULTS, "grid_{}.csv")

_IN = {}
_EDGE_ERR = np.array([0.0])


def reveal(hidden, dead, rng):
    """Frames the broadcast fill would recover: short runs over hidden frames, by live/dead rate."""
    n = len(hidden)
    live_on = noise._two_state(n, FILL_LIVE, FILL_RUN_FRAMES, rng)
    dead_on = noise._two_state(n, FILL_DEAD, FILL_RUN_FRAMES, rng)
    return hidden & np.where(dead, dead_on, live_on)


def idsse_inputs(match, seed, dead_fn):
    s = tune.cached_scene(match)
    ball, players, team = noise.degrade(s, seed, noise.ATD_LIKE, flip_rate=FLIP_RATE)
    dead_mask = dead_fn(s, ball, players, team)               # the classifier sees no fill
    smooth = noise.smooth_ball(s["ball"])
    inside = (np.abs(smooth[:, 0]) <= noise.PITCH_HALF[0]) & (np.abs(smooth[:, 1]) <= noise.PITCH_HALF[1])
    hidden = np.isnan(ball[:, 0]) & (s["gt"] != pm.X) & inside
    rng = np.random.default_rng(1000 + seed)
    back = reveal(hidden, s["gt"] == pm.D, rng)
    filled = ball.copy()
    filled[back] = smooth[back]
    edges = np.diff(np.concatenate(([0], back.astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        r, angle = rng.choice(_EDGE_ERR), rng.uniform(0, 2 * np.pi)
        filled[a:b] += (r * np.cos(angle), r * np.sin(angle))
    gts = {"orig": s["gt"], "mid": relabel.controlled(match, s["gt"], relabel.MID)}
    return {"plain": adapter.to_features(ball, players, team),
            "fill": adapter.to_features(filled, players, team),
            "gts": gts, "blocks": s["blocks"], "n": s["n"], "dead": dead_mask}


def sc_inputs(match, seed):
    s = skillcorner.cached_scene(match)
    rng = np.random.default_rng(seed)
    ball = noise.smooth_ball(s["ball"])
    dead = skillcorner.oracle_dead(s)
    graded = np.zeros(s["n"], dtype=bool)
    for _h, a, b in s["blocks"]:
        graded[a:b + 1] = True
    extra = noise._two_state(s["n"], SC_EXTRA_LIVE_MISSING, noise.BALL_MEAN_GAP_LIVE_FRAMES, rng)
    ball[extra & graded & ~dead] = np.nan
    players = s["players"]
    n, persons = players.shape[:2]
    team = np.broadcast_to(s["team"], (n, persons)).copy()
    for p in range(persons):
        team[noise._two_state(n, FLIP_RATE, noise.TEAM_FLIP_MEAN_FRAMES, rng), p] ^= 1
    f = adapter.to_features(ball, players, team)
    return {"plain": f, "fill": f, "gts": {"sc": s["gt"]}, "blocks": s["blocks"], "n": s["n"],
            "dead": dead}


def prepare():
    import retune
    import broadcast
    global _EDGE_ERR
    _EDGE_ERR = broadcast.load()["edge_err"]     # label-free statistic of the provided input
    dead_fn = retune.classifier_dead_fn()
    for m in idsse.matches():
        for seed in IDSSE_SEEDS:
            _IN[("idsse", m, seed)] = idsse_inputs(m, seed, dead_fn)
    for m in skillcorner.matches():
        for seed in SC_SEEDS:
            _IN[("sc", m, seed)] = sc_inputs(m, seed)


def run_one(job):
    key, params, which = job
    x = _IN[key]
    with harness.with_params(**dict(DEAD_RULES, **params)):
        labels, _ = run04.labels_from_features(
            x[which], x["blocks"], harness.GAME, x["n"], votes=None, mode="none",
            dead_hook=tune.replace_dead(x["dead"], x["blocks"]))
    pred = pm.label_codes(labels)
    out = []
    for target, gt in x["gts"].items():
        r = harness.score(gt, pred)
        out.append(dict(dataset=key[0], match=key[1], seed=key[2], input=which, target=target,
                        spellF1=r["spellF1"], macroF1=r["macroF1"], team_acc=r["team_acc"],
                        poss=r["poss"], poss_gt=r["poss_gt"], **params))
    return out


def grid_jobs(grid):
    configs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    jobs = [(k, c, "fill") for c in configs for k in _IN]
    jobs += [(k, EXP08, "plain") for k in _IN if k[0] == "idsse"]   # prices the fill alone
    return jobs


def analyse(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    knobs = list(GRID)
    d["cfg"] = d[knobs].astype(str).agg("|".join, axis=1)
    exp08 = "|".join(str(EXP08[k]) for k in knobs)
    fill = d[d.input == "fill"]

    # what the fill is worth at exp08's values (IDSSE, both conventions)
    for target in ("mid", "orig"):
        a = d[(d.input == "plain") & (d.target == target)].set_index(["match", "seed"]).spellF1
        b = fill[(fill.cfg == exp08) & (fill.target == target)].set_index(["match", "seed"]).spellF1
        diff = (b - a).dropna()
        print("broadcast fill at exp08 values, IDSSE {}: {:+.4f} (se {:.4f}), {}/{} runs up".format(
            target, diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), int((diff > 0).sum()), len(diff)))

    per = fill[fill.target.isin(["sc", "mid"])].groupby(["target", "cfg", "match"]).spellF1.mean()
    targets = {"sc": sorted(per.loc["sc"].index.get_level_values("match").unique()),
               "mid": sorted(per.loc["mid"].index.get_level_values("match").unique())}
    cfgs = sorted(fill.cfg.unique())

    def objective(cfg, held=None):
        return np.mean([np.mean([per.loc[(t, cfg, m)] for m in ms if m != held]) for t, ms in targets.items()])

    full = sorted(cfgs, key=lambda c: -objective(c))
    print("\nexp08 values: sc {:.3f}  mid {:.3f}".format(
        np.mean([per.loc[("sc", exp08, m)] for m in targets["sc"]]),
        np.mean([per.loc[("mid", exp08, m)] for m in targets["mid"]])))
    print("top configurations (margin|k|touch|min_poss), all matches:")
    for c in full[:8]:
        print("  {:<24} sc {:.3f}  mid {:.3f}  orig {:.3f}".format(
            c, np.mean([per.loc[("sc", c, m)] for m in targets["sc"]]),
            np.mean([per.loc[("mid", c, m)] for m in targets["mid"]]),
            fill[(fill.cfg == c) & (fill.target == "orig")].spellF1.mean()))

    verdict = {}
    for t, ms in targets.items():
        gains, picks = [], []
        for held in ms:
            best = max(cfgs, key=lambda c: objective(c, held))
            picks.append(best)
            gains.append(per.loc[(t, best, held)] - per.loc[(t, exp08, held)])
        g = np.array(gains)
        se = g.std(ddof=1) / np.sqrt(len(g))
        verdict[t] = g.mean() > 0 and g.mean() > 2 * se
        from collections import Counter
        print("\nheld-out on {}: gain {:+.4f} (se {:.4f}), {}/{} matches up; picks {}".format(
            t, g.mean(), se, int((g > 0).sum()), len(g), Counter(picks).most_common(3)))
    print("\nADOPT re-tuned values: {}  (rule: positive and > 2 se on both)".format(all(verdict.values())))
    print("chosen on all matches: {}".format(full[0]))
    return full[0], all(verdict.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grid", choices=list(GRIDS), default="base")
    args = parser.parse_args()
    path = GRID_CSV.format(args.grid)
    if not args.report:
        t0 = time.time()
        prepare()
        print("prepared {} runs ({:.0f}s)".format(len(_IN), time.time() - t0), flush=True)
        jobs = grid_jobs(GRIDS[args.grid])
        rows = []
        with get_context("fork").Pool(args.workers) as pool:
            for i, out in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
                rows += out
                if i % 500 == 0:
                    print("  {}/{} ({:.0f}s)".format(i, len(jobs), time.time() - t0), flush=True)
        os.makedirs(RESULTS, exist_ok=True)
        with open(path, "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote {} ({:.0f}s)".format(path, time.time() - t0))
    import pandas as pd
    analyse(pd.read_csv(path).to_dict("records"))
