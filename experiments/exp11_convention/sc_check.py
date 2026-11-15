"""SkillCorner with exp08's real dead-ball classifier instead of the oracle stoppages.

    python experiments/exp11_convention/sc_check.py

tune11.py gives the pipeline SkillCorner's stoppages as an oracle, which isolates the possession
layer but may flatter settings that merge. Here the stoppages come from deadclf's final model
(trained on all of IDSSE; SkillCorner is outside it). Ground-truth X frames stay unscored, so a
false stoppage costs only where it splits a possession, as it would on the match. Also reports
how each configuration matches true possessions by length.
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tune11  # noqa: E402  (paths, harness, pipeline)
from tune11 import harness, tune, pm, run04, adapter, noise, skillcorner  # noqa: E402
import deadclf  # noqa: E402
import deadfeat  # noqa: E402

CONFIGS = {"exp08": tune11.EXP08,
           "retuned": {"margin_m": 0.5, "k_fallback": 25, "use_touch": False, "min_possession_s": 3.0}}
BUCKETS = ((0, 2), (2, 5), (5, 10), (10, 1e9))
_M = {}


def by_length(gt, pred):
    runs = pm.valid_runs(gt)
    G = pm.possession_spells(gt, runs)
    P = pm.possession_spells(pm.fill_abstentions(pred, runs), runs)
    best = np.zeros(len(G))
    for iou, i, j in pm.spell_overlaps(G, P):
        best[i] = max(best[i], iou)
    L = np.array([(b - a) / 25 for a, b, _ in G])
    return [(int(((L >= lo) & (L < hi)).sum()), int(((L >= lo) & (L < hi) & (best >= 0.5)).sum()))
            for lo, hi in BUCKETS]


def job(match):
    model, decode = _M["model"], _M["decode"]
    x = tune11.sc_inputs(match, 0)
    s = skillcorner.cached_scene(match)
    ball = noise.smooth_ball(s["ball"])
    p = deadclf.proba(model, deadfeat.compute(ball, s["players"], *deadclf.HALF))
    clf_dead = deadclf.decode(p, s["blocks"], **decode)
    out = {}
    for dname, dead in (("oracle", x["dead"]), ("classifier", clf_dead)):
        for cname, params in CONFIGS.items():
            with harness.with_params(**dict(tune11.DEAD_RULES, **params)):
                labels, _ = run04.labels_from_features(
                    x["fill"], x["blocks"], harness.GAME, x["n"], votes=None, mode="none",
                    dead_hook=tune.replace_dead(dead, x["blocks"]))
            pred = pm.label_codes(labels)
            r = harness.score(s["gt"], pred)
            out[(dname, cname)] = (r["spellF1"], r["poss"], r["poss_gt"], by_length(s["gt"], pred))
    return match, out


if __name__ == "__main__":
    with open(deadclf.MODEL_PATH) as h:
        m = json.load(h)
    _M["model"], _M["decode"] = m, m["decode"]
    with get_context("fork").Pool(8) as pool:
        res = dict(pool.map(job, skillcorner.matches()))
    for dname in ("oracle", "classifier"):
        a = np.array([res[k][(dname, "exp08")][0] for k in res])
        b = np.array([res[k][(dname, "retuned")][0] for k in res])
        d = b - a
        print("{:<10} exp08 {:.3f}  retuned {:.3f}  gain {:+.3f} (se {:.3f}) {}/{} up | poss {:.0f} / {:.0f} (true {:.0f})".format(
            dname, a.mean(), b.mean(), d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int((d > 0).sum()), len(d),
            np.mean([res[k][(dname, "exp08")][1] for k in res]), np.mean([res[k][(dname, "retuned")][1] for k in res]),
            np.mean([res[k][(dname, "exp08")][2] for k in res])))
        for cname in ("exp08", "retuned"):
            tot = np.sum([res[k][(dname, cname)][3] for k in res], axis=0)
            print("    {} matched at IoU>=0.5 by true length: ".format(cname) + "  ".join(
                "{}-{}s {:.0%}".format(lo, "" if hi > 1e8 else int(hi), t[1] / t[0]) for (lo, hi), t in zip(BUCKETS, tot)))
