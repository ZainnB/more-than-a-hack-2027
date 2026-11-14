"""SkillCorner open data (A-League 2024/25, MIT) as scenes the exp04 pipeline and scorer run on.

    python experiments/exp10_convention/skillcorner.py          # build every scene, print stats

Why this dataset: it is broadcast tracking -- players extrapolated off screen, ball missing about
40% of the time -- which is the closest public match to our ATD, and its possession labels come
from the provider, not from us. SkillCorner's player possessions require control (a player in
possession), and its team possessions are runs of them by one team: about 3.5 per live minute,
against 3.4 implied by the organisers' convention and 8.4 for IDSSE's flags (LEARNINGS 0e).

Ground truth, at the provider's 10 fps and then upsampled to 25:
  - a team possession runs from the start of its first player possession to the start of the
    other team's next one: possession stays with the last team through passes and loose balls
    (CHALLENGE.md);
  - between two player possessions where the provider flags a game interruption (throw-in, free
    kick, goal kick, corner, goal), or where no player has the ball for over GAP_X_S, the frames
    are X. The ball goes dead somewhere in that gap and SkillCorner does not say where, so those
    frames are not scored. The pipeline is given them as dead (an oracle), which isolates the
    possession layer: the dead-ball layer is fitted on IDSSE, where stoppages are known.

Positions: metres from the pitch centre, as IDSSE scenes. Players are kept as delivered,
extrapolated ones included, since that is what broadcast tracking hands you. The ball is kept
only where the provider marks it detected; between detected samples it is interpolated only
across a single 10 fps step.
"""

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
ROOT = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import possession_metrics as pm  # noqa: E402

# Params
DATA = os.path.join(ROOT, "data", "external", "skillcorner", "matches")
CACHE = os.path.join(HERE, "cache", "sc_{}.npz")
SRC_FPS = 10
FPS = 25
GAP_FRAMES = 200          # X between halves, as in exp06's IDSSE scenes
GAP_X_S = 10.0            # no player in possession for longer than this: treat as a stoppage


def matches():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, "*"))
                  if os.path.isfile(os.path.join(p, os.path.basename(p) + "_match.json")))


def _files(match):
    base = os.path.join(DATA, match, match)
    return (base + "_match.json", base + "_tracking_extrapolated.jsonl",
            base + "_dynamic_events.csv")


def _gt_10fps(events, period, n10):
    """Codes at 10 fps for one period: H/A from team possessions, X in stoppages and outside."""
    import pandas as pd  # noqa: F401  (events arrive as a DataFrame)
    gt = np.full(n10, pm.X, dtype=np.int8)
    pp = events[(events.event_type == "player_possession") & (events.period == period)]
    pp = pp.sort_values("frame_start")
    fs = pp.frame_start.to_numpy(int)
    fe = pp.frame_end.to_numpy(int)
    side = pp.side.to_numpy(int)
    before = pp.game_interruption_before.notna().to_numpy()
    after = pp.game_interruption_after.notna().to_numpy()
    for i in range(len(pp)):
        code = pm.H if side[i] == 0 else pm.A
        last = i == len(pp) - 1
        stop = (not last) and (after[i] or before[i + 1]
                               or (fs[i + 1] - fe[i]) > GAP_X_S * SRC_FPS)
        end = fe[i] + 1 if (last or stop) else fs[i + 1]
        gt[fs[i]:min(end, n10)] = code
    return gt


def build(match):
    import pandas as pd
    meta_path, track_path, events_path = _files(match)
    meta = json.load(open(meta_path))
    home = meta["home_team"]["id"]
    persons = sorted(p["id"] for p in meta["players"])
    column = {pid: i for i, pid in enumerate(persons)}
    team = np.array([0 if p["team_id"] == home else 1 for p in
                     sorted(meta["players"], key=lambda q: q["id"])], dtype=np.int8)

    records = [json.loads(line) for line in open(track_path)]
    n10 = max(r["frame"] for r in records) + 1
    P = len(persons)
    pl = np.full((n10, P, 2), np.nan)
    ball = np.full((n10, 2), np.nan)
    for r in records:
        f = r["frame"]
        b = r.get("ball_data") or {}
        if b.get("x") is not None and b.get("is_detected"):
            ball[f] = (b["x"], b["y"])
        for p in r.get("player_data") or []:
            c = column.get(p["player_id"])
            if c is not None and p.get("x") is not None:
                pl[f, c] = (p["x"], p["y"])

    events = pd.read_csv(events_path, low_memory=False)
    events["side"] = (events.team_id != home).astype(int)

    parts_ball, parts_pl, parts_gt, blocks = [], [], [], []
    cursor = 0
    for per in meta["match_periods"]:
        a10, b10 = int(per["start_frame"]), min(int(per["end_frame"]), n10 - 1)
        gt10 = _gt_10fps(events, per["period"], n10)[a10:b10 + 1]
        t25 = np.arange(int(np.floor((b10 - a10) * FPS / SRC_FPS)) + 1)
        src = a10 + t25 * SRC_FPS / FPS                          # fractional 10 fps index
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, b10)
        w = (src - lo)[:, None]
        pl25 = pl[lo] * (1 - w[..., None]) + pl[hi] * w[..., None]
        exact = w[:, 0] == 0
        pl25[exact] = pl[lo[exact]]
        b25 = ball[lo] * (1 - w) + ball[hi] * w                  # NaN if either sample missing
        b25[exact] = ball[lo[exact]]
        g25 = gt10[np.clip(np.rint(src).astype(int) - a10, 0, len(gt10) - 1)]
        n = len(t25)
        blocks.append((len(blocks) + 1, cursor, cursor + n - 1))
        parts_ball.append(b25)
        parts_pl.append(pl25)
        parts_gt.append(g25)
        cursor += n
        parts_ball.append(np.full((GAP_FRAMES, 2), np.nan))
        parts_pl.append(np.full((GAP_FRAMES, P, 2), np.nan))
        parts_gt.append(np.full(GAP_FRAMES, pm.X, dtype=np.int8))
        cursor += GAP_FRAMES
    return {"match": match, "n": cursor, "blocks": blocks, "team": team,
            "ball": np.concatenate(parts_ball), "players": np.concatenate(parts_pl),
            "gt": np.concatenate(parts_gt)}


def cached_scene(match):
    path = CACHE.format(match)
    if os.path.isfile(path):
        with np.load(path) as h:
            s = {k: h[k] for k in h.files}
        s["blocks"] = [tuple(int(v) for v in row) for row in s["blocks"]]
        s["n"] = int(s["n"])
        s["match"] = match
        return s
    s = build(match)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, n=s["n"], blocks=np.array(s["blocks"]), team=s["team"],
                        ball=s["ball"], players=s["players"], gt=s["gt"])
    return s


def oracle_dead(scene):
    """Stoppage frames (X inside a half) as a dead mask, for tune.replace_dead."""
    dead = np.zeros(scene["n"], dtype=bool)
    for _h, a, b in scene["blocks"]:
        dead[a:b + 1] = scene["gt"][a:b + 1] == pm.X
    return dead


def stats(scene):
    gt = scene["gt"]
    runs = pm.valid_runs(gt)
    sp = pm.possession_spells(gt, runs)
    live = ((gt == pm.H) | (gt == pm.A)).sum() / (FPS * 60.0)
    d = np.array([(b - a) / FPS for a, b, _ in sp])
    graded = gt != pm.X
    seen = ~np.isnan(scene["ball"][:, 0])
    return {"spells": len(sp), "per_min": len(sp) / live, "median_s": float(np.median(d)),
            "le2": float((d <= 2).mean()), "le5": float((d <= 5).mean()),
            "ball_missing_live": float(1 - seen[graded].mean())}


if __name__ == "__main__":
    from multiprocessing import get_context
    ms = matches()
    with get_context("fork").Pool(8) as pool:
        pool.map(cached_scene, ms)
    rows = [stats(cached_scene(m)) for m in ms]
    for m, r in zip(ms, rows):
        print("{}  spells {:4d}  {:.1f}/live-min  median {:.1f}s  <=2s {:.0%}  <=5s {:.0%}  "
              "ball missing in play {:.0%}".format(m, r["spells"], r["per_min"], r["median_s"],
                                                   r["le2"], r["le5"], r["ball_missing_live"]))
    print("\nmean: {:.1f}/live-min  median {:.1f}s  <=2s {:.0%}  <=5s {:.0%}  ball missing in play "
          "{:.0%}".format(*(np.mean([r[k] for r in rows]) for k in
                            ("per_min", "median_s", "le2", "le5", "ball_missing_live"))))
