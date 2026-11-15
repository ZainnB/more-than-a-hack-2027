"""The broadcast recording's ball, moved onto the tactical timeline, to fill the tactical ball's gaps.

    python experiments/exp11_convention/broadcast.py            # align, fill, report (label-free)

The broadcast ATD is provided input (DATA.md: "an optional extra input, not synchronised"). The
two recordings are the same match on two clocks. Within a half the broadcast clock runs at the
same rate as the tactical one: replays and close-ups replace the live picture rather than delay
it, so one integer offset per half aligns them. It is found here from the data, every run, by
matching the two balls where both are seen. No ground truth is involved.

A broadcast ball fills a tactical frame only when all of these hold:
  - the tactical ball is missing on that frame;
  - the broadcast ATD has a ball there, and its homography is valid on that frame (DATA.md: the
    broadcast homography is invalid on replays, close-ups and crowd shots);
  - the two balls agree nearby: within +-LOCAL_S, at least LOCAL_MIN frames where both are seen,
    with median distance under AGREE_M. A replay, or any stretch where the alignment does not
    hold, fails this test and fills nothing.
  - the filled stretch joins the tactical ball: at the last tactical frame before it or the first
    after it (whichever exist with a broadcast ball too), the two are within AGREE_M. A first
    version without this filled stretches whose edges were 8 m or more out on 10% of them.
The edge distances that survive are kept (`edge_err`), so tune11.py can give simulated fills
errors of the same size.
Thresholds are set a priori: AGREE_M is about three times the measured agreement (0.7-1.0 m
median per 5000-frame chunk); LOCAL_S is long enough to span a typical tactical gap edge.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
ROOT = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "starter"))

from games import GAME, GAMES, asset_paths, half_video_blocks  # noqa: E402

# Params
CHUNK = 5000              # frames per alignment chunk
SEARCH = (-60000, 60000)  # offsets searched, tactical = broadcast + offset
COARSE_STEP = 5
FIT_M = 2.0               # a chunk's best offset counts only if its median distance is below this
AGREE_M = 3.0
LOCAL_S = 10.0
LOCAL_MIN = 25
CACHE = os.path.join(HERE, "cache", "broadcast_fill_{}.npz")


def read_ball(path):
    """(n, 2) normalised ball, NaN where missing. The ball group is the text after the last ':'."""
    out = []
    with open(path) as handle:
        for line in handle:
            group = line.rstrip("\n").rsplit(":", 1)[-1]
            if not group or group[0] == "N":
                out.append((np.nan, np.nan))
                continue
            fields = group.split(",")
            out.append((float(fields[0]), float(fields[1])))
    return np.array(out)


def read_valid(path):
    """Boolean per broadcast frame: the homography row is marked valid."""
    import pandas as pd
    h = pd.read_csv(path, usecols=["frame", "valid"])
    valid = np.zeros(int(h.frame.max()) + 1, dtype=bool)
    valid[h.frame.to_numpy(int)] = h.valid.to_numpy() == 1
    return valid


def _median_distance(T, B, ti, bi):
    ok = ~np.isnan(T[ti, 0]) & ~np.isnan(B[bi, 0])
    if ok.sum() < 150:
        return np.inf, int(ok.sum())
    d = np.hypot(T[ti[ok], 0] - B[bi[ok], 0], T[ti[ok], 1] - B[bi[ok], 1])
    return float(np.median(d)), int(ok.sum())


def chunk_offsets(T, B):
    """[(chunk_start, offset, median_m)] best offset per broadcast chunk, metres in, metres out."""
    nT, nB = len(T), len(B)
    out = []
    for c0 in range(0, nB, CHUNK):
        c1 = min(nB, c0 + CHUNK)
        best = (np.inf, None)
        for o in range(SEARCH[0], SEARCH[1], COARSE_STEP):
            bi = np.arange(c0, c1, COARSE_STEP)
            ti = bi + o
            ok = (ti >= 0) & (ti < nT)
            if ok.sum() < 200:
                continue
            m, _ = _median_distance(T, B, ti[ok], bi[ok])
            if m < best[0]:
                best = (m, o)
        if best[1] is None:
            continue
        fine = (np.inf, None)
        for o in range(best[1] - COARSE_STEP, best[1] + COARSE_STEP + 1):
            bi = np.arange(c0, c1)
            ti = bi + o
            ok = (ti >= 0) & (ti < nT)
            m, _ = _median_distance(T, B, ti[ok], bi[ok])
            if m < fine[0]:
                fine = (m, o)
        out.append((c0, fine[1], fine[0]))
    return out


def half_offsets(chunks, nB, T):
    """One offset per tactical half: the most common offset among well-fitting chunks landing in it.

    Neighbouring chunks disagree by a frame or two (the fit is a median over noisy balls), so the
    mode is taken over chunks rounded to the nearest 5 and then refined on all their frames.
    """
    blocks = half_video_blocks(GAME)
    out = {}
    for half, first, last in blocks:
        votes = {}
        for c0, o, m in chunks:
            centre = c0 + CHUNK // 2 + o
            if m < FIT_M and first <= centre <= last:
                votes.setdefault(int(round(o / 5.0)) * 5, []).append((c0, o))
        if not votes:
            continue
        group = max(votes.values(), key=len)
        out[half] = int(np.median([o for _c, o in group]))
    return out


def build(game=GAME, data_dir=None):
    pitch = np.array(GAMES[game]["pitch"])
    tac = asset_paths(game, data_dir, source="tactical")
    bro = asset_paths(game, data_dir, source="broadcast")
    T = read_ball(tac["atd_raw"])
    B = read_ball(bro["atd_raw"])
    valid = read_valid(bro["homography"])
    Tm, Bm = T * pitch, B * pitch
    chunks = chunk_offsets(Tm, Bm)
    offsets = half_offsets(chunks, len(B), Tm)

    nT = len(T)
    bidx = np.full(nT, -1, dtype=np.int64)
    for half, first, last in half_video_blocks(game):
        if half not in offsets:
            continue
        t = np.arange(first, last + 1)
        b = t - offsets[half]
        ok = (b >= 0) & (b < len(B))
        bidx[t[ok]] = b[ok]

    have = bidx >= 0
    Bon = np.full((nT, 2), np.nan)
    Bon[have] = B[bidx[have]]
    hv = np.zeros(nT, dtype=bool)
    hv[have] = valid[np.minimum(bidx[have], len(valid) - 1)]
    Bon[~hv] = np.nan

    # local agreement: rolling median is expensive; a rolling share of close pairs is enough
    both = ~np.isnan(T[:, 0]) & ~np.isnan(Bon[:, 0])
    dist = np.full(nT, np.nan)
    dist[both] = np.hypot(*(Tm[both] - Bon[both] * pitch).T)
    w = int(LOCAL_S * GAMES[game]["fps"])
    kernel = np.ones(2 * w + 1)
    n_both = np.convolve(both.astype(float), kernel, mode="same")
    n_close = np.convolve((both & (dist < AGREE_M)).astype(float), kernel, mode="same")
    agree = (n_both >= LOCAL_MIN) & (n_close >= 0.5 * n_both)    # median under AGREE_M

    use = np.isnan(T[:, 0]) & ~np.isnan(Bon[:, 0]) & agree
    edges = np.diff(np.concatenate(([0], use.astype(np.int8), [0])))
    keep = np.zeros(nT, dtype=bool)
    edge_err = []
    Braw = np.full((nT, 2), np.nan)
    Braw[have] = B[bidx[have]]
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        errs = [float(np.hypot(*((T[f] - Braw[f]) * pitch))) for f in (a - 1, b)
                if 0 <= f < nT and not np.isnan(T[f, 0]) and not np.isnan(Braw[f, 0])]
        if errs and max(errs) < AGREE_M:
            keep[a:b] = True
            edge_err += errs
    fill = np.full((nT, 2), np.nan)
    fill[keep] = Bon[keep]
    return {"fill": fill, "offsets": np.array([[h, o] for h, o in sorted(offsets.items())]),
            "chunks": np.array(chunks, dtype=float), "tactical": T,
            "edge_err": np.array(edge_err)}


def load(game=GAME, data_dir=None, rebuild=False):
    path = CACHE.format(game)
    if not rebuild and os.path.isfile(path):
        with np.load(path) as h:
            return {k: h[k] for k in h.files}
    out = build(game, data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    out = load(rebuild=args.rebuild)
    print("offsets (half, tactical = broadcast + offset):", out["offsets"].tolist())
    good = out["chunks"][out["chunks"][:, 2] < FIT_M]
    print("chunks fitting under {} m: {} of {}, median distance {:.2f} m".format(
        FIT_M, len(good), len(out["chunks"]), np.median(good[:, 2])))
    T, fill = out["tactical"], out["fill"]
    graded = np.zeros(len(T), dtype=bool)
    for _h, a, b in half_video_blocks(GAME):
        graded[a:b + 1] = True
    seenT = ~np.isnan(T[:, 0])
    filled = ~np.isnan(fill[:, 0])
    print("in-match frames {}: tactical ball seen {:.1%}, after fill {:.1%}; filled {} frames "
          "({:.1%} of the tactical gaps)".format(graded.sum(), seenT[graded].mean(),
                                                 (seenT | filled)[graded].mean(),
                                                 (filled & graded).sum(),
                                                 filled[graded & ~seenT].mean()))
    e = out["edge_err"]
    print("edge error of kept fills: median {:.2f} m, p90 {:.2f} m (n={})".format(
        np.median(e), np.percentile(e, 90), len(e)))
