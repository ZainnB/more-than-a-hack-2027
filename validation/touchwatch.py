"""A blind watch list for the question exp09 cannot answer: is a 1-3 s switch a real possession?

    python validation/touchwatch.py                      # write the list and the key
    python validation/touchwatch.py --model exp09_w75mp3
    python validation/touchwatch.py --key                # print the key (AFTER watching)

Why
---
exp09's learned touch model finds many more changes of team than exp08 (lesson: it beats the rule
detector 0.72 against 0.49 on IDSSE), and on our four windows it adds switches our hand labels do
not have, most of them 1-3 s flip-and-backs. Two readings, opposite conclusions:

  - they are real one-touch interceptions and clearances. The official convention counts those
    (LEARNINGS lesson 0b: an interception is a possession with no requirement of control), our
    hand labels strip them out, and exp09 should ship.
  - they are phantom touches: a presser near a ball he never touched. Then the ceiling is in the
    tracking, and the answer is our own ball and player tracking.

IDSSE cannot decide it, because IDSSE's own convention has about twice the official possession
rate (lesson 0e). Only the video can.

Blind by construction
---------------------
The list gives timestamps and nothing else. It does not say which moments are disputed, which the
model and the labels agree on, or which way either of them went: those are the answers. Three
kinds of row are mixed in and not marked.

  disputed   the model changes team here, the hand labels do not       <- the question
  agreed     both change team here                                     <- control: should be yes
  missing    the hand labels change team here, the model does not      <- control: a real change
  quiet      neither changes team within 2 s                           <- control: should be no

Marking everything "a touch, possession changed" would score the disputed rows as real while also
failing every quiet row, which is how this list catches an over-calling watcher -- the bias the
blind protocol exists to stop (2026-11-08: "i think I have been very biased in the hand annotated
windows").

For each row, write down what the video shows: did possession change hands within about a second
of the timestamp, and if so, to which team (H = Barcelona, A = Athletic)? Then run --key.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import possession_metrics as pm  # noqa: E402
import compare  # noqa: E402
from towatch import match_time, video_time  # noqa: E402

# Params
NEAR_FRAMES = 25        # +-1 s: two boundaries this close are the same event
QUIET_FRAMES = 50       # a quiet control has no boundary of either kind within 2 s
N_QUIET = 10
SEED = 20261112         # the draw is seeded so the list is reproducible and auditable

# How many of each kind to keep. All four windows together hold ~58 disputed moments, which is
# more than the question needs and more than anyone will sit through: if the disputed rows split
# 80/20 either way, 30 of them show it plainly. The controls are sized to catch an over-calling
# watcher without padding the list -- a dozen quiet rows is enough that marking everything as a
# change is obvious. Capping is a seeded draw, so the list is reproducible, and the full set is
# still available with --all.
QUOTA = {"disputed": 30, "agreed": 8, "missing": 8, "quiet": 12}

WINDOWS = ("public", "win1", "win2", "win3")
LIST_PATH = os.path.join(HERE, "touchwatch.txt")
KEY_PATH = os.path.join(HERE, "touchwatch_key.txt")


def team_changes(codes, a, b):
    """Frames in [a, b) where the team changes with live play on both sides of the boundary."""
    out = []
    for f in range(a + 1, b):
        if codes[f] in (pm.H, pm.A) and codes[f - 1] in (pm.H, pm.A) and codes[f] != codes[f - 1]:
            out.append(f)
    return out


def duration(codes, f):
    """How long the possession starting at f lasts, in seconds."""
    rest = codes[f:]
    same = np.flatnonzero(rest != rest[0])
    return (same[0] if len(same) else len(rest)) / 25.0


def collect(model, windows=WINDOWS):
    """[(frame, kind, model_said, labels_said)] over every window, chronological."""
    gts = compare.ground_truths()
    pred = pm.label_codes(pm.read_label_csv(os.path.join(compare.RESULTS, model + ".csv")))
    rng = np.random.default_rng(SEED)
    rows = []
    for name in windows:
        gt = gts[name]
        graded = np.flatnonzero(gt != pm.X)
        a, b = int(graded[0]), int(graded[-1]) + 1
        mine, theirs = team_changes(pred, a, b), team_changes(gt, a, b)
        near = lambda f, S: [s for s in S if abs(f - s) <= NEAR_FRAMES]  # noqa: E731

        for f in mine:
            hit = near(f, theirs)
            kind = "agreed" if hit else "disputed"
            said = pm.LABELS[gt[hit[0]]] if hit else pm.LABELS[gt[f]] + " (no change)"
            rows.append((f, name, kind, "{} for {:.1f}s".format(
                pm.LABELS[pred[f]], duration(pred, f)), said))
        for f in theirs:
            if not near(f, mine):
                rows.append((f, name, "missing", "{} (no change)".format(pm.LABELS[pred[f]]),
                             "{} for {:.1f}s".format(pm.LABELS[gt[f]], duration(gt, f))))

        live = (gt[a:b] == pm.H) | (gt[a:b] == pm.A)
        busy = np.zeros(b - a, dtype=bool)
        for f in mine + theirs:
            busy[max(0, f - a - QUIET_FRAMES):f - a + QUIET_FRAMES] = True
        pool = np.flatnonzero(live & ~busy) + a
        pool = pool[(pool > a + 125) & (pool < b - 125)]
        for f in rng.choice(pool, size=min(N_QUIET, len(pool)), replace=False):
            rows.append((int(f), name, "quiet", "{} (no change)".format(pm.LABELS[pred[f]]),
                         "{} (no change)".format(pm.LABELS[gt[f]])))
    rows.sort()
    return rows


def subsample(rows, quota=QUOTA, seed=SEED):
    """Keep at most quota[kind] of each kind, drawn evenly across the windows."""
    rng = np.random.default_rng(seed + 1)
    keep = []
    for kind, limit in quota.items():
        pool = [r for r in rows if r[2] == kind]
        if len(pool) <= limit:
            keep += pool
            continue
        # spread the draw over the windows rather than letting one busy window fill the quota
        by_window = {}
        for r in pool:
            by_window.setdefault(r[1], []).append(r)
        order = []
        for window in sorted(by_window):
            group = by_window[window]
            order.append([group[i] for i in rng.permutation(len(group))])
        while sum(len(g) for g in order) and len(
                [r for r in keep if r[2] == kind]) < limit:
            for group in order:
                if group and len([r for r in keep if r[2] == kind]) < limit:
                    keep.append(group.pop())
    keep.sort()
    return keep


def render_list(rows, model):
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    out = ["BLIND WATCH LIST -- does possession change hands at this moment?",
           "",
           "{} moments across the four annotated windows, chronological. Which kind each row is".
           format(len(rows)),
           "is deliberately not shown: that is the answer. The key is in touchwatch_key.txt and",
           "lists {} kinds of row; read it only after filling this in.".format(len(counts)),
           "",
           "For each row write: did possession change hands within about a second of the",
           "timestamp, and to whom? H = Barcelona (home), A = Athletic (away), or 'no' for no",
           "change. '?' is a valid answer and more useful than a guess -- it means the video",
           "cannot settle it either, which is itself a finding.",
           "",
           "video is frame/25, what annotate.py seeks to. match is the burnt-in clock.",
           "",
           "  {:<10} {:<9} {:<7} {}".format("video", "match", "window", "verdict"),
           "  {:<10} {:<9} {:<7} {}".format("-" * 10, "-" * 9, "-" * 7, "-" * 24)]
    for frame, window, _kind, _mine, _theirs in rows:
        out.append("  {:<10} {:<9} {:<7} ______________________".format(
            video_time(frame), match_time(frame), window))
    out += ["", "model under test: {} (not shown per row on purpose)".format(model)]
    return "\n".join(out)


def render_key(rows, model):
    out = ["WATCH LIST KEY -- read after watching, not before", "",
           "  {:<10} {:<9} {:<7} {:<9} {:<22} {}".format(
               "video", "match", "window", "kind", model, "hand labels"),
           "  {:<10} {:<9} {:<7} {:<9} {:<22} {}".format(
               "-" * 10, "-" * 9, "-" * 7, "-" * 9, "-" * 22, "-" * 22)]
    for frame, window, kind, mine, theirs in rows:
        out.append("  {:<10} {:<9} {:<7} {:<9} {:<22} {}".format(
            video_time(frame), match_time(frame), window, kind, mine, theirs))
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    out += ["", "  " + "   ".join("{} {}".format(v, k) for k, v in sorted(counts.items())), "",
            "How to read your answers",
            "",
            "  disputed rows answered with a change, and the model's team  -> the model is right",
            "      and our hand labels miss one-touch interceptions. Correct the labels and ship",
            "      exp09; the convention question is settled in the model's favour.",
            "  disputed rows answered 'no change'                          -> phantom touches.",
            "      The ceiling is in the tracking: ball and player tracking of our own is the",
            "      only route, and exp08 stays the submission.",
            "  quiet rows answered with a change                           -> the watching is",
            "      over-calling, and the disputed answers cannot be trusted. Re-watch with the",
            "      bar set by the agreed rows.",
            "  missing rows answered with a change                         -> real changes the",
            "      model still does not find, measured rather than assumed.",
            "  '?' answers                                                 -> the tactical camera",
            "      cannot resolve the touch. That is the argument for the broadcast angle, and a",
            "      number for the technical document."]
    return "\n".join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="exp09", help="a name in evaluation/results/")
    parser.add_argument("--key", action="store_true", help="print the key instead of writing")
    parser.add_argument("--all", action="store_true", help="every moment, not the capped draw")
    args = parser.parse_args()

    rows = collect(args.model)
    full = len(rows)
    if not args.all:
        rows = subsample(rows)
    if args.key:
        print(render_key(rows, args.model))
        raise SystemExit(0)
    open(LIST_PATH, "w").write(render_list(rows, args.model) + "\n")
    open(KEY_PATH, "w").write(render_key(rows, args.model) + "\n")
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    print("wrote {}  ({} of {} moments: {})".format(
        os.path.relpath(LIST_PATH, ROOT), len(rows), full,
        ", ".join("{} {}".format(v, k) for k, v in sorted(counts.items()))))
    print("wrote {}  -- do not open it first".format(os.path.relpath(KEY_PATH, ROOT)))
