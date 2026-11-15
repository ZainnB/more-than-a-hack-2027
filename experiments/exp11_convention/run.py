"""exp11 on the provided match: exp08, with the broadcast recording's ball filling the tactical gaps.

    python experiments/exp11_convention/run.py                    # -> evaluation/results/exp11.csv
    python experiments/exp11_convention/run.py --values retuned   # + the re-tune (not adopted)
    python experiments/exp11_convention/run.py --no-fill          # = exp08, byte for byte

The possession layer keeps exp08's values: the re-tune for controlled possession (tune11.py) won
clearly on SkillCorner but not beyond twice its standard error on relabelled IDSSE, so by the
rule written before the grid ran, the incumbent stays.

Everything else is exp08's: the keeper-corrected features, the Smart Tagging votes, the dead-ball
classifier on the tactical tracking alone, and the whistle.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
ROOT = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, ROOT)
sys.path.insert(0, EXPERIMENTS)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EXPERIMENTS, "exp06_idsse"))
sys.path.insert(0, os.path.join(EXPERIMENTS, "exp08_deadball_clf"))
sys.path.insert(0, os.path.join(ROOT, "starter"))

import harness  # noqa: E402
import tune  # noqa: E402
import broadcast  # noqa: E402
from exp03_keeper_fix import features as feat3  # noqa: E402
from exp01_geometry_hysteresis import team as exp01_team  # noqa: E402
from exp04_boundary_timing import run as run04  # noqa: E402
from baseline import write_submission  # noqa: E402
from games import GAME, GAMES, half_video_blocks  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "evaluation", "results", "exp11.csv")
FEATURES_CACHE = os.path.join(HERE, "cache", "features_filled_{}.npz")

# "retuned" is tune11.py's choice (grid "ext", interior optimum): SkillCorner +0.075 held out,
# 20/20; relabelled IDSSE +0.017 (se 0.009), 5/7 -- under the 2-se bar, so not adopted.
VALUES = {"exp08": {"margin_m": 1.0, "k_fallback": 75, "use_touch": True,
                    "min_possession_s": 0.3},
          "retuned": {"margin_m": 0.5, "k_fallback": 25, "use_touch": False,
                      "min_possession_s": 3.0}}
RULES = {"slow_speed": 1.5, "slow_min_frames": 500, "max_dead": 250, "ball_lost_frames": 125}


def filled_features(game=GAME, data_dir=None, rebuild=False):
    path = FEATURES_CACHE.format(game)
    if not rebuild and os.path.isfile(path):
        with np.load(path) as h:
            return {k: h[k] for k in h.files}
    fill = broadcast.load(game, data_dir)["fill"]
    out = feat3.extract(game, data_dir, ball_fill=fill)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def _exp08():
    """exp08's run.py, loaded by path: `import run` would find this file."""
    import importlib.util
    path = os.path.join(EXPERIMENTS, "exp08_deadball_clf", "run.py")
    spec = importlib.util.spec_from_file_location("exp08_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_labels(use_fill=True, values="exp08", game=GAME, data_dir=None):
    run08 = _exp08()
    run08.apply(RULES)
    run08.apply(VALUES[values])
    features = filled_features(game, data_dir) if use_fill else feat3.load(game, data_dir)
    votes = exp01_team.tag_team_votes(features, game, data_dir)
    blocks = half_video_blocks(game)
    hook = tune.replace_dead(run08.classifier_dead(game, data_dir, True), blocks)
    return run04.labels_from_features(features, blocks, game, GAMES[game]["n_video_frames"],
                                      votes=votes, mode="none", data_dir=data_dir,
                                      dead_hook=hook)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-fill", action="store_true")
    parser.add_argument("--values", choices=list(VALUES), default="exp08")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the filled features")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.rebuild:
        filled_features(rebuild=True)
    labels, _ = build_labels(not args.no_fill, args.values)
    path = write_submission(args.out, labels)
    graded = np.zeros(len(labels), dtype=bool)
    for _h, first, last in half_video_blocks(GAME):
        graded[first:last + 1] = True
    print("wrote {} -> {}  (fill: {}, values: {})".format(
        len(labels), os.path.relpath(path, ROOT), not args.no_fill, args.values))
    for name in ("H", "A", "D", "X"):
        print("  {}  {:5.1f}%".format(name, 100.0 * np.mean(labels[graded] == name)))
