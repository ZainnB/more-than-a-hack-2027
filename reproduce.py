"""Regenerate the submission from the provided data bundle, end to end.

    pip install -r requirements.txt
    python reproduce.py                      # -> submission/<team>.csv, validated
    python reproduce.py --team "My Team"     # another file name
    python reproduce.py --rebuild            # ignore every cache and recompute from the bundle

Inputs (data/README.md): the tactical ATD and its metadata, the Smart Tagging file, the tactical
video's audio track (for the whistle), and the broadcast ATD with its homography. Put the bundle
in ./data or point MTAH_DATA_DIR at it.

What runs, in order (each step is an experiment folder with its own README):
  1. experiments/exp03_keeper_fix     features from the tactical ATD, keeper slots corrected
  2. experiments/exp11_convention     the broadcast recording's ball fills the tactical gaps
  3. experiments/exp08_deadball_clf   stoppages: a logistic classifier trained on IDSSE
                                      (model.json, committed) plus the referee's whistle
  4. experiments/exp02 / exp04        the touch-gated possession state machine, values from
                                      exp06's IDSSE tuning (experiments/exp08_deadball_clf/run.py)
The whole run is deterministic: no randomness anywhere on this path, so two runs produce the
same bytes. The first run builds caches under experiments/*/cache/ (derived from the bundle,
git-ignored), about a minute, mostly decoding the audio for the whistle.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "exp11_convention"))

DEFAULT_TEAM = "Y Que Fue"
SUBMISSION_DIR = os.path.join(ROOT, "submission")
CACHES = ("exp01_geometry_hysteresis", "exp03_keeper_fix", "exp07_team_colour",
          "exp08_deadball_clf", "exp11_convention")


def clear_caches():
    for name in CACHES:
        folder = os.path.join(ROOT, "experiments", name, "cache")
        if os.path.isdir(folder):
            # keep exp07's colour cache (a 20-minute video pass) -- the pipeline never reads it
            for f in os.listdir(folder):
                if not f.startswith("colour_"):
                    os.remove(os.path.join(folder, f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--team", default=DEFAULT_TEAM)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    started = time.time()
    if args.rebuild:
        clear_caches()

    import run as exp11  # experiments/exp11_convention/run.py
    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    out = os.path.join(SUBMISSION_DIR, args.team + ".csv")
    labels, _ = exp11.build_labels(use_fill=True, values="exp08")
    exp11.write_submission(out, labels)
    # the same file under its experiment name, next to the other experiments' outputs
    results = os.path.join(ROOT, "evaluation", "results")
    os.makedirs(results, exist_ok=True)
    shutil.copyfile(out, os.path.join(results, "exp11.csv"))
    print("wrote {}  ({:.0f}s)".format(os.path.relpath(out, ROOT), time.time() - started))
    code = subprocess.call([sys.executable, os.path.join(ROOT, "evaluation", "validate_submission.py"), out])
    raise SystemExit(code)
