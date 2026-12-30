"""AUC of prediction files on the events at or after the cut-off, as in the paper's main comparison.

python -I ours/score_after_cut.py <directory made by make_gt.py> <name>=<file with {} for the fold> [<name>=<file> ...]
python -I ours/score_after_cut.py --all <name>=<file with {} for the fold> [<name>=<file> ...]

A prediction file has four rows: test-file row, position, score, response. All files must cover the same events with the
same responses. The script prints the AUC x 100 of each model, averaged over the five folds, and the lead of the first
model over each other one. With --all it scores every event of the files, as for fits on the standard split. It computes
no intervals; p5/p5_compare.py holds the paper's tests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    if len(sys.argv) < 3 or any("=" not in x or "{}" not in x for x in sys.argv[2:]):
        sys.exit(__doc__)
    every = sys.argv[1] == "--all"
    if not every:
        split = Path(sys.argv[1])
        cut = json.loads((split / "gt_info.json").read_text(encoding="utf8"))["T"]
        test = pd.read_csv(split / "test_sequences_quelevel.csv", dtype=str)
        clock = "asof_time" if "asof_time" in test.columns else "timestamps"
        times = [np.array(x.split(","), dtype=float) for x in test[clock]]
    means, events = {}, None
    for name, pattern in (x.split("=", 1) for x in sys.argv[2:]):
        auc = []
        for fold in range(5):
            row, position, score, response = np.load(pattern.replace("{}", str(fold)))[:4]
            row, position = row.astype(int), position.astype(int)
            order = np.lexsort((position, row))
            keep = np.array([every or times[r][p] >= cut for r, p in zip(row[order], position[order])])
            keys = np.stack([row, position, response])[:, order][:, keep]
            events = keys if events is None else events
            if not np.array_equal(keys, events):
                sys.exit(f"{name}, fold {fold}: events or responses differ from those of the first file")
            auc.append(100 * roc_auc_score(keys[2], score[order][keep]))
        means[name] = np.mean(auc)
    first = next(iter(means))
    print(f"{events.shape[1]:,} events" + ("" if every else " at or after the cut-off"))
    for name, value in means.items():
        print(f"{name:24s} AUC {value:6.2f}" + ("" if name == first else f"   lead of {first} {means[first] - value:+.2f}"))


if __name__ == "__main__":
    main()
