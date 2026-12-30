"""Set up XES3G5M for pyKT from the authors' release, which comes split in pyKT's format.

The release has no plain test file. This script builds it from test_quelevel.csv with pyKT's own function, copies the
other question-level files to data/xes3g5m and adds the dataset to pyKT's data_config.json.

python -I ours/prepare_xes.py <pyKT checkout> <question_level folder of the release>
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

TRAIN, TEST = "train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"
WINDOW, LEARNERS = "test_window_sequences_quelevel.csv", "test_quelevel.csv"
ENTRY = {"dpath": "../data/xes3g5m", "num_q": 7652, "num_c": 865, "input_type": ["questions", "concepts"], "max_concepts": 7,
         "min_seq_len": 3, "maxlen": 200, "emb_path": "", "folds": [0, 1, 2, 3, 4], "train_valid_file": TRAIN,
         "test_file": TEST, "test_window_file": WINDOW, "train_valid_file_quelevel": TRAIN, "test_file_quelevel": TEST,
         "test_window_file_quelevel": WINDOW, "test_original_file_quelevel": LEARNERS}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    repo, source = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out = repo / "data" / "xes3g5m"
    if (out / TEST).exists():
        sys.exit(f"{out / TEST} exists")
    sys.path.insert(0, str(repo))
    from pykt.preprocess.split_datasets import generate_sequences

    out.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN, LEARNERS, WINDOW):
        shutil.copyfile(source / name, out / name)
    columns = ["fold", "uid", "questions", "concepts", "responses", "timestamps"]
    rows = generate_sequences(pd.read_csv(out / LEARNERS), columns, min_seq_len=ENTRY["min_seq_len"], maxlen=ENTRY["maxlen"])
    rows.to_csv(out / TEST, index=False, lineterminator="\r\n")          # the line endings of the study's file
    # add_arm_configs.py looks up the base datasets in the .orig copy, which it writes on its first run
    for config in (repo / "configs" / "data_config.json", repo / "configs" / "data_config.json.orig"):
        if config.exists():
            entries = json.loads(config.read_text(encoding="utf8"))
            entries["xes3g5m"] = ENTRY
            config.write_text(json.dumps(entries, indent=4), encoding="utf8")
    print(f"{out}: {len(rows)} test rows")


if __name__ == "__main__":
    main()
