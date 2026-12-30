"""pyKT's preparation of Junyi 2015 without the files that the study does not use.

For this benchmark pyKT's data_preprocess.py also writes sliding-window and concept-level files. We stopped it after 39
minutes, when it had written 79 GB and used 63 GB of memory. This script calls pyKT's own reader and question-level split
and leaves out the window step. As in the study, pyKT's entry for the window file then names the plain test file.

python -I ours/prepare_junyi.py <pyKT checkout>

The checkout must hold data/junyi2015/junyi_ProblemLog_original.csv and data/junyi2015/junyi_Exercise_table.csv.
"""
import json
import os
import sys
from pathlib import Path

NAME = "junyi2015"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(repo))
    from pykt.preprocess import process_raw_data
    from pykt.preprocess import split_datasets_que as split

    os.chdir(repo / "examples")          # pyKT's paths are relative to this folder
    config = Path("../configs/data_config.json")
    folder, converted = process_raw_data(NAME, {NAME: f"../data/{NAME}/junyi_ProblemLog_original.csv"})
    split.generate_window_sequences = lambda rows, columns, maxlen=200, pad_val=-1: rows.iloc[:0]
    split.main(folder, converted, NAME, str(config), min_seq_len=3, maxlen=200, kfold=5)
    (Path(folder) / "test_window_sequences_quelevel.csv").unlink()
    for name in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"):
        path = Path(folder) / name
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))          # the line endings of the study's files
    entries = json.loads(config.read_text(encoding="utf8"))
    entries[NAME]["test_window_file_quelevel"] = entries[NAME]["test_file_quelevel"]
    config.write_text(json.dumps(entries, indent=4), encoding="utf8")


if __name__ == "__main__":
    main()
