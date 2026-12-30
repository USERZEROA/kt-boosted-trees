"""Post hoc preflight for the first-component tree. Run audit.py once.

Hash both split files, the cutoff description and the original scoring file.
Read the two item catalogues in train/validation then test order. A conflict
means that one question has multiple first listed components across positions.
Use first_conflicts to route each dataset to fit.py or row_source.py.
audit.json contains aggregate counts and fingerprints in private storage.
See scope.py for the private directory layout and execution order.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import KIT, HERE, SRC, DS, TV, TE, sha, check_code, info, write, hashes, json
import csv
from collections import Counter


def audit(ds):
    files = hashes(ds)
    gi = json.loads((KIT / list(files)[2]).read_text())
    mapping, conflicts, train_q, folds = {}, set(), set(), Counter()
    counts = {}
    for kind in (TV, TE):
        n = positions = different = multi = unseen = missing = 0
        with (KIT / "ours_data" / (ds + "_gt70") / kind).open(newline="") as fp:
            for row in csv.DictReader(fp):
                n += 1
                if kind == TV:
                    folds[int(row["fold"])] += 1
                qs, cs = row["questions"].split(","), row["concepts"].split(",")
                assert len(qs) == len(cs)
                for q, c in zip(qs, cs):
                    if q == "-1":
                        continue
                    if c == "-1":
                        missing += 1
                        continue
                    positions += 1
                    multi += "_" in c
                    first = int(c.partition("_")[0])
                    assert first >= 0
                    if kind == TV:
                        train_q.add(q)
                    elif q not in train_q:
                        unseen += 1
                    if mapping.setdefault(q, first) != first:
                        conflicts.add(q)
                        different += 1
        counts[kind] = dict(rows=n, positions=positions, multi=multi, missing=missing,
                            different_first=different, outside_train_valid=unseen)
    assert sorted(folds) == list(range(5))
    return dict(sha256=files, T=gi["T"], time_column=gi["time_column"], folds=dict(folds),
                files=counts, items=len(mapping), first_conflicts=len(conflicts),
                test_only_items=len(mapping.keys() - train_q), components=len(set(mapping.values())))


if __name__ == "__main__":
    out = dict(**info(), code=check_code(), audit=sha(__file__), scope=sha(SRC / "scope.py"),
               datasets={ds: audit(ds) for ds in DS})
    write(HERE / "audit.json", out)
