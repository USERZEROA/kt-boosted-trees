"""Rebuild the manuscript's target counts and outer digests without fitted models.

With no arguments or --self-test this runs in memory only. For a real audit
pass eight --benchmark TEST INFO_LOW INFO_MAIN INFO_HIGH groups in table order.
Use independently acquired question-level test CSVs and split metadata JSON
with T as used for scoring. The event-order CSV must contain asof_time.
Only counts and whole-set digests are emitted. Requires verify_scored_keys.py.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_scored_keys import Source, Universe, require, csv


def panel(entries):
    signatures = {k: hashlib.sha256() for k in ("low", "main", "high", "full")}
    counts = []
    for source, cuts in entries:
        require(len(cuts) == 3 and cuts[0] <= cuts[1] <= cuts[2])
        row = {}
        for tag, cut in zip(signatures, (*cuts, None), strict=True):
            universe = Universe(source, cut)
            signatures[tag].update(bytes.fromhex(universe.triples_sha256))
            row[tag] = len(universe.expected)
        counts.append(row)
    require(len(counts) == 8)
    return {"targets": counts, "sha256": {k: h.hexdigest() for k, h in signatures.items()}}


def load(group):
    test, *info = group
    with test.open(encoding="utf-8-sig", newline="") as stream:
        source = Source.from_csv(stream)
    return source, [float(json.loads(f.read_bytes())["T"]) for f in info]


def self_test():
    # Different last labels ensure that reversing the order changes the root.
    def short(last):
        return Source([dict(questions="1,4,2", concepts="3,4,5", timestamps="1,2,3",
                            responses="0,1," + str(last), selectmasks="1,1,1")], "timestamps")
    examples = [(short(i % 2), [1, 2, 3]) for i in range(8)]
    result = panel(examples)
    raw = b"".join(hashlib.sha256(struct.pack("<qqq", 0, 2, i % 2)).digest() for i in range(8))
    require(result["sha256"]["high"] == hashlib.sha256(raw).hexdigest())
    require(result["sha256"]["high"] != panel(reversed(examples))["sha256"]["high"])
    require(result["targets"] == [{"low": 2, "main": 2, "high": 1, "full": 2}] * 8)
    return {"self_test": "pass"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", nargs=4, type=Path,
                        metavar=("TEST", "LOW", "MAIN", "HIGH"))
    parser.add_argument("--self-test", action="store_true")
    opt = parser.parse_args()
    if opt.benchmark is None:
        result = self_test()
    else:
        require(not opt.self_test and len(opt.benchmark) == 8)
        result = panel(map(load, opt.benchmark))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error):
        sys.exit("Invalid or unavailable input. No data rows are printed.")
