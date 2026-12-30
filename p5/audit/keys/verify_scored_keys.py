"""Independent event audit for the question-level tree and tracing comparison.

Python 3.10+ and NumPy. With no arguments, run only in-memory synthetic tests.
To check files you are authorised to use, pass --source TEST.csv with either
--cutoff-info INFO.json (numeric T) or --full-test, followed by one or more
.npy exports. Format: four rows [file row, position, ignored score, label].
Use --keys-only for aligned auxiliary arrays. File rows and positions are
zero based. The command writes only ordered aggregate checks to stdout.
No fitting, loading of model objects, metric calculation or pickle decoding.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np


def require(ok):
    if not ok:
        raise ValueError("source, dimensions or audit invariants invalid")


def digest(matrix):
    """SHA-256 of row-major, little-endian signed 64-bit integers."""
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype="<i8").tobytes()).hexdigest()


def field(row, key, typ):
    return [typ(t) for t in row[key].split(",")]


class Source:
    """An independent file-order index. No export is accepted as input."""

    def __init__(self, rows, time_column):
        self.clock = time_column
        reasons, labels, times, lengths = [], [], [], []
        for row in rows:
            q = field(row, "questions", int)
            kc = field(row, "concepts", str)
            y = field(row, "responses", int)
            mask = field(row, "selectmasks", int)
            t = field(row, time_column, float)
            require(0 < len(q) <= 200)
            row_reason = []
            padded = False
            for pos, (item, comp, response, selected, stamp) in enumerate(
                    zip(q, kc, y, mask, t, strict=True)):
                require(item >= -1 and selected in (-1, 0, 1))
                require(response in (-1, 0, 1) and math.isfinite(stamp))
                if item == -1:
                    padded = True
                    require(comp == "-1" and response == -1)
                    reason = 1
                else:
                    require(not padded)
                    require(comp == "-1" or all(int(x) >= 0 for x in comp.split("_")))
                    if comp == "-1" or response == -1:
                        reason = 2
                    elif pos == 0:
                        reason = 3
                    elif selected != 1:
                        reason = 4
                    elif row_reason[-1] in (1, 2):
                        reason = 5
                    else:
                        reason = 0
                row_reason.append(reason)
            lengths.append(len(q))
            reasons.append(row_reason)
            labels.append(y)
            times.append(t)
        require(len(lengths) > 0)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.width = max(lengths)

        def dense(parts, fill, dtype):
            return np.asarray([p + [fill] * (self.width - len(p)) for p in parts],
                              dtype=dtype).reshape(-1)
        self.reason = dense(reasons, 1, np.int8)
        self.y = dense(labels, -1, np.int8)
        self.t = dense(times, -1, np.float64)

    @classmethod
    def from_csv(cls, stream):
        rows = csv.DictReader(stream)
        names = rows.fieldnames or []
        require(len(set(names)) == len(names))
        clock = "asof_time" if "asof_time" in names else "timestamps"
        return cls(rows, clock)


class Universe:
    """A single scope, fixed before inspecting any output."""

    def __init__(self, source, cutoff):
        self.src = source
        require(cutoff is None or math.isfinite(cutoff))
        self.cutoff = cutoff
        keep = source.reason == 0
        if cutoff is not None:
            keep &= source.t >= cutoff
        self.expected = np.flatnonzero(keep)
        self.labels = source.y[self.expected]
        require(len(self.expected) > 0 and np.all(np.diff(self.expected) > 0))
        self.keys_sha256, self.triples_sha256 = self.hashes(self.expected, self.labels)

    def hashes(self, key, y):
        r, p = np.divmod(key, self.src.width)
        k = digest(np.column_stack((r, p)))
        if y is None or not np.all((y == 0) | (y == 1)):
            return k, None
        return k, digest(np.column_stack((r, p, y)))

    def check(self, a, auxiliary=False):
        """Check the scored projection using source times, not export order.

        A coordinate outside the source cannot be assigned a time and fails
        the audit. In-range pre-cutoff positions are outside a cutoff check.
        Duplicates are surplus occurrences, extra keys are distinct, and
        wrong labels count occurrences at otherwise eligible coordinates.
        """
        require(isinstance(a, np.ndarray) and a.ndim == 2 and a.dtype.kind in "iuf")
        require(a.shape[0] >= 2 if auxiliary else a.shape[0] == 4)
        s = self.src
        r, p = a[0], a[1]
        valid = (np.isfinite(r) & np.isfinite(p) & (r >= 0) & (r < len(s.lengths))
                 & (p >= 0) & (p < s.width) & (r == np.floor(r)) & (p == np.floor(p)))
        ix = np.flatnonzero(valid)
        rr = r[ix].astype(np.int64)
        pp = p[ix].astype(np.int64)
        within = pp < s.lengths[rr]
        ix = ix[within]
        key = (rr * s.width + pp)[within]
        invalid = len(r) - len(ix)
        if self.cutoff is not None:
            selected = s.t[key] >= self.cutoff
            ix, key = ix[selected], key[selected]
        if np.any(key[1:] < key[:-1]):
            perm = np.argsort(key, kind="stable")
            key, ix = key[perm], ix[perm]
        unique = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool)
        distinct = key[unique]
        eligible = s.reason[key] == 0
        extras = int(np.count_nonzero(~eligible[unique]))
        missing = len(self.expected) - len(distinct) + extras
        duplicate = len(key) - len(distinct)
        y = None if auxiliary else a[3, ix]
        wrong = None if auxiliary else int(np.count_nonzero(eligible & (y != s.y[key])))
        direct = np.array_equal(key, self.expected) and (auxiliary or np.array_equal(y, self.labels))
        require(direct == (not (missing or extras or duplicate or wrong)))
        kh, yh = self.hashes(key, y)
        if direct:
            require(kh == self.keys_sha256 and (auxiliary or yh == self.triples_sha256))
        causes = np.bincount(s.reason[distinct], minlength=6)
        return dict(expected=len(self.expected), observed=len(key), missing=missing,
                    extra=extras, duplicate=duplicate, wrong=wrong, invalid=invalid,
                    padding=int(causes[1]), bad_target=int(causes[2]), reset=int(causes[3]),
                    masked=int(causes[4]), bad_history=int(causes[5]),
                    keys_sha256=kh, triples_sha256=yh, exact=bool(direct and invalid == 0))


def self_test():
    # Row 1 has no targets. Row 2 continues the same learner on a fresh row.
    def example(q, c, y, m, times):
        return dict(uid="same", questions=q, concepts=c, responses=y,
                    selectmasks=m, timestamps="0,0,0,0,0", asof_time=times)
    rows = [
        example("8,3,4,5,6", "0,5_6,4,7,5", "1,0,1,0,1", "1,1,0,1,1", "1,9,12,10,11"),
        example("1,2,-1,-1,-1", "3,4,-1,-1,-1", "0,1,-1,-1,-1", "1,0,-1,-1,-1", "5,6,-1,-1,-1"),
        example("1,2,3,-1,-1", "6,4,1,-1,-1", "0,1,0,-1,-1", "1,1,1,-1,-1", "12,10,14,-1,-1")]
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    stream.seek(0)
    src = Source.from_csv(stream)
    target, full = Universe(src, 10.0), Universe(src, None)
    # Independent hand-coded oracle, with one additional legal pre-cutoff event.
    a = np.array([[0, 0, 0, 2, 2], [1, 3, 4, 1, 2], [0.5] * 5, [0, 0, 1, 1, 0]], float)
    require(target.check(a)["exact"] and full.check(a)["exact"])
    require(target.check(a[:, ::-1])["exact"] and target.check(a[:, 1:])["exact"])
    require(full.check(a[:, 1:])["missing"] == 1)
    require(Universe(src, 10.25).check(a)["observed"] == 2)
    require(target.check(a[:2], True)["exact"])
    require(target.keys_sha256 == digest([[0, 3], [0, 4], [2, 1], [2, 2]]))
    require(target.triples_sha256 == digest([[0, 3, 0], [0, 4, 1], [2, 1, 1], [2, 2, 0]]))
    checked = []

    def shared(name, broken, **expected):
        # A first-export reference would see identical sorted keys and labels.
        copies = [broken.copy() for _ in range(12)]
        require(all(np.array_equal(broken[[0, 1, 3]], b[[0, 1, 3]]) for b in copies))
        for b in copies:
            result = target.check(b)
            require(not result["exact"] and all(result[k] == n for k, n in expected.items()))
        checked.append(name)

    shared("common omission", a[:, :-1], missing=1)
    shared("common duplicate", np.c_[a, a[:, -1]], duplicate=1)
    shared("equal-size replacement", np.c_[a[:, :-1], a[:, 1]], missing=1, duplicate=1)
    shared("common masked target", np.c_[a, [0, 2, 0.5, 1]], masked=1, extra=1)
    shared("row reset", np.c_[a, [2, 0, 0.5, 0]], reset=1, extra=1)
    for bad in ([-1, 1], [2, -1], [3, 0], [2, 5], [0.5, 2], [0, 3.5], [np.inf, 3]):
        require(target.check(np.c_[a, [*bad, 0.5, 1]])["invalid"] == 1)
    require(full.check(np.c_[a, [2, 3, 0.5, -1]])["padding"] == 1)
    for bad in (1, 0.25, np.nan):
        changed = a.copy()
        changed[3, -1] = bad
        require(target.check(changed)["wrong"] == 1 and not target.check(changed)["exact"])
    require(target.check(a[:, :0])["missing"] == 4)
    require(not target.check(a[:2, :-1], True)["exact"])
    ragged = Source([example("1,2", "1,2", "1,0", "1,1", "0,1"), rows[-1]], "asof_time")
    require(Universe(ragged, None).check(np.array([[0], [2]]), True)["invalid"] == 1)
    try:
        Source([example("1,-1,2", "1,-1,0", "1,-1,0", "1,-1,1", "0,-1,2")], "asof_time")
    except ValueError:
        pass
    else:
        raise AssertionError("interior padding accepted")
    return {"self_test": "pass", "shared_failures_detected": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--source", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cutoff-info", type=Path)
    group.add_argument("--full-test", action="store_true")
    parser.add_argument("--keys-only", action="store_true")
    parser.add_argument("exports", nargs="*", type=Path)
    opt = parser.parse_args()
    if opt.self_test or len(sys.argv) == 1:
        if opt.source or opt.exports or opt.keys_only or opt.cutoff_info or opt.full_test:
            parser.error("self-test takes no inputs")
        print(json.dumps(self_test()))
        return 0
    if not (opt.source and opt.exports and (opt.cutoff_info or opt.full_test)):
        parser.error("provide source, scope and exports")
    with opt.source.open(encoding="utf-8-sig", newline="") as f:
        source = Source.from_csv(f)
    cutoff = None if opt.full_test else float(json.loads(opt.cutoff_info.read_bytes())["T"])
    scope = Universe(source, cutoff)
    ok = True
    for i, p in enumerate(opt.exports):
        value = scope.check(np.load(p, allow_pickle=False), opt.keys_only)
        print(json.dumps({"export": i, **value}, allow_nan=False))
        ok = ok and value["exact"]
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error):
        sys.exit("Invalid or unavailable input. No data rows are printed.")
