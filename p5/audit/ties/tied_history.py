"""Audit scored targets in question-level, recorded-order response histories.

Python 3.10+ with NumPy. Run --self-test on synthetic data only. For a
permitted local replication, supply --source CSV --cutoff-info JSON,
--tree plus fold files, --ablation plus fold files, and a repeated
--opponent followed by fold files in the same order. Use --seconds for
whole-second bins instead of exact recorded milliseconds. No training.
Input arrays have rows (file row, position, probability, label). The
output is aggregate. Opponents are identified by input order. The caller
must verify file provenance and permission before supplying any data.
"""
import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


WINDOW = 50
GROUPS = ("all", "first", "start", "none", "exposed", "row_first",
          "query_no", "query_yes", "combined_no", "combined_yes",
          "reachable_no", "reachable_yes")


def check(test):
    if not test:
        raise ValueError("Invalid input or failed audit invariant")


def read_rows(stream, cutoff):
    """Read the original order. Keep all history, even unselected positions."""
    check(math.isfinite(cutoff) and cutoff >= 0)
    reader = csv.DictReader(stream)
    names = reader.fieldnames or []
    check("timestamps" in names and "asof_time" not in names and
          len(names) == len(set(names)))
    lines, lengths, stamps = [], [], []
    for i, row in enumerate(reader):
        learner = int(row["uid"])
        check("fold" not in row or int(row["fold"]) == -1)
        cols = [row[k].split(",") for k in
                ("questions", "concepts", "responses", "selectmasks", "timestamps")]
        width = len(cols[0])
        check(0 < width <= 200)
        lengths.append(width)
        entries = []
        padded = False
        for j, (q, c, y, m, t) in enumerate(zip(*cols, strict=True)):
            q, y, m, t = int(q), int(y), int(m), float(t)
            check(q >= -1 and m in (-1, 0, 1) and y in (-1, 0, 1))
            check(math.isfinite(t) and t.is_integer() and abs(t) < 2**53)
            stamps.append(int(t))
            if q < 0:
                padded = True
                check(y == -1 and c == "-1")
                continue
            check(not padded and y in (0, 1) and
                  all(int(v) >= 0 for v in c.split("_")))
            eligible = j > 0 and m == 1 and t >= cutoff
            entries.append((int(t), eligible, y, m))
        lines.append((learner, entries))
    check(len(lines) > 0)
    lengths = np.asarray(lengths, dtype=np.int64)
    starts = np.cumsum(lengths) - lengths
    return lines, (lengths, starts, np.asarray(stamps, dtype=np.int64), cutoff)


def classify(lines, divisor=1):
    """A block is a contiguous run within a learner, including row edges."""
    check(divisor in (1, 1000))
    counts = Counter()
    learners = {}
    keys, owners, flags = [], [], []
    step = None
    for i, (learner, entries) in enumerate(lines):
        state = learners.setdefault(learner, [None, False, {}, -1, 0, False])
        previous, selected, last, missing, offset, crosses = state
        prior_row = {stamp // divisor: last.get(stamp // divisor, -1)
                     for stamp, *_ in entries[:WINDOW] if stamp >= 0}
        local = {}
        row_selected = False
        row_missing = False
        row_previous = None
        for pos, (stamp, eligible, label, mask) in enumerate(entries):
            idx = offset + pos
            known = stamp >= 0
            time = stamp // divisor if known else None
            counts["events"] += 1
            counts["missing_time"] += int(not known)
            counts["subsecond"] += int(known and stamp % 1000 != 0)
            counts["off_minute"] += int(known and stamp % 60000 != 0)
            counts["row_starts"] += int(pos == 0)
            counts["unselected"] += int(mask != 1)
            if known and previous is not None:
                delta = time - previous
                counts["decreases"] += int(delta < 0)
                counts["within_decreases"] += int(pos > 0 and delta < 0)
                if delta > 0:
                    step = delta if step is None else min(delta, step)
                counts["adjacent"] += 1
                counts["adjacent_equal"] += int(delta == 0)
                if pos > 0:
                    counts["row_pairs"] += 1
                    counts["row_pairs_equal"] += int(delta == 0)
            new = not known or previous != time
            if new:
                selected = False
                crosses = False
            elif pos == 0:
                crosses = True
                counts["tied_edges"] += 1
            if new or pos == 0:
                row_selected = False
            if eligible:
                check(known and pos > 0)
                first = not selected
                start = new and previous is not None
                exposed = time in local
                no = not exposed and not row_missing
                prior = last.get(time, -1)
                lo = max(0, idx - WINDOW)
                query = prior >= lo
                query_no = not query and missing < lo
                combined = exposed or query
                combined_no = no and query_no
                entry_lo = max(0, offset - WINDOW)
                reachable = prior >= entry_lo
                reachable_no = not reachable and missing < entry_lo
                counts["prior_unknown"] += int(missing >= 0)
                counts["block_start_unknown"] += int(previous is None)
                counts["history_unknown"] += int(not (no or exposed))
                counts["row_history_missing"] += int(row_missing)
                counts["first_exposed"] += int(first and exposed)
                counts["first_prior"] += int(first and prior >= 0)
                counts["first_query"] += int(first and query)
                counts["first_reachable"] += int(first and reachable)
                counts["same_any_row"] += int(prior >= 0)
                counts["previous_equal"] += int(time == row_previous)
                counts["earlier_row_only"] += int(prior >= 0 and not exposed)
                counts["query_only"] += int(query and not exposed)
                counts["reachable_only"] += int(reachable and not combined)
                counts["query_from_previous"] += int(prior_row.get(time, -1) >= lo)
                counts["across_edge"] += int(crosses)
                counts["exposed_unselected"] += int(exposed and local[time][0])
                counts["exposed_row_start"] += int(exposed and local[time][1])
                counts["no_prior_score_same_row"] += int(exposed and not local[time][2])
                keys.append((i, pos, label))
                owners.append(learner)
                flags.append((True, first, start, no, exposed, not row_selected,
                              query_no, query, combined_no, combined, reachable_no, reachable))
                selected = row_selected = True
            if known:
                bits = local.setdefault(time, [False, False, False])
                bits[0] |= mask != 1
                bits[1] |= pos == 0
                bits[2] |= eligible
                last[time] = idx
            else:
                row_missing = True
                missing = idx
            previous = row_previous = time
        state[:] = previous, selected, last, missing, offset + len(entries), crosses
    check(len(keys) > 0)
    k = np.asarray(keys, dtype=np.int64)
    codes = np.unique(np.asarray(owners), return_inverse=True)[1].ravel()
    flags = np.asarray(flags, dtype=bool)
    groups = {name: flags[:, j] for j, name in enumerate(GROUPS)}
    counts["min_positive_step"] = step
    counts["learners"] = len(learners)
    counts["rows"] = len(lines)
    return k, codes, groups, counts


def project(a, coordinate, k):
    lengths, starts, stamps, cutoff = coordinate
    check(a.ndim == 2 and a.shape[0] == 4 and a.dtype.kind in "fiu")
    for v in a[:2]:
        check(np.isfinite(v).all() and (v >= 0).all() and
              (v <= max(len(lengths), 200)).all() and (v == np.floor(v)).all())
    r, p = a[:2].astype(np.int64)
    check((r < len(lengths)).all() and (p < lengths[r]).all())
    keep = stamps[starts[r] + p] >= cutoff
    order = np.flatnonzero(keep)
    order = order[np.argsort(r[keep] * 1000 + p[keep], kind="stable")]
    check(np.array_equal(r[order], k[:, 0]) and np.array_equal(p[order], k[:, 1])
          and np.array_equal(a[3, order], k[:, 2]))
    score = a[2, order].astype(np.float64)
    check(np.isfinite(score).all() and ((0 <= score) & (score <= 1)).all())
    return score


def points(labels, scores):
    """Average-rank AUC in points, with half credit for ties."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="stable")
    s = scores[order]
    boundaries = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)]
    twice_rank = np.repeat(boundaries[1:] + boundaries[:-1] + 1, np.diff(boundaries))
    rank_sum = int(twice_rank[labels[order] == 1].sum())
    twice_area = rank_sum - positives * (positives + 1)
    return 100 * (twice_area / (2 * positives * negatives))


def describe(k, codes, groups):
    stats = {}
    for name, take in groups.items():
        n = int(take.sum())
        pos = int(k[take, 2].sum())
        stats[name] = dict(n=n, positive=pos, negative=n-pos,
                           learners=len(np.unique(codes[take])), fraction=n/len(k))
    return stats


def evaluate(labels, score, groups):
    return {name: points(labels[keep], score[keep]) for name, keep in groups.items()}


def means(folds):
    check(len(folds) == 5)
    return {name: (None if folds[0][name] is None else
                   float(np.mean([z[name] for z in folds]))) for name in GROUPS}


def paired(values):
    """The first two score columns are the tree and its ablation."""
    check(len(values) >= 3)
    fixed = max(range(2, len(values)), key=lambda j: values[j]["all"])
    out = {}
    for name in GROUPS:
        a = [v[name] for v in values]
        best = None if a[0] is None else max(range(2, len(a)), key=a.__getitem__)
        out[name] = dict(tree=a[0], ablation=a[1], opponents=a[2:],
                         fixed_index=fixed-2, best_index=None if best is None else best-2,
                         fixed_gap=None if best is None else a[0]-a[fixed],
                         ablation_gap=None if best is None else a[0]-a[1],
                         best_gap=None if best is None else a[0]-a[best])
    return out


def self_test():
    text = ('uid,questions,concepts,responses,selectmasks,timestamps\n'
            '1,"0,1,2,3","0,1,2,3","0,1,0,1","1,1,0,1","900,1000,2000,2000"\n'
            '2,"0,1,2","0,1,2","0,1,0","1,1,1","1000,1000,1001"\n'
            '1,"0,1,2,3,-1","0,1,2,3,-1","0,1,0,1,-1","1,1,1,1,-1","2000,2000,3000,2000,-1"\n'
            '3,"0,1","0,1","0,1","0,1","-1,3100"\n')
    lines, coordinate = read_rows(io.StringIO(text), 1000)
    k, codes, g, c = classify(lines)
    check(k[:, :2].tolist() == [[0, 1], [0, 3], [1, 1], [1, 2],
                               [2, 1], [2, 2], [2, 3], [3, 1]])
    check(np.flatnonzero(g["first"]).tolist() == [0, 1, 2, 3, 5, 6, 7])
    check(np.flatnonzero(g["start"]).tolist() == [0, 3, 5, 6])
    check(np.flatnonzero(g["exposed"]).tolist() == [1, 2, 4, 6])
    check(np.flatnonzero(g["none"]).tolist() == [0, 3, 5])
    check(c["tied_edges"] == 1 and c["first_exposed"] == 3)
    check(c["history_unknown"] == 1 and c["decreases"] == 1)
    check(c["query_from_previous"] == 2 and c["previous_equal"] == 3)
    check(c["exposed_unselected"] == 1 and c["exposed_row_start"] == 3)
    check(describe(k, codes, g)["all"]["learners"] == 3)
    ks, _, gs, _ = classify(lines, 1000)
    check(np.array_equal(ks, k) and gs["exposed"][3] and not gs["first"][3])
    # A matching previous-row answer can leave the direct window but still
    # be available at the query that informed the row's initial state.
    old = [(4, [(100, False, 1, 0)]),
           (4, [(200 + i, False, 0, 0) for i in range(WINDOW)] +
            [(100, True, 1, 1)])]
    _, _, w, _ = classify(old)
    check(w["reachable_yes"][0] and w["query_no"][0] and w["none"][0])
    old[1][1].pop(0)
    _, _, w, _ = classify(old)
    check(w["query_yes"][0] and w["none"][0])
    labels = k[:, 2]
    a = np.vstack((k[:, 0], k[:, 1], labels * 0.6 + 0.2, labels))[:, ::-1].copy()
    score = project(a, coordinate, k)
    v = evaluate(labels, score, g)
    check(v["all"] == 100 and points(labels, -score) == 0)
    check(points(labels, score * 0) == 50 and points(labels[:1], score[:1]) is None)
    check(points(np.array([1, 0, 0]), np.array([2, 2, 1])) == 75)
    check(paired([means([v]*5)]*3)["all"]["ablation_gap"] == 0)
    for row, col, bad in [(0, 0, -1), (1, 1, 1.5), (2, 2, math.nan), (3, 0, 0)]:
        damaged = a.copy()
        damaged[row, col] = bad
        try:
            project(damaged, coordinate, k)
        except ValueError:
            continue
        raise AssertionError("Corruption accepted")
    for damaged in (a[:, 1:], np.column_stack((a, a[:, 0])), a[:, [0]*len(k)]):
        try:
            project(damaged, coordinate, k)
        except ValueError:
            continue
        raise AssertionError("Key error accepted")
    print("Synthetic history, fold, tie and rejection checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--source", type=Path)
    p.add_argument("--cutoff-info", type=Path)
    p.add_argument("--tree", nargs=5, type=Path)
    p.add_argument("--ablation", nargs=5, type=Path)
    p.add_argument("--opponent", action="append", nargs=5, type=Path)
    p.add_argument("--seconds", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not all((a.source, a.cutoff_info, a.tree, a.ablation, a.opponent)):
        p.error("Supply all inputs or use --self-test")
    cutoff = float(json.loads(a.cutoff_info.read_bytes())["T"])
    with a.source.open(encoding="utf-8-sig", newline="") as f:
        rows, coord = read_rows(f, cutoff)
    k, codes, groups, counts = classify(rows, 1000 if a.seconds else 1)
    values = []
    for model in [a.tree, a.ablation, *a.opponent]:
        folds = []
        for path in model:
            score = project(np.load(path, allow_pickle=False), coord, k)
            folds.append(evaluate(k[:, 2], score, groups))
        values.append(means(folds))
    print(json.dumps(dict(clock="second" if a.seconds else "exact", counts=counts,
                          support=describe(k, codes, groups), comparisons=paired(values)),
                     allow_nan=False))


if __name__ == "__main__":
    main()
