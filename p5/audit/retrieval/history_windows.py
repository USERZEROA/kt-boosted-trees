"""Aggregate audit of row boundaries in a learner's ordered interaction file.

Python and NumPy only. Run with --self-test to use synthetic arrays.
For authorised data call boundaries(owner, length, width) on *rows*, then
opportunities() on event vectors. The flattened event order is the returned
row order, then nonpadding position. No event identifiers are written.
Requests must concern held-out learners whose candidate documents all
precede them in time. The caller must check both conditions.
"""
import argparse
import json
import numpy as np


def require(condition):
    if not condition:
        raise ValueError("input or consistency check failed")


def boundaries(owner, length, width):
    """Keep first-seen learner order, then the original row order per learner."""
    u, n = np.asarray(owner), np.asarray(length)
    require(u.ndim == 1 and u.shape == n.shape and u.size and width > 0)
    require(n.dtype.kind in "iu" and np.all(n > 0))
    _, start, inverse = np.unique(u, return_index=True, return_inverse=True)
    order = np.argsort(start[inverse], kind="stable")
    count = n[order].astype(np.int64)
    first = np.cumsum(count) - count
    changed = np.r_[True, u[order][1:] != u[order][:-1]]
    base = np.maximum.accumulate(np.where(changed, first, 0))
    row = np.repeat(order, count)
    pos = np.arange(len(row)) - np.repeat(first, count)
    preceding = np.repeat(first - base, count)
    borrowed = np.minimum(preceding, np.maximum(width - pos, 0))
    return dict(order=order, row=row, pos=pos, later=preceding > 0,
                earlier_count=borrowed, direct=borrowed > 0)


def frequencies(source, requested):
    keys, totals = np.unique(source, return_counts=True)
    i = np.searchsorted(keys, requested)
    return np.where(keys[np.minimum(i, len(keys) - 1)] == requested,
                    totals[np.minimum(i, len(keys) - 1)], 0) if len(keys) else np.zeros(
                        len(requested), dtype=np.int64)


def opportunities(item, concept, cross, q, c, capacity):
    """Count eligible records in item-first, concept-fill retrieval.

    A fill bucket excludes records of the focal item, even when its first
    concept varies. Pair counts include masked slots in the fill matrix.
    """
    item, concept, cross, q, c = [np.asarray(v) for v in (item, concept, cross, q, c)]
    require(item.shape == concept.shape == cross.shape and q.shape == c.shape)
    require(item.ndim == q.ndim == 1 and capacity > 0 and cross.dtype.kind == "b")
    require(min(item.min(), concept.min(), q.min(), c.min()) >= 0)
    stride = int(max(concept.max(), c.max())) + 1
    require((int(max(item.max(), q.max())) + 1) * stride < 2**63)
    pair = item.astype(np.int64) * stride + concept
    target = q.astype(np.int64) * stride + c
    same = frequencies(item, q)
    need = same < capacity
    fill = frequencies(concept, c)
    eligible = same + need * (fill - frequencies(pair, target))
    earlier = frequencies(item[cross], q) + need * (
        frequencies(concept[cross], c) - frequencies(pair[cross], target))
    require(np.all((earlier >= 0) & (earlier <= eligible)))
    return dict(available=eligible, crossing=earlier, pairs=same + need * fill,
                question=same, fill_needed=need)


def compare(original, altered):
    """Padding is zero. Nonzero identifiers refer to distinct documents."""
    a, b = np.asarray(original), np.asarray(altered)
    require(a.shape == b.shape and a.ndim == 2 and a.dtype.kind in "iu" and b.dtype.kind in "iu")
    require(np.array_equal(a > 0, b > 0) and np.all(a >= 0) and np.all(b >= 0))
    for matrix in (a, b):
        v = np.sort(matrix, axis=1)
        require(not np.any((v[:, :-1] == v[:, 1:]) & (v[:, 1:] != 0)))
    slots = np.sum(a != b, axis=1)
    changed = (np.sort(a, axis=1) != np.sort(b, axis=1)).any(axis=1)
    lost = np.zeros(len(a), dtype=np.int64)
    for i in range(a.shape[1]):
        lost += (a[:, i] > 0) & ~(b == a[:, i, None]).any(axis=1)
    require(np.array_equal(lost > 0, changed))
    return dict(ordered=slots > 0, membership=changed,
                order_only=(slots > 0) & ~changed, same=slots == 0,
                displaced=lost, slots=slots)


def self_test():
    # Interleaved file order, more than one earlier short row, exact end.
    b = boundaries([7, 3, 7, 7, 3], [2, 1, 1, 5, 2], 3)
    require(b["order"].tolist() == [0, 2, 3, 1, 4])
    require(b["earlier_count"].tolist() == [0, 0, 2, 3, 2, 1, 0, 0, 0, 1, 1])
    rng = np.random.default_rng(381)
    for _ in range(32):
        u = rng.integers(0, 6, size=16)
        n = rng.integers(1, 9, size=len(u))
        width = int(rng.integers(1, 12))
        x = boundaries(u, n, width)
        canonical = [(i, j) for k in dict.fromkeys(u) for i in np.flatnonzero(u == k)
                     for j in range(n[i])]
        require(canonical == list(zip(x["row"], x["pos"])))
        for z, (i, j) in enumerate(canonical):
            tail = [(r, t) for r, t in canonical[:z] if u[r] == u[i]][-width:]
            require(x["earlier_count"][z] == sum(r != i for r, _ in tail))
        q, c = rng.integers(0, 8, size=(2, 32))
        e = rng.integers(0, 2, size=len(q)).astype(bool)
        a, d = rng.integers(0, 10, size=(2, 25))
        result = opportunities(q, c, e, a, d, 4)
        for i in range(len(a)):
            own = q == a[i]
            fill = (c == d[i]) & (own.sum() < 4)
            require(result["pairs"][i] == own.sum() + fill.sum())
            require(result["available"][i] == (own | fill).sum())
            require(result["crossing"][i] == ((own | fill) & e).sum())
    t = compare([[1, 2], [1, 2], [5, 0], [0, 0]], [[2, 1], [3, 4], [5, 0], [0, 0]])
    require(t["order_only"].tolist() == [True, False, False, False])
    require(t["displaced"].tolist() == [0, 2, 0, 0])
    try:
        compare([[1, 1]], [[1, 2]])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate document accepted")
    return dict(synthetic=True, windows=True, coverage=True, differences=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(self_test()))
