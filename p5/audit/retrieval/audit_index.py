"""An independent, aggregate-only check of projected peer retrieval.

Use "python audit_index.py --self-test" with Python, NumPy and CPU PyTorch.
For one authorised fold call audit(fitting, heldout, **settings) in memory.
Each mapping contains owner and length by row, plus item, skill, response
and time in row-by-position arrays. Skill has an extra final axis with -1
padding. Set heldout["score"] to the exact boolean event mask, excluding
row starts and padding. Preserve file order. Pass only the fitting rows
as fitting. Every fitting event must be strictly earlier than the earliest
scored event. Owners must be disjoint. This function returns counts only.

The implementation recomputes a projection and two exclusive histories.
Specify the dimensions, seed, retrieval capacity, window width and bucket
block sizes explicitly. Device arithmetic, prefix accumulation and tied
scores can affect exact lists across implementations.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves this folder out
from history_windows import boundaries, opportunities, compare, require
from history_windows import self_test as test_windows
from peer_replay import projection, history, reference_rank, search
from peer_replay import self_test as test_replay


def indexed(raw, width, heldout):
    u, n = np.asarray(raw["owner"]), np.asarray(raw["length"])
    x = boundaries(u, n, width)
    row, pos = x["row"], x["pos"]
    x["owner"] = u[row]
    shape = raw["item"].shape
    require(len(shape) == 2 and shape[0] == len(u) and n.max() <= shape[1])
    for name in ("item", "skill", "response", "time"):
        a = np.asarray(raw[name])
        require(a.shape[:2] == shape and a.ndim == 2 + (name == "skill"))
        x[name] = a[row, pos]
    require(np.isfinite(x["time"]).all() and np.isin(x["response"], [0, 1]).all())
    require(all(x[n].dtype.kind in "iu" for n in ("item", "skill", "response")))
    require(x["skill"][:, 0].min() >= 0)
    if heldout:
        mask = np.asarray(raw["score"])
        require(mask.shape == shape and mask.dtype.kind == "b")
        require(mask.any() and not mask[:, 0].any() and mask.sum() == mask[row, pos].sum())
        x["targets"] = np.flatnonzero(mask[row, pos])
    return x


def audit(fitting, heldout, *, items, skills, dim, seed, width, capacity, block, step):
    require(min(items, skills, dim, width, capacity, block, step) > 0)
    d, t = indexed(fitting, width, False), indexed(heldout, width, True)
    ix = t["targets"]
    require(not np.intersect1d(d["owner"], t["owner"]).size)
    require(d["time"].max() < t["time"][ix].min())
    for a in (d, t):
        require(a["item"].min() >= 0 and a["item"].max() < items)
        require(a["skill"].min() >= -1 and a["skill"].max() < skills)
    w = projection(d["item"], d["skill"], d["response"], items, skills, dim, seed)

    def vectors(x, r):
        return history(x["item"], x["skill"], r, x["pos"], x["owner"], width, (w, items),
                       batch=max(width + 1, 8192))[:2]

    old, reset = vectors(d, d["response"])
    full, local = vectors(t, t["response"])

    def lookup(index, query, targets):
        rank = reference_rank(index, query[targets], d["item"], capacity, block, step)
        return search(d["item"], d["skill"][:, 0], t["item"][targets],
                      t["skill"][targets, 0], capacity, rank)

    result = {}

    def count(name, mask):
        result[name] = int(mask.sum())
        result[name + "_owners"] = int(np.unique(t["owner"][ix][mask]).size)

    x = opportunities(d["item"], d["skill"][:, 0], d["direct"],
                      t["item"][ix], t["skill"][ix, 0], capacity)
    ref = lookup(old, full, ix)
    require(np.array_equal((ref > 0).sum(1), np.minimum(capacity, x["available"])))
    count("scored", np.ones(len(ix), dtype=bool))
    count("later_row", t["later"][ix])
    count("query_crosses", t["direct"][ix])
    count("available_crossing", x["crossing"] > 0)
    selected = np.r_[False, d["direct"]][ref].any(1)
    count("selected_crossing", selected)
    count("either", selected | t["direct"][ix])
    for label, index, query in (("query", old, local), ("index", reset, full),
                                 ("both", reset, local)):
        m = compare(ref, lookup(index, query, ix))
        for typ in ("ordered", "membership", "order_only", "same"):
            count(label + "_" + typ, m[typ])
        result[label + "_displaced"] = int(m["displaced"].sum())
    _, first = np.unique(t["owner"][ix], return_index=True)
    chosen = ix[np.sort(first)]
    base = lookup(old, full, chosen)
    suffix, previous = [np.zeros(len(t["owner"]), dtype=bool) for _ in range(2)]
    ends = np.r_[np.flatnonzero(np.diff(t["owner"]) != 0) + 1, len(t["owner"])]
    for i in chosen:
        suffix[i:ends[np.searchsorted(ends, i, side="right")]] = True
        if t["later"][i]:
            e = i - t["pos"][i]
            previous[e-1-t["pos"][e-1]:e] = True
    result["controls"] = len(chosen)
    for label, mask in (("suffix", suffix), ("previous", previous)):
        r = t["response"].copy()
        r[mask] = 1 - r[mask]
        alt = lookup(old, vectors(t, r)[0], chosen)
        changed = compare(base, alt)
        for field in ("ordered", "membership"):
            result[label + "_" + field] = int(changed[field].sum())
    return result


def self_test():
    tests = [test_windows(), test_replay()]
    rng = np.random.default_rng(814)

    def build(start, n, t):
        qs = rng.integers(0, 7, (2 * n, 9))
        c = (qs % 3)[..., None]
        times = np.arange(qs.size).reshape(qs.shape) + t
        return dict(owner=np.repeat(np.arange(n) + start, 2), length=np.full(2 * n, 9),
                    item=qs, skill=c, time=times, response=rng.integers(0, 2, qs.shape),
                    score=np.broadcast_to(np.arange(9) > 0, qs.shape))

    d, x = build(0, 8, 0), build(21, 3, 1000)
    args = dict(items=7, skills=3, width=4, dim=19, seed=16, capacity=3, block=11, step=5)
    report = audit(d, x, **args)
    require(report["query_crosses"] == 9 and report["later_row"] == 24)
    require(report["suffix_ordered"] == 0 and report["both_membership"] > 0)
    for bad in (dict(x, owner=np.zeros(6, dtype=int)), dict(x, time=x["time"] - 1000),
                dict(x, score=np.ones_like(x["score"]))):
        try:
            audit(d, bad, **args)
        except ValueError:
            continue
        raise AssertionError("invalid data accepted")
    return dict(components=tests, integration=True, invalid_inputs_rejected=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true", required=True)
    cli.parse_args()
    print(json.dumps(self_test()))
