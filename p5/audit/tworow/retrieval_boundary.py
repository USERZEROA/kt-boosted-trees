"""Offline post hoc regression for a target-conditioned retrieval boundary.

Run with --self-test. Requires Python, NumPy and CPU PyTorch. All inputs are
synthetic. The current-row gate models the described selection rule. Both
arms share the same training index. This is a diagnostic, not an estimator.
"""
import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as functional


WINDOW, WIDTH, SLOTS = 50, 128, 10
ITEMS, CONCEPTS, SEED = 8, 8, 2026
CLOCK = 1000
GROUPS = ("earlier", "prefix", "current", "stable")


@dataclass(frozen=True)
class Event:
    item: int
    concepts: tuple
    response: int
    start: int
    end: object


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    rows: tuple
    target: tuple
    pool: str = "competition"


def a(start=10, end=CLOCK + 1):
    return Event(1, (1, 4), 1, start, end)


def b(start=200):
    return Event(2, (2,), 0, start, start + 1)


def target():
    return Event(3, (3,), 1, CLOCK, CLOCK)


def chain(count, start=200):
    return tuple(b(start + 2 * i) for i in range(count))


def make(name, group, previous, current, pool="competition"):
    # Positions retain their original keys when an earlier event is removed.
    key = len(previous), len(current)
    row = tuple(current) + (target(), b(CLOCK + 5), None)
    return Case(name, group, tuple(previous) + ((1, row),), key, pool)


def cases():
    past = ((1, (a(), None)),)
    visible = ((1, (a(end=15),)),)
    return (
        make("open", "earlier", past, (b(),)),
        make("unknown", "earlier", ((1, (a(end=None),)),), (b(),), "pair"),
        make("sole", "earlier", past, (b(),), "sole"),
        make("deep", "earlier", past + ((2, (a(25),)), (1, (b(50),))), (b(),)),
        make("overlap", "earlier", ((1, (a(200),)),), (b(),)),
        make("edge", "earlier", past, chain(WINDOW - 1)),
        make("refill", "earlier", ((1, (b(4), a())),), chain(WINDOW - 1)),
        make("beyond", "prefix", past, chain(WINDOW)),
        make("further", "prefix", past, chain(WINDOW + 1)),
        make("local", "current", visible, (a(100), b())),
        make("both", "current", past, (a(100), b())),
        make("tie", "current", visible, (b(), a(CLOCK, CLOCK))),
        make("clear", "stable", visible, (b(),)),
        make("expired", "stable", ((1, (a(),) + chain(WINDOW, 20)),), (b(),)),
    )


def visible(event, time, inclusive=True):
    if event.start >= time or event.end is None:
        return False
    return event.end <= time if inclusive else event.end < time


def before(case):
    r, p = case.target
    uid, row = case.rows[r]
    for i, (who, events) in enumerate(case.rows):
        if who == uid and i <= r:
            for j, event in enumerate(events):
                if event is not None and (i, j) < (r, p):
                    yield (i, j), event


def at(case, key):
    return case.rows[key[0]][1][key[1]]


def plan(case, inclusive=True):
    """Return the row-change flag, consumed keys and two history mappings."""
    time = at(case, case.target).start
    row = case.target[0]
    prior = list(before(case))
    local = [k for k, e in prior if k[0] == row]
    kept = [k for k, e in prior if k[0] == row and visible(e, time, inclusive)]
    if not kept:
        return None
    steps = tuple(kept + [case.target])
    raw, clean = {}, {}
    for step in steps:
        raw[step] = tuple(k for k, e in prior if k < step)[-WINDOW:]
        clean[step] = tuple(k for k, e in prior if k < step and
                            visible(e, time, inclusive))[-WINDOW:]
    return local != kept, steps, raw, clean


def backwards(case):
    """Independent oracle: walk back through the original, possibly padded rows."""
    r, p = case.target
    who, row = case.rows[r]
    t = row[p].start
    oracle = {}
    for j in range(p, -1, -1):
        x = row[j]
        if j != p and (x is None or x.end is None or x.start >= t or x.end > t):
            continue
        found = []
        for h in range(r, -1, -1):
            user, cells = case.rows[h]
            if user != who:
                continue
            stop = j if h == r else len(cells)
            for k in range(stop - 1, -1, -1):
                y = cells[k]
                if y is not None and y.start < t and y.end is not None and y.end <= t:
                    found.append((h, k))
                if len(found) == WINDOW:
                    break
            if len(found) == WINDOW:
                break
        oracle[(r, j)] = tuple(reversed(found))
    return oracle if len(oracle) > 1 else None


def training(pool):
    # Distinct training interactions may have identical histories.
    patterns = [(a(), b()), (b(),)] + [(a(), b(), b())] * (SLOTS - 1)
    size = {"competition": SLOTS + 1, "pair": 2, "sole": 1}[pool]
    rows = []
    for i, history in enumerate(patterns[:size]):
        events = tuple(replace(e, start=j, end=j) for j, e in enumerate(history))
        rows.append((10 + i, events + (replace(target(), start=5, end=5),)))
    # An exactly simultaneous training interaction is never eligible.
    rows.append((40, (replace(a(), start=0, end=0), target())))
    # A different item with the same first concept exercises backfill on a
    # separate query, without creating an extra match for the focal item.
    rows.append((41, (Event(4, (2, 6), 1, 1, 1),)))
    return tuple(rows)


def classify(left, right):
    if left == right:
        return "same"
    return "order" if set(left) == set(right) else "set"


def require(condition, why):
    if not condition:
        raise AssertionError(why)


class TinyIndex:
    """Small CPU implementation for a single candidate block, without a cache."""

    def __init__(self, rows):
        self.docs = []
        counts = np.zeros(ITEMS + CONCEPTS + 2)
        seen = {}
        for uid, row in rows:
            own = seen.setdefault(uid, [])
            for e in row:
                if e is not None:
                    self.docs.append((uid, e, tuple(own[-WINDOW:])))
                    np.add.at(counts, self.tokens(e), 1)
                    own.append(e)
        require(0 < len(self.docs) < 65536, "single synthetic block required")
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        projection = torch.randn(len(counts), WIDTH, generator=generator) / WIDTH ** 0.5
        weights = torch.tensor(np.log1p(len(self.docs) / (1 + counts)), dtype=torch.float32)
        self.embedding = projection * weights[:, None]
        self.vectors = torch.stack([self.vector(history) for _, _, history in self.docs])

    @staticmethod
    def tokens(e):
        return [e.item] + [ITEMS + c for c in e.concepts] + [ITEMS + CONCEPTS + e.response]

    def vector(self, events):
        total = torch.zeros(WIDTH, dtype=torch.float64)
        for e in events:
            indices = self.tokens(e)
            token = self.embedding[indices[0]] + self.embedding[indices[1:-1]].sum(0)
            total += (token + self.embedding[indices[-1]]).double()
        return functional.normalize(total.float(), dim=0).half()

    def lookup(self, uid, event, history):
        query = self.vector(history)

        def bucket(same_item):
            indices = [i for i, (_, d, _) in enumerate(self.docs)
                       if (d.item == event.item if same_item
                           else d.concepts[0] == event.concepts[0])]
            if not indices:
                return ()
            scores = (query[None, :] @ self.vectors[indices].T).float()[0]
            for j, i in enumerate(indices):
                owner, d, _ = self.docs[i]
                if (owner == uid or d.start >= event.start or
                        (not same_item and d.item == event.item)):
                    scores[j] = -1e9
            # Use the same two top-k operations for tied scores in one block.
            values, offsets = scores.topk(min(SLOTS, len(indices)))
            merged = torch.cat((torch.full((SLOTS,), -1e9), values))
            vals, slots = merged.topk(SLOTS)
            return tuple(indices[int(offsets[int(k) - SLOTS])] + 1
                         for k, v in zip(slots, vals) if float(v) > -1e8)

        docs = bucket(True)
        if len(docs) < SLOTS:
            docs = (docs + bucket(False))[:SLOTS]
        require(len(set(docs)) == len(docs), "duplicate interaction")
        return docs


def compare_scores(keys, left, right):
    """Check completeness first. Use integer score levels and exact pair credits."""
    def checked(rows):
        data = dict(rows)
        if len(data) != len(rows) or set(data) != set(keys):
            raise ValueError("different keys or multiplicities")
        return data

    x, y = checked(left), checked(right)
    pairs = [(i, j) for i in keys for j in keys if keys[i] == 1 and keys[j] == 0]
    if not pairs or set(keys.values()) != {0, 1}:
        raise ValueError("both binary classes required")

    def relation(scores):
        return [(scores[i] > scores[j]) - (scores[i] < scores[j]) for i, j in pairs]

    old, new = relation(x), relation(y)
    return (sum(x[i] != y[i] for i in keys),
            sum(i != j for i, j in zip(old, new)),
            Fraction(sum(new) - sum(old), 2 * len(pairs)))


def controls():
    past = ((1, (a(end=12),)),)
    tied = make("all_equal", "", ((1, (a(CLOCK, CLOCK),)),), (a(CLOCK, CLOCK),))
    empty = make("empty", "", past, ())
    unknown = make("no_end", "", past, (a(end=None),))
    for case in (tied, empty, unknown):
        require(plan(case) is None and backwards(case) is None, case.name)
    end = make("end_equality", "", ((1, (a(end=CLOCK),)),), (b(),))
    for inclusive, changed in ((True, False), (False, True)):
        flag, steps, raw, clean = plan(end, inclusive)
        require(not flag and (raw != clean) == changed, "completion convention")
    index = TinyIndex(training("pair"))
    chosen = index.lookup(1, b(), ())
    require(chosen and index.docs[chosen[-1]-1][1].item == 4, "component fill")
    require(all(index.docs[i-1][1].item == 2 for i in chosen[:-1]), "item priority")
    require(not index.lookup(1, Event(7, (6,), 1, 12, 13), ()), "first concept only")
    for who in (1, 10):
        peers = index.lookup(who, target(), (b(),))
        require(peers and all(index.docs[j-1][0] not in (who, 40)
                              for j in peers), "owner or time boundary")
    labels = dict(enumerate([1, 1, 0, 0]))
    levels = list(enumerate([4, 1, 3, 2]))
    for new, expected in (
            ([4, 1, 3, 2], (0, 0, 0)),
            ([8, 2, 6, 4], (4, 0, 0)),
            ([1, 4, 3, 2], (2, 4, 0)),
            ([3, 1, 3, 2], (1, 1, Fraction(-1, 8))),
            ([4, 5, 3, 2], (1, 2, Fraction(1, 2)))):
        require(compare_scores(labels, levels, list(enumerate(new))) == expected,
                "separate value, pair and area diagnostics")
    for bad in (levels[1:], levels + levels[:1], levels[1:] + [(4, 1)]):
        try:
            compare_scores(labels, levels, bad)
        except ValueError:
            continue
        raise AssertionError("incomplete or duplicate keys accepted")
    return {"excluded": 3, "completion_rules": 2, "ordinal_contrasts": 5,
            "rejected_key_layouts": 3}


def perturb(case):
    """Change the target and later responses without changing any earlier row."""
    r, p = case.target
    uid, row = case.rows[r]
    modified = tuple(replace(e, response=1-e.response) if i >= p and e is not None else e
                     for i, e in enumerate(row))
    return replace(case, rows=case.rows[:r] + ((uid, modified),))


def evaluate(case, native=None):
    selected, steps, raw, clean = plan(case)
    expected = backwards(case)
    require(clean == expected and tuple(reversed(expected)) == steps, case.name)
    require(plan(perturb(case)) == (selected, steps, raw, clean), "future sensitivity")
    key = case.target
    uid = case.rows[key[0]][0]
    index = TinyIndex(training(case.pool))

    def retrieve(windows):
        return {k: index.lookup(uid, at(case, k), [at(case, j) for j in windows[k]])
                for k in steps}

    baseline = retrieve(raw)
    reference = retrieve(expected)
    reports = {}
    for arm, flag in (("row", selected), ("all", True)):
        used = clean if flag else raw
        rebuilt = retrieve(used) if flag else baseline
        require(set(rebuilt) == set(expected), "incomplete positions")
        reports[arm] = {"selected": int(flag),
                        "target_miss": int(used[key] != expected[key]),
                        "path_miss": int(used != expected),
                        "target_peers": classify(rebuilt[key], reference[key]),
                        "path_peers": int(rebuilt != reference)}
    if native is not None:
        native(case, steps, baseline, reference)
    return {"case": case.name, "group": case.group, "steps": len(steps),
            "direct": int(raw[key] != expected[key]), "path": int(raw != expected),
            "raw_peers": classify(baseline[key], reference[key]),
            "raw_path_peers": int(baseline != reference), **reports}


def summarize(records):
    summary = []
    for group in GROUPS + ("total",):
        block = [r for r in records if group == "total" or r["group"] == group]
        item = {"group": group, "n": len(block)}
        for k in ("direct", "path", "steps", "raw_path_peers"):
            item[k] = sum(r[k] for r in block)
        for arm in ("raw", "row", "all"):
            values = Counter(r["raw_peers"] if arm == "raw" else r[arm]["target_peers"]
                             for r in block)
            item[arm] = {k: values[k] for k in ("set", "order", "same")}
            if arm != "raw":
                for k in ("selected", "target_miss", "path_miss", "path_peers"):
                    item[arm][k] = sum(r[arm][k] for r in block)
        summary.append(item)
    return summary


def self_test(native=None):
    torch.set_num_threads(1)
    gates = controls()
    records = [evaluate(case, native) for case in cases()]
    require(len(set(r["case"] for r in records)) == len(records) == 14, "case count")
    for r in records:
        group = r["group"]
        direct = group in ("earlier", "current")
        path = group != "stable"
        require((r["direct"], r["path"]) == (direct, path), "window classification")
        require(r["row"]["selected"] == (group == "current"), "row gate")
        require(r["row"]["target_miss"] == (group == "earlier"), "target coverage")
        require(r["row"]["path_miss"] == (group in ("earlier", "prefix")), "path coverage")
        require(r["all"] == dict(selected=1, target_miss=0, path_miss=0,
                                 target_peers="same", path_peers=0), "full rebuild")
        if not direct:
            require(r["raw_peers"] == "same", "unchanged target input")
    open_case, unknown, sole, deep, overlap, edge, refill, beyond, further = cases()[:9]
    for case in (open_case, unknown, sole, deep, overlap, edge, refill, beyond, further):
        flag, steps, raw, clean = plan(case)
        keys = {k for k, x in before(case) if k[0] != case.target[0] and
                not visible(x, CLOCK)}
        hidden = (0, 1) if case == refill else (0, 0)
        require(not flag and keys == {hidden}, "only one earlier interaction removed")
    _, _, raw, clean = plan(refill)
    require(len(clean[refill.target]) == WINDOW and clean[refill.target][0] == (0, 0)
            and raw[refill.target][0] == (0, 1), "filter before truncation")
    for case in (beyond, further):
        _, steps, raw, clean = plan(case)
        require(raw[steps[0]] != clean[steps[0]] and raw[steps[-1]] == clean[steps[-1]],
                "unscored first position")
    require([r["raw_peers"] for r in records[:3]] == ["set", "order", "same"],
            "membership, permutation and stability controls")
    return {"design": dict(window=WINDOW, width=WIDTH, slots=SLOTS),
            "controls": gates, "groups": summarize(records), "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(self_test(), sort_keys=True, separators=(",", ":")))
