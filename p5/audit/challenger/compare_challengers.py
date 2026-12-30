"""Post hoc comparison of frozen, matched prediction pipelines.

Run --self-test with NumPy, or use --plan PLAN --root ROOT --output NEW_JSON.
The full run also needs pandas. Numba is optional and recommended for speed.
No files are downloaded. Use only inputs you are authorised to analyse.
--schema prints a plan skeleton. Replace every null file slot with a JSON
object containing "path" (relative to ROOT) and "sha256" (64 hex digits).
An optional "size" is checked in bytes. Supply the eight benchmarks in the
printed order. Use an unmodified test CSV (uid, responses and asof_time or
timestamps), the cut-off JSON (numeric T), and arrays saved with numpy.save
(rows: zero-based source row, zero-based position, probability, binary label).
Supply the two original default nominees in descending order. Each model
has five files in fold order. A suffix .t denotes validation-selected fits,
including the full logistic grid. Add a .t slot for each nominated model
outside the three standard upgrades. The unmarked tree is the original fit.
L+ is the logistic fit with transition features. AKT+ and simpleKT+ are the
full neural heads. Use the original primary split and single fit per fold.

Each benchmark needs an independently established "triples" digest: SHA-256
of little-endian signed int64 triples (row, position, label) in row-major
lexicographic order, without a header. Include only valid selected targets
with a valid preceding position in the same row, at or after T. The digest
guards against a common omission in all exports. The program refuses absent
or inconsistent input. It cannot certify how a supplied model was trained.
Results contain aggregate statistics only. Keep all input plans private.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

SITES = 'AS17 ALG05 AS09 NIPS34 EdNet AS12 BRI06 XES'.split()
BASE = 'AKT simpleKT sparseKT qDKT DKT SAKT DTransformer qdktb CoKT Best-LR+ IEKT'.split()
UPGRADE = ['AKT', 'simpleKT', 'Best-LR+']
NEW = ['L+', 'AKT+', 'simpleKT+']
PANELS = ['default', 'D08', 'strict', 'fixed-upgrade']
SETS = {'old': [], 'L': NEW[:1], 'N': NEW[1:], 'LN': NEW}
METHODS = ('F', 'T')
TREATMENTS = ('drop', 'adverse')
B = 2000
ALPHA = .05


def require(ok):
    if not ok:
        raise ValueError('Invalid or unmatched input')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def triple_hash(row, pos, label):
    a = np.column_stack((row, pos, label)).astype('<i8')
    return digest(a.tobytes(order='C'))


def spec(nominees):
    require(len(nominees) == len(set(nominees)) == 2 and set(nominees) <= set(BASE))
    d08 = [m + '.t' if m in nominees and m in UPGRADE else m for m in BASE]
    strict = [m + '.t' if m in nominees else m for m in BASE]
    return {'default': ('Tree', BASE), 'D08': ('Tree.t', d08),
            'strict': ('Tree.t', strict),
            'fixed-upgrade': ('Tree.t', BASE + [m + '.t' for m in UPGRADE])}


def needed(nominees):
    slots = ['Tree', *BASE, 'Tree.t', *(m + '.t' for m in UPGRADE)]
    return slots + [m + '.t' for m in nominees if m not in UPGRADE] + NEW


def schema():
    return [dict(benchmark=s, nominees=['first', 'second'], source=None, info=None,
                 triples=None, models={m: [None] * 5 for m in needed(UPGRADE[:2])}) for s in SITES]


def checked(root, file):
    name = Path(file['path'])
    require(not name.is_absolute() and '..' not in name.parts)
    path = root / name
    require(path.resolve() == path and path.is_file())
    data = path.read_bytes()
    require(digest(data) == file['sha256'] and file.get('size', len(data)) == len(data))
    return data


def source(data, cutoff, triples):
    import pandas as pd
    require(math.isfinite(cutoff) and len(triples) == 64)
    fields = {'uid', 'responses', 'asof_time', 'timestamps'}
    frame = pd.read_csv(io.BytesIO(data), usecols=lambda s: s in fields)
    require(not frame.uid.isna().any())
    clock = 'asof_time' if 'asof_time' in frame else 'timestamps'
    ids, learner = np.unique(frame.uid.to_numpy(), return_inverse=True)
    y = [np.array(s.split(','), dtype=np.int64) for s in frame.responses.astype(str)]
    times = [np.array(s.split(','), dtype=float) for s in frame[clock].astype(str)]
    sizes = np.array([len(v) for v in y])
    require(len(sizes) > 0 and (sizes > 0).all() and (sizes <= 200).all())
    require(np.array_equal(sizes, [len(v) for v in times]))
    stamp = np.concatenate(times)
    require(np.isfinite(stamp).all())
    return dict(stamp=stamp, response=np.concatenate(y), sizes=sizes,
                start=sizes.cumsum() - sizes, learner=learner, total=len(ids),
                cutoff=cutoff, triples=triples)


def align(a, ref):
    require(a.ndim == 2 and a.shape[0] >= 4 and a.dtype.kind in 'iuf')
    for v in a[:2]:
        require(np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all())
    require((a[0] < len(ref['sizes'])).all())
    r = a[0].astype(np.int64)
    require((a[1] < ref['sizes'][r]).all())
    p = a[1].astype(np.int64)
    addr = ref['start'][r] + p
    take = np.flatnonzero(ref['stamp'][addr] >= ref['cutoff'])
    ix = take[np.argsort(addr[take], kind='stable')]
    require(len(ix) > 0 and (np.diff(addr[ix]) > 0).all())
    scores, labels = a[2, ix].astype(float), a[3, ix].astype(float)
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all())
    require(np.array_equal(labels, ref['response'][addr[ix]]))
    require(set(np.unique(labels)) == {0, 1})
    require(triple_hash(r[ix], p[ix], labels) == ref['triples'])
    return scores, labels.astype(np.int8), ref['learner'][r[ix]]


def streams(index, size, draws=B):
    rng = np.random.default_rng(np.random.SeedSequence([2026, 5]).spawn(11)[index])
    weights = rng.multinomial(size, np.full(size, 1.0 / size), size=draws).astype(np.int32)
    return weights, rng.integers(0, 5, size=(draws, 5))


def scan(group, positive, who, weights):
    # Twice the weighted count of concordant pairs, grouped by tied score.
    out = np.empty(len(weights))
    for i in prange(len(weights)):
        wins, pos, neg, a, b = 0, 0, 0, 0, 0
        for j in range(len(group)):
            w = weights[i, who[j]]
            a += positive[j] * w
            b += (1 - positive[j]) * w
            if group[j]:
                wins += a * (2 * neg + b)
                pos += a
                neg += b
                a, b = 0, 0
        out[i] = wins / (2 * pos * neg) if pos and neg else np.nan
    return out


try:
    from numba import njit, prange
except ImportError:
    prange = range
    fast_scan = None
else:
    fast_scan = njit(parallel=True)(scan)


def score(data, weights, accelerate=True):
    p, y, who = data
    order = np.argsort(p, kind='stable')
    ordered = p[order]
    ends = np.r_[ordered[:-1] != ordered[1:], True]
    labels, groups = y[order], who[order]
    if accelerate and fast_scan is not None:
        return 100 * fast_scan(ends, labels, groups, weights)
    starts = np.r_[0, 1 + np.flatnonzero(ends[:-1])]
    out = np.full(len(weights), np.nan)
    for i, w in enumerate(weights):
        a = np.add.reduceat(w[groups] * labels, starts, dtype=np.int64)
        b = np.add.reduceat(w[groups] * (1 - labels), starts, dtype=np.int64)
        pairs = a.sum() * b.sum()
        if pairs:
            out[i] = (a @ (2 * b.cumsum() - b)) / (2 * pairs)
    return 100 * out


def two_level(by_fold, folds):
    value = np.zeros(len(folds))
    for col in folds.T:
        value += by_fold[col, np.arange(len(folds))]
    return value / folds.shape[1]


def limit(draws, tail, treatment):
    ok = np.isfinite(draws)
    ordered = np.sort(draws[ok])
    n = len(ordered) if treatment == 'drop' else len(draws)
    rank = math.floor(tail * (n + 1) + 1e-12)
    if rank < 1:
        return [None, None]
    at = rank - 1 - (n - len(ordered))
    return [-100., 100.] if at < 0 else [float(ordered[at]), float(ordered[-1-at])]


def statistics(draws, difference, count):
    good = draws[np.isfinite(draws)]
    v, n = len(good), len(draws)
    k = int((good <= 0).sum())
    percentiles = np.percentile(good, [2.5, 97.5]).tolist() if v else [None, None]
    out = dict(delta=float(difference), ci=percentiles, valid=v, nonpositive=k)
    for mode in TREATMENTS:
        p = ((k + 1) / (v + 1) if mode == 'drop' else (1 + k + n - v) / (n + 1))
        low, high = limit(draws, ALPHA / (2 * count), mode)
        out[mode] = dict(p=p, low=low, high=high, lower8=limit(draws, ALPHA / 8, mode)[0])
    return out


def holm(values):
    result = [None] * len(values)
    previous = 0.
    for j, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1., (len(values) - j) * values[i]))
        result[i] = previous
    return result


def compare(a, b, folds):
    # Fixed fits use subtraction within fold. The second statistic uses
    # separately averaged models with shared resampled fold indices.
    return {'F': ((a[:, 0] - b[:, 0]).mean(), (a[:, 1:] - b[:, 1:]).mean(axis=0)),
            'T': (a[:, 0].mean() - b[:, 0].mean(),
                  two_level(a[:, 1:], folds) - two_level(b[:, 1:], folds))}


def subset(pairs, method, mode):
    vals = {m: v[method][mode] for m, v in pairs.items()}
    out = {}
    for key in ('p', 'low', 'high', 'lower8'):
        xs = [v[key] for v in vals.values()]
        result = None if None in xs else (max(xs) if key == 'p' else min(xs))
        out[key] = result
        out[key + '_by'] = [m for m in vals if vals[m][key] == result] if result is not None else []
    return out


def evaluate_site(matrices, nominees, folds):
    means = {m: float(a[:, 0].mean()) for m, a in matrices.items()}
    require(sorted(BASE, key=lambda m: -means[m])[:2] == nominees)
    out = {name: {} for name in SETS}
    cache = {}
    for panel, (tree, rivals) in spec(nominees).items():
        for name, extra in SETS.items():
            group = rivals + extra
            best = max(group, key=means.get)
            pairs = {}
            for m in group:
                key = tree, m
                if key not in cache:
                    cache[key] = compare(matrices[tree], matrices[m], folds)
                pairs[m] = {method: statistics(d, diff, len(group))
                            for method, (diff, d) in cache[key].items()}
            tests = {method: {tr: subset(pairs, method, tr) for tr in TREATMENTS}
                     for method in METHODS}
            out[name][panel] = dict(tree=tree, best=best, k=len(group), pairs=pairs, tests=tests,
                                    tied=[m for m in group if means[m] == means[best]],
                                    lead=pairs[best]['F']['delta'], lead_T=pairs[best]['T']['delta'])
    return means, out


def families(rows):
    summaries = {}
    for name in SETS:
        summaries[name] = {}
        for panel in PANELS:
            group = [row['analysis'][name][panel] for row in rows]
            wins = {}
            leads = [entry['lead'] for entry in group]
            for method in METHODS:
                flags = []
                for tr in TREATMENTS:
                    values = [entry['tests'][method][tr]['p'] for entry in group]
                    flags.append([])
                    for entry, adj in zip(group, holm(values)):
                        yes = (all(pair[method]['delta'] > 0 and pair[method]['valid'] > 0
                                   for pair in entry['pairs'].values()) and adj <= ALPHA)
                        entry['tests'][method][tr].update(holm=adj, passed=yes)
                        flags[-1].append(yes)
                    wins[method + '_' + tr] = sum(flags[-1])
                for entry, both in zip(group, zip(*flags)):
                    entry['tests'][method]['robust'] = all(both)
                wins[method + '_robust'] = sum(entry['tests'][method]['robust'] for entry in group)
            median = float(np.median(leads))
            summaries[name][panel] = dict(k=group[0]['k'], n=len(group), wins=wins,
                                         leads=leads, median=median, min=min(leads), max=max(leads),
                                         above_margin=median >= 1., F_count=wins['F_robust'] >= 5,
                                         T_count=wins['T_drop'] >= 5)
    return dict(draws=B, alpha=ALPHA, margin=1., count=5, folds=5, scale=100,
                level=95, sites=rows, summary=summaries)


def run(plan, root, save=None):
    require([r['benchmark'] for r in plan] == SITES)
    root = Path(root).resolve()
    rows = []
    for i, site in enumerate(plan):
        nom = site['nominees']
        require(set(site['models']) == set(needed(nom)))
        cutoff = float(json.loads(checked(root, site['info']))['T'])
        ref = source(checked(root, site['source']), cutoff, site['triples'])
        weights, folds = streams(i, ref['total'])
        weights = np.vstack((np.ones((1, ref['total']), dtype=np.int32), weights))
        scores, distinct = {}, set()
        events = scored = None
        for m in needed(nom):
            fs = site['models'][m]
            require(len(fs) == 5)
            values = []
            for f in fs:
                require(f['path'] not in distinct)
                distinct.add(f['path'])
                a = np.load(io.BytesIO(checked(root, f)), allow_pickle=False)
                data = align(a, ref)
                if events is None:
                    events, scored = len(data[0]), len(np.unique(data[2]))
                require(len(data[0]) == events)
                v = score(data, weights)
                require(np.isfinite(v[0]))
                values.append(v)
            scores[m] = np.stack(values)
        if save is not None:
            save(i, scores, folds)
        means, result = evaluate_site(scores, nom, folds)
        rows.append(dict(benchmark=SITES[i], learners=ref['total'], scored=scored, events=events,
                         checked=len(distinct), nominees=nom, means=means, analysis=result))
    return families(rows)


def self_test():
    # An unselected early event, tied scores, a learner with no target, and
    # one event exactly at the cut-off. Rows are deliberately out of order.
    ref = dict(start=np.array([0, 3, 6]), sizes=np.array([3, 3, 2]),
               stamp=np.array([0, 1, 2, 0, 2, 3, 0, 0]), cutoff=1,
               response=np.array([0, 1, 0, 1, 1, 0, 1, 1]), learner=np.arange(3),
               triples=triple_hash([0, 0, 1, 1], [1, 2, 1, 2], [1, 0, 1, 0]))
    a = np.array([[1, 0, 0, 1, 0], [2, 2, 1, 1, 0], [.2, .6, .6, .9, .1], [0, 0, 1, 1, 0]])
    data = align(a, ref)
    weights = np.array([[1, 1, 1], [2, 1, 0], [0, 0, 3], [0, 2, 1]], dtype=np.int32)
    expected = np.array([87.5, 100 * (7 / 9), np.nan, 100.])
    for accel in (False, True):
        np.testing.assert_allclose(score(data, weights, accel), expected, rtol=0, atol=1e-13, equal_nan=True)
    bad = [a[:, 1:], np.column_stack((a, a[:, 1]))]
    for i, j, x in [(3, 1, 1), (0, 1, -.5), (1, 1, 1.1), (0, 1, 3),
                    (1, 1, 3), (2, 1, np.inf), (2, 1, 1.1), (0, 1, np.nan)]:
        b = a.copy()
        b[i, j] = x
        bad.append(b)
    for b in bad:
        try:
            align(b, ref)
        except ValueError:
            continue
        raise AssertionError('invalid export accepted')
    np.testing.assert_allclose(holm([.01, .01, .5, .03]), [.04, .04, .5, .06])
    example = np.array([-2, 0, 1, 3, np.nan])
    st = statistics(example, 1., 2)
    require(st['drop']['p'] == .6 and st['adverse']['p'] == 4/6)
    require(limit(example, .2, 'adverse') == [-100., 100.])
    require(limit(example, .2, 'drop') == [-2., 3.])
    require(limit(np.arange(B), .05 / 24, 'drop') == [3, 1996])
    require(limit(np.arange(B), .05 / 34, 'drop') == [1, 1998])
    weights, folds = streams(0, 7, 13)
    require(weights.shape == (13, 7) and (weights.sum(axis=1) == 7).all())
    x = np.arange(65, dtype=float).reshape(5, 13)
    np.testing.assert_array_equal(two_level(x, folds), [x[f, i].mean() for i, f in enumerate(folds)])
    nominees = ['CoKT', 'AKT']
    require(spec(nominees)['D08'][1][8] == 'CoKT' and spec(nominees)['strict'][1][8] == 'CoKT.t')
    rows = []
    f = np.tile(np.arange(5), (B, 1))
    for i in range(8):
        vals = {m: np.full((5, B + 1), 60.) for m in needed(nominees)}
        for m, pt in [('Tree', 80), ('Tree.t', 82), ('CoKT', 78),
                      ('AKT', 77), ('L+', 80.5 if i == 0 else 79.5), ('AKT+', 81)]:
            vals[m][:] = pt
        means, comparisons = evaluate_site(vals, nominees, f)
        rows.append(dict(analysis=comparisons))
    result = families(rows)['summary']
    require([result[s]['default']['wins']['F_robust'] for s in SETS] == [8, 7, 0, 0])
    require([result[s]['fixed-upgrade']['k'] for s in SETS] == [14, 15, 16, 17])
    require(result['L']['default']['median'] == .5 and result['LN']['strict']['median'] == 1.)
    print('PASS synthetic alignment, tied ranks, joint draws, missing draws, bands and families')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--schema', action='store_true')
    mode.add_argument('--plan', type=Path)
    ap.add_argument('--root', type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.schema:
        print(json.dumps(schema(), indent=2))
    else:
        require(args.root is not None and args.output is not None and not args.output.exists())
        result = run(json.loads(args.plan.read_bytes()), args.root)
        with args.output.open('x', encoding='utf-8') as h:
            json.dump(result, h, ensure_ascii=True, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
