"""Paired sensitivity analysis for two frozen sets of predictions.

Run with --self-test for a synthetic check. Call select() once per role, using
independently authenticated pins indexed by (role, fold) and a read-only byte
provider. Each numeric array has rows for row index, position, score and
binary label. The caller supplies the complete expected scoring set, ordered
lexicographically, and a test-frame predicate for the evaluation period.
Use draws() with the same cluster weights and fold indices in both branches.
Only the caller can verify the population, timing, eligibility and provenance.
No training, data discovery or fallback between roles is performed.
"""
import argparse
import hashlib
import io
import numpy as np
try:
    from numba import njit, prange
except ImportError:
    def njit(**kw):
        return lambda f: f
    prange = range


def require(value, msg):
    if not value:
        raise ValueError(msg)


def unpack(raw, pin, expected, period):
    size, digest = pin
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == digest,
            "unverified file")
    a = np.load(io.BytesIO(raw), allow_pickle=False)
    require(isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[0] == 4
            and a.dtype.kind in "fiu" and np.isfinite(a).all(), "bad array")
    require(np.all((a[:2] >= 0) & (a[:2] < 2**53) & (a[:2] == np.floor(a[:2]))),
            "invalid indices")
    require(np.all((a[3] == 0) | (a[3] == 1)) and np.all((a[2] >= 0) & (a[2] <= 1)),
            "invalid labels or scores")
    r, p = a[:2].astype(np.int64)
    take = np.asarray(period(r, p))
    require(take.shape == r.shape and take.dtype == bool, "invalid time filter")
    j = np.flatnonzero(take)
    j = j[np.lexsort((p[j], r[j]))]
    er, ep, ey = (np.asarray(t) for t in expected)
    require(len(j) > 0 and np.array_equal(r[j], er) and np.array_equal(p[j], ep)
            and np.array_equal(a[3, j], ey), "key or truth mismatch")
    require(np.all((np.diff(er) > 0) | ((np.diff(er) == 0) & (np.diff(ep) > 0))),
            "duplicate or unordered target keys")
    return a[2, j].astype(np.float64)


def select(role, folds, pins, read, expected, period):
    """Read exactly the requested role, rejecting absent or interchanged files."""
    folds = tuple(folds)
    require(folds and len(set(folds)) == len(folds), "invalid folds")
    require({k for m, k in pins if m == role} == set(folds), "incomplete role")
    return np.stack([unpack(read(role, k), pins[role, k], expected, period)
                     for k in folds])


@njit(parallel=True, cache=False)
def _ranked(label, cluster, start, weights):
    out = np.empty(len(weights))
    for b in prange(len(weights)):
        below = 0.
        total = 0.
        numerator = 0.
        npos = 0.
        nneg = 0.
        for i in range(len(label)):
            if start[i]:
                numerator += npos * (below + nneg * .5)
                below += nneg
                total += npos
                npos = 0.
                nneg = 0.
            w = float(weights[b, cluster[i]])
            if label[i]:
                npos += w
            else:
                nneg += w
        numerator += npos * (below + .5 * nneg)
        below += nneg
        total += npos
        out[b] = numerator / (total * below) if below * total > 0 else np.nan
    return out


def draws(scores, y, cluster, weights, scale=1.):
    """Return per-fold point AUC and a folds by resamples matrix."""
    scores, y, cluster, weights = map(np.asarray, (scores, y, cluster, weights))
    require(scores.ndim == weights.ndim == 2 and scores.shape[1:] == y.shape
            == cluster.shape and scores.size and weights.size, "incompatible shapes")
    require(cluster.dtype.kind in "iu" and cluster.min() >= 0
            and cluster.max() < weights.shape[1], "invalid cluster")
    require(np.all((y == 0) | (y == 1)) and np.isfinite(scores).all()
            and np.isfinite(weights).all() and weights.min() >= 0, "invalid inputs")
    w = np.vstack([np.ones(weights.shape[1], dtype=weights.dtype), weights])
    result = []
    for v in scores:
        j = np.argsort(v, kind="stable")
        s = v[j]
        start = np.r_[False, s[1:] != s[:-1]]
        result.append(_ranked(y[j], cluster[j], start, w))
    result = scale * np.asarray(result)
    return result[:, 0], result[:, 1:]


def paired(a, b, folds):
    """Keep fold order for the conditional comparison. Resample both sides together."""
    pa, va = a
    pb, vb = b
    folds = np.asarray(folds)
    require(va.ndim == 2 and va.shape == vb.shape == folds.T.shape
            and pa.shape == pb.shape == (len(va),) and folds.size
            and folds.dtype.kind in "iu" and folds.min() >= 0
            and folds.max() < len(va), "invalid paired design")
    def plug(v):
        x = np.zeros(v.shape[1])
        for j in folds.T:
            x += v[j, np.arange(len(j))]
        return x / len(v)
    return {"fixed": ((pa-pb).mean(), (va-vb).mean(axis=0)),
            "two": (pa.mean()-pb.mean(), plug(va)-plug(vb))}


def holm(raw):
    """Keep missing slots in the denominator. A missing test cannot pass."""
    p = {k: 1. if v is None else float(v) for k, v in raw.items()}
    require(all(0 <= v <= 1 for v in p.values()), "invalid probability")
    run = 0.
    adjusted = {}
    for j, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1., (len(p)-j)*p[k]))
        adjusted[k] = run
    return adjusted


def self_test():
    def pack(row):
        out = io.BytesIO()
        np.save(out, np.asarray(row, dtype=float), allow_pickle=False)
        return out.getvalue()
    def pin(b):
        return len(b), hashlib.sha256(b).hexdigest()
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise RuntimeError("negative test accepted")
    keys = ([0, 0, 1, 2], [1, 2, 1, 1], [0, 1, 0, 1])
    r, p, y = keys
    good = [r, p, [.1, .7, .2, .8], y]
    bad = [r, p, [.9, .1, .8, .2], y]
    tie = [r, p, [.5]*4, y]
    folds = (0, 1)
    blobs = {(m, k): pack(z) for m, z in zip("ORT", (good, bad, tie)) for k in folds}
    pins = {q: pin(v) for q, v in blobs.items()}
    def period(i, j):
        return j > 0
    def get(m, data=blobs, check=pins):
        return select(m, folds, check, lambda a, k: data[a, k], keys, period)
    def model(m):
        return draws(get(m), y, [0, 0, 1, 2], np.array([[1,1,1],[2,1,0],[0,0,3]]))
    design = np.array([[0,1],[0,0],[1,1]])
    t = model("T")
    for role, sign in (("O", 1), ("R", -1)):
        a = model(role)
        for pt, rep in paired(a, t, design).values():
            require(pt == sign*.5 and (rep[:2] == sign*.5).all()
                    and np.isnan(rep[-1]), "wrong role, ties or undefined draw")
    wrong = dict(blobs)
    wrong["R", 0] = blobs["O", 0]
    reject(lambda: get("R", wrong))
    missing = dict(pins)
    del missing["R", 1]
    reject(lambda: get("R", check=missing))
    for rows in ([r,p,good[2],[1,1,0,1]], [r,[1,1,1,1],good[2],y],
                 [r,[1,3,1,1],good[2],y], [r,p,[np.nan]*4,y]):
        b = pack(rows)
        reject(lambda: unpack(b, pin(b), keys, period))
    z = holm({"a": .015, "b": .02, "c": None})
    require(np.allclose([z[k] for k in "abc"], [.045,.045,1.]), "step-down error")
    print("PASS: distinct roles, ties, shared draws, missing files, digest, keys, truth, Holm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()

