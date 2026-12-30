"""Numerical exclusion check for a logistic design, using NumPy.

Given a matrix of feature differences A and one or more columns of logit
differences Z, seek a direction u with unit l1 norm for which
    abs(u' Z) > bound * norm(A' u, 2) + tolerance.
By Cauchy-Schwarz this excludes a coefficient vector of the assumed norm
with the assumed maximum absolute residual. The converse does not hold.
Use authorized, matched inputs only. Each row must subtract two positions
from the same fit, so an intercept cancels. Include all varying features
in the matrix. Inputs are unscaled. No parameter estimates are returned.

python -I -B column_check.py --self-test
python -I -B column_check.py --matrix FILE --contrasts FILE

The files are headerless, tab-separated numeric matrices with equal row
counts. A row is a within-fit difference. Each contrast column is checked
separately. Reported margins use the original matrix, including any
directions discarded while searching for a witness.
"""
import argparse
import json
import numpy as np


def check(matrix, contrasts, bound=1e5, tolerance=1e-7):
    a = np.asarray(matrix, dtype=float)
    z = np.asarray(contrasts, dtype=float)
    if a.ndim != 2 or z.ndim != 2 or not len(a) or len(a) != len(z) or not z.shape[1]:
        raise ValueError("inconsistent dimensions")
    if not np.isfinite(a).all() or not np.isfinite(z).all():
        raise ValueError("non-finite difference")
    if not (np.isfinite(bound) and np.isfinite(tolerance) and bound > 0 and tolerance > 0):
        raise ValueError("positive, finite bounds required")
    basis, s, _ = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(s > (s[0] * 1e-11 if len(s) else 0)))
    q = basis[:, :rank]
    r = z - q @ (q.T @ z)
    # Re-orthogonalize. This only affects the search for the witness.
    r -= q @ (q.T @ r)
    size = np.sum(abs(r), axis=0)
    u = r / np.where(size > 1e-12, size, 1.)
    u[:, size <= 1e-12] = 0.
    dual = np.linalg.norm(a.T @ u, axis=0)
    signal = np.abs(np.sum(u * z, axis=0))
    margin = signal - bound * dual
    return dict(rank=rank, rows=len(a), margin=margin.tolist(), signal=signal.tolist(),
                dual_norm=dual.tolist(), excluded=(margin > tolerance).tolist())


def self_test():
    t = np.arange(20.) / 20
    a = np.column_stack([t, t**2, t])
    z = np.column_stack([3*t - t**2, t**3])
    out = check(a, z)
    if out["excluded"] != [False, True] or out["rank"] != 2:
        raise AssertionError("dependent or incompatible columns")
    if any(check(np.eye(len(t)), z)["excluded"]):
        raise AssertionError("unrestricted design")
    # A discarded singular direction that is admissible under the norm bound.
    b = np.diag([1., 1e-12])
    if check(b, np.array([[0.], [5e-8]]), bound=1e5, tolerance=1e-10)["excluded"][0]:
        raise AssertionError("rank truncation created a false witness")
    for bad in (z[:-1], np.full_like(z, np.nan)):
        try:
            check(a, bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    return {"self_test": "passed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--matrix")
    parser.add_argument("--contrasts")
    args = parser.parse_args()
    if args.self_test and not (args.matrix or args.contrasts):
        result = self_test()
    elif args.matrix and args.contrasts and not args.self_test:
        result = check(*(np.loadtxt(x, delimiter="\t", ndmin=2)
                         for x in (args.matrix, args.contrasts)))
    else:
        parser.error("supply both matrices or use --self-test alone")
    print(json.dumps(result, allow_nan=False, sort_keys=True))

