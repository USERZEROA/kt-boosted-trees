"""Internal generator for test_kt14p5_var.py. All rows are generated at test time in its temporary directory.

Synthetic pyKT question-level data for the append-5 tests (no real data, no real labels).

python -I make_syn_a5.py <out dir> [--nq 80] [--nc 12] [--learners 400] [--test_learners 150] [--repeat 0.5]
                         [--max_qid 0] [--min_len 30] [--max_len 330] [--seed 0]
Files: train_valid_sequences_quelevel.csv (folds 0-4 by learner), test_sequences_quelevel.csv (fold -1); columns fold,
uid, questions, concepts, responses, timestamps, selectmasks. Each learner has min_len..max_len attempts, cut into
200-step rows (padding -1, selectmask 1 on real positions). Questions 0..nq-1 carry 1-3 KCs (first KC listed first);
the last 10% of the questions and the last KC occur only in test rows (unseen in training). With probability --repeat an
attempt repeats the previous question. Responses: logistic in learner ability + practice on the KC - question
difficulty. Timestamps in ms with session gaps (> 1 h) and equal-time batches. --max_qid: one attempt in the first test
row uses this question id (sets the vocabulary size of the models).
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--nq", type=int, default=80); ap.add_argument("--nc", type=int, default=12)
ap.add_argument("--learners", type=int, default=400); ap.add_argument("--test_learners", type=int, default=150)
ap.add_argument("--repeat", type=float, default=0.5); ap.add_argument("--max_qid", type=int, default=0)
ap.add_argument("--min_len", type=int, default=30); ap.add_argument("--max_len", type=int, default=330)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
NQ, NC, L = a.nq, a.nc, 200
n_seen = int(round(0.9 * NQ))
q2c = {}
for q in range(NQ):
    pool = NC - 1 if q < n_seen else NC                    # the last KC only for test-only questions
    ks = list(rng.choice(pool, size=int(rng.integers(1, 4)), replace=False))
    if q >= n_seen and NC - 1 not in ks and rng.random() < 0.5:
        ks = [NC - 1] + ks[:1]
    q2c[q] = [int(k) for k in ks]
diff = rng.normal(0, 1, NQ)


def learner(uid, fold, test):
    n = int(rng.integers(a.min_len, a.max_len + 1)); ab = rng.normal()
    hi = NQ if test else n_seen
    qs = np.zeros(n, np.int64); qs[0] = rng.integers(0, hi)
    for t in range(1, n):
        qs[t] = qs[t - 1] if rng.random() < a.repeat else rng.integers(0, hi)
    prac = np.zeros(NC); rs = np.zeros(n, np.int64)
    for t in range(n):
        c = q2c[int(qs[t])][0]
        rs[t] = int(rng.random() < 1 / (1 + np.exp(-(ab + 0.3 * np.log1p(prac[c]) - diff[qs[t]]))))
        prac[c] += 1
    gaps = rng.exponential(60.0, n) * 1000
    sess = rng.random(n) < 0.05; gaps[sess] = rng.uniform(2 * 3600e3, 24 * 3600e3, int(sess.sum()))
    gaps[rng.random(n) < 0.1] = 0.0
    ts = (1.6e12 + rng.uniform(0, 1e10) + np.cumsum(gaps)).astype(np.int64)
    lines = []
    for s in range(0, n, L):
        e = min(s + L, n); pad = L - (e - s)
        f = lambda v: ",".join(map(str, list(v) + [-1] * pad))
        cs = ",".join(["_".join(map(str, q2c[int(q)])) for q in qs[s:e]] + ["-1"] * pad)
        lines.append(f"{fold},{uid},\"{f(qs[s:e])}\",\"{cs}\",\"{f(rs[s:e])}\",\"{f(ts[s:e])}\",\"{f([1] * (e - s))}\"")
    return lines


hdr = "fold,uid,questions,concepts,responses,timestamps,selectmasks"
tv = [x for u in range(a.learners) for x in learner(u, u % 5, False)]
te = [x for u in range(a.test_learners) for x in learner(100000 + u, -1, True)]
if a.max_qid:
    parts = te[0].split("\"")                              # fields: questions = parts[1], concepts = parts[3]
    qv = parts[1].split(","); qv[1] = str(a.max_qid); parts[1] = ",".join(qv)
    cv = parts[3].split(","); cv[1] = "0"; parts[3] = ",".join(cv)
    te[0] = "\"".join(parts)
(out / "train_valid_sequences_quelevel.csv").write_text("\n".join([hdr] + tv) + "\n")
(out / "test_sequences_quelevel.csv").write_text("\n".join([hdr] + te) + "\n")
print(f"synthetic data in {out}: {len(tv)} train/valid rows, {len(te)} test rows, nq {max(NQ, a.max_qid + 1)}, nc {NC}")
