"""Row-boundary sensitivity for projected-history retrieval.

The caller supplies authorised, time-checked arrays in learner order.
No file reader, model, fitted weights or saved peer lists are needed.
For a data-free example use --self-test. Requires NumPy and CPU PyTorch.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves this folder out
from history_windows import require, compare, boundaries


def projection(item, concepts, response, n_items, n_skills, dim, seed):
    """Use the fitting documents only, counting every listed skill."""
    n = n_items + n_skills + 2
    require(0 <= item.min() <= item.max() < n_items and -1 <= concepts.min()
            and concepts.max() < n_skills and response.min() >= 0 and response.max() <= 1)
    count = np.zeros(n)
    np.add.at(count, item, 1)
    np.add.at(count, n_items + concepts[concepts >= 0], 1)
    np.add.at(count, n - 2 + response, 1)
    weight = torch.tensor(np.log1p(len(item) / (1 + count)), dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(n, dim, generator=rng) / dim ** 0.5) * weight[:, None]


def tokens(w, offset, question, concepts, response):
    q, c, r = [torch.as_tensor(a, dtype=torch.long) for a in (question, concepts, response)]
    return w[q] + (w[offset + c] * (c >= 0).unsqueeze(-1)).sum(1) + w[len(w) - 2 + r]


def history(item, skills, response, position, uid, width, project, chunks=None,
            batch=8192, seed_sum=None, encoder=tokens):
    """Compute both inclusive-of-prior-rows and row-local exclusive windows.

    project = (weighted_projection, item_count). chunks are optional absolute
    start indices at learner boundaries. The accumulator is carried between
    batches. A double-precision prefix is subtracted before normalisation.
    """
    require(len(item) == len(skills) == len(response) == len(position) == len(uid))
    require(width > 0 and batch > width)
    n, dim = len(uid), project[0].shape[1]
    start = np.r_[0, np.flatnonzero(uid[1:] != uid[:-1]) + 1]
    base = np.maximum.accumulate(np.where(np.isin(np.arange(n), start), np.arange(n), 0))
    require(len(np.unique(uid)) == len(start) and np.all(np.arange(n) - base >= position))
    if chunks is None:
        chunks = [0]
    require(chunks[0] == 0 and np.all(np.isin(chunks, start)) and np.all(np.diff(chunks) > 0))
    full = torch.empty((n, dim), dtype=torch.float16)
    local = torch.empty_like(full)
    for s, e in zip(chunks, [*chunks[1:], n]):
        head = np.zeros((1, dim), dtype=np.float64)
        if s == 0 and seed_sum is not None:
            head[0] = seed_sum
        for i in range(s, e, batch):
            j = min(e, i + batch)
            emb = encoder(*project, item[i:j], skills[i:j], response[i:j])
            sums = np.empty((len(head) + len(emb), dim), dtype=np.float64)
            sums[:len(head)] = head
            sums[len(head):] = emb.numpy()
            np.cumsum(sums[len(head)-1:], axis=0, out=sums[len(head)-1:])
            index = np.arange(i, j)
            origin = i + 1 - len(head)
            lo = np.maximum(base[i:j], index - width)
            inner = np.maximum(lo, index - position[i:j])

            def vector(end, begin):
                z = torch.from_numpy(sums[end - origin] - sums[begin - origin])
                return F.normalize(z.float(), dim=1).half()

            full[i:j] = vector(index, lo)
            local[i:j] = full[i:j]
            crossing = np.flatnonzero(lo != inner)
            if len(crossing):
                local[i + crossing] = vector(index[crossing], inner[crossing])
            head = sums[-(width+1):].copy()
    return full, local, head[-1].copy()


def buckets(key, requested, wanted):
    """Stable order within each bucket, including at tied scores."""
    index = np.argsort(key, kind="stable")
    doc = key[index]
    targets = wanted[np.argsort(requested[wanted], kind="stable")]
    if not len(targets):
        return
    key_seq = requested[targets]
    cuts = np.r_[0, np.flatnonzero(key_seq[1:] != key_seq[:-1]) + 1, len(key_seq)]
    vals = key_seq[cuts[:-1]]
    left, right = np.searchsorted(doc, vals), np.searchsorted(doc, vals, side="right")
    for a, b, i, j in zip(cuts[:-1], cuts[1:], left, right):
        if j > i:
            yield targets[a:b], index[i:j]


def search(doc_item, doc_skill, query_item, query_skill, capacity, rank):
    """Retrieve item hits first, then fill from other items on the first skill.

    rank accepts query indices, document indices and an optional excluded
    item vector. Return one-based document ids with trailing zero padding.
    """
    rows = np.arange(len(query_item))
    out = np.zeros((len(rows), capacity), dtype=np.int64)
    for q, d in buckets(doc_item, query_item, rows):
        out[q] = rank(q, d, None)
    count = np.sum(out > 0, axis=1)
    need = rows[(count < capacity) & (query_skill >= 0)]
    columns = np.arange(capacity)
    for q, d in buckets(doc_skill, query_skill, need):
        fill = rank(q, d, query_item[q])
        col = columns[None, :] - count[q, None]
        out[q] = np.where(col < 0, out[q], np.take_along_axis(fill, col.clip(min=0), axis=1))
    return out


def reference_rank(doc_vectors, query_vectors, doc_item, capacity, block, step):
    """All training records must precede all queries and have disjoint owners."""
    def rank(q, d, excluded):
        results = np.zeros((len(q), capacity), dtype=np.int64)
        v = doc_vectors[d]
        for i in range(0, len(q), step):
            query = query_vectors[q[i:i+step]]
            best = torch.full((len(query), capacity), -1e9)
            chosen = torch.zeros_like(best, dtype=torch.long)
            for j in range(0, len(d), block):
                sl = slice(j, j + block)
                sim = (query @ v[sl].T).float()
                if excluded is not None:
                    same = doc_item[d[sl]][None, :] == excluded[i:i+step, None]
                    sim.masked_fill_(torch.as_tensor(same), -1e9)
                local, ids = sim.topk(min(capacity, sim.shape[1]), dim=1)
                best, ix = torch.cat((best, local), dim=1).topk(capacity, dim=1)
                chosen = torch.gather(torch.cat((chosen, ids + j), dim=1), 1, ix)
            results[i:i+len(query)] = np.where(best.numpy() > -1e8, d[chosen.numpy()] + 1, 0)
        return results
    return rank


def self_test():
    torch.set_num_threads(1)
    rng = np.random.default_rng(253)
    layout = boundaries([1, 1, 2, 2, 3, 3], [7, 7, 8, 7, 6, 8], 4)
    pos = layout["pos"]
    u = np.repeat([1, 2, 3], [14, 15, 14])
    q, c, r = (rng.integers(0, 4, len(u)), rng.integers(0, 2, (len(u), 2)),
               rng.integers(0, 2, len(u)))
    c[::2, 1] = -1
    cut = 29
    w = projection(q[:cut], c[:cut], r[:cut], 4, 2, 17, 101)
    a, b, _ = history(q, c, r, pos, u, 4, (w, 4), [0, 14], batch=6)
    e = tokens(w, 4, q, c, r)
    for i in range(len(u)):
        lo = max(np.flatnonzero(u == u[i])[0], i-4)
        for z, left in [(a, lo), (b, max(lo, i-pos[i]))]:
            v = F.normalize(e[left:i].double().sum(0).float(), dim=0).half()
            require(torch.equal(v, z[i]))
    old = r.copy()
    old[cut+9:] = 1 - old[cut+9:]
    alt = history(q, c, old, pos, u, 4, (w, 4), batch=7)[0]
    require(torch.equal(a[:cut+10], alt[:cut+10]))
    def lists(d, t):
        rank = reference_rank(d[:cut], t[cut:], q[:cut], 5, 7, 4)
        return search(q[:cut], c[:cut, 0], q[cut:], c[cut:, 0], 5, rank)
    ref = lists(a, a)
    require(np.array_equal(ref[:10], lists(a, alt)[:10]))
    require(compare(ref, lists(b, b))["membership"].any())
    require(np.all(ref[~layout["direct"][cut:]] == lists(a, b)[~layout["direct"][cut:]]))
    return dict(synthetic=True, projections=True, prefixes=True, ranking=True, row_reset=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(self_test()))
