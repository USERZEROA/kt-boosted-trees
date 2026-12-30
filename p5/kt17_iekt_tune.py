# Paper 5 append 5c copy of p5/kt17_iekt.py (SHA-256 524d9b884405ddce899283878a4ee6a578541bc4de58c6ce25bcfe005c12dc70) for the fix-2 strict retune (append 4 section 2.12a):
# adds --lr and --dropout for iekt; with both flags absent the program is the original (syntax-tree identical
# after removing the additions).
"""Study harness. Positional arguments are <pyKT repo> <dataset> <model> <fold>.
Use the study grid for --lr and --dropout. Use --out with an absolute, private directory. External pyKT is required.
Training uses the original hardware-dependent implementation and is outside the offline tests.

Paper 5 copy of kt17_more.py (harness) that adds pyKT's IEKT (Long et al., SIGIR 2021) to the same
question-level harness: same data, folds, early stopping (up to --epochs, patience 5 on validation AUC), scoring and
prediction files. IEKT keeps pyKT's own training objective (IEKT.train_one_step: BCE + lamb x policy-gradient terms of
its cognition and sensitivity estimators) and its own sequential prediction (IEKT.predict_one_step), with the
defaults of pyKT's wandb_iekt_train.py: emb_size 64, lamb 40, n_layer 1, cog_levels 10, acq_levels 10, dropout 0,
gamma 0.93, emb_type qid, learning rate 1e-3; batch size 64 as for every model of the harness.
IEKT samples its two discrete actions (torch Categorical) also at prediction time. Here every evaluation and every
audit forward pass runs under a fixed random seed (a.seed + 7, inside torch.random.fork_rng, so the training random
stream is not touched): a checkpoint therefore always gives the same predictions.
Extra options of this copy, all off by default (the other models behave exactly as in kt17_more.py):
  --device cpu          run on the CPU (synthetic smoke test only)
  --data_config F       read the dataset entry from F instead of <repo>/configs/data_config.json (synthetic smoke)
  --no_test             smoke mode: no test or window-test scoring, no prediction files; writes
                        <out>/smoke_<dataset>_<model>_f<fold>.json with validation AUC per epoch, seconds per epoch and
                        peak GPU memory
  --max_train_rows N    smoke mode: train on the first N training rows only
  --kinds test          neither read nor score the window test file (runs without a prior only)
The ours/ folder (kt1_gbdt, kt15_infgram, kt12b_generic, kt14_pairs2) is put on the import path, so this file can live
in p5/ and is run from ours/ as ../p5/kt17_iekt.py. No shared file is changed."""
"""copy of kt17_plugin.py that adds pyKT's DKT and SAKT (pyKT model classes, defaults of pyKT's wandb_dkt_train.py /
wandb_sakt_train.py: DKT emb 200, dropout 0.2, lr 1e-3; SAKT emb 256, 8 heads, 1 encoder, dropout 0.2, lr 1e-3;
DTransformer as wandb_dtransformer_train.py: qid_cl, d_model 256, 4 blocks, 8 heads, n_know 16, dropout 0.3, lambda_cl 0.1,
proj, lr 1e-3, gradient clipping 1.0) to the same
question-level harness (same data, folds, early stopping, scoring and prediction files). As for simpleKT / sparseKT here,
the KC input is the question's first concept. All other models behave exactly as in kt17_plugin.py."""
"""Plug-in test of the population memory prior on standard deep KT backbones (pyKT model classes).

Backbone alone vs backbone + prior, identical code, data, folds and training; the only difference is the prior:
    logit P(correct at t) = logit(backbone_t) + gamma * prior_logit_t       (gamma learned, initialised at 1)
prior_t = infini-gram population memory (kt15): interpolated estimate over the last k = 1..K (question, response)
tokens of the learner, backed off to the training difficulty of q_t. Tables use training learners only; training rows
get out-of-fold tables (other inner folds). Question-level pyKT files and positions (t >= 1, selectmask 1); validation
fold for early stopping; test file and window test file for the report.

"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ours")); sys.path.insert(0, str(HERE))
import kt1_gbdt as K  # noqa: E402
import kt15_infgram as K15  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("dataset"); ap.add_argument("model"); ap.add_argument("fold", type=int)
ap.add_argument("--prior", default="ig"); ap.add_argument("--text_emb", default=""); ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--K", type=int, default=8); ap.add_argument("--beta", type=float, default=5.0)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=None); ap.add_argument("--dropout", type=float, default=None)
# AKT only: what the backbone's concept slot holds. orig = the question's first KC (pyKT default, Rasch-style
# question = KC embedding + scalar difficulty); qid = the question id itself (one free embedding per question);
# one = a single shared concept (the backbone keeps only the scalar per-question difficulty).
ap.add_argument("--kc_mode", default="orig", choices=["orig", "qid", "one"])
# learning-curve test: keep a random share of the training rows (seeded); the population tables are then built from
# the kept rows only, and validation / test stay complete.
ap.add_argument("--train_frac", type=float, default=1.0)
# which groups of the 22 population features the plug-in head gets (decomposition of its gain): est = the 7 shrunk
# transition estimates (logit shift from q_t's difficulty), cnt = the 7 log counts of the transition keys,
# miss = the 7 missing-key flags, dif = q_t's training difficulty. Default: all.
ap.add_argument("--fe_groups", default="est,cnt,miss,dif")
ap.add_argument("--out", default=str(HERE / "kt_results"))
# --audit (default off): prefix-invariance audit of this re-implementation, at random initialisation (before training) and
# after training; results in <out>/audit_<dataset>_<model>_f<fold>.json. Checks on one test batch with a random cut u per
# row: (a) flip responses after u, (b) flip only the response at u, (c) flip responses before u (positive control, must
# change), (d) replace questions / concepts after u, (e) truncate the sequence after u + 2. A causal model keeps every
# prediction at positions <= u unchanged under (a), (d), (e) and the prediction at u under (b).
ap.add_argument("--audit", action="store_true")
ap.add_argument("--device", default="cuda"); ap.add_argument("--data_config", default="")
ap.add_argument("--no_test", action="store_true"); ap.add_argument("--max_train_rows", type=int, default=0)
# --kinds test: neither read nor score the window test file (its AUC is not used by the post-T analyses); default as kt17_more
ap.add_argument("--kinds", default="test,test_window", choices=["test,test_window", "test"])
a = ap.parse_args()
repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.datasets.que_data_loader import KTQueDataset  # noqa: E402
from pykt.models.akt import AKT  # noqa: E402
from pykt.models.qdkt import QDKTNet  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = a.device
dc = json.load(open(a.data_config or (repo / "configs" / "data_config.json")))[a.dataset]
assert a.model != "iekt" or a.prior == "none", "IEKT runs without a prior (--prior none)"
dpath = Path(dc["dpath"])
files = {"tv": dc["train_valid_file_quelevel"], "test": dc["test_file_quelevel"], "test_window": dc["test_window_file_quelevel"]}
KINDS = a.kinds.split(",")
if "test_window" not in KINDS:
    assert a.prior in ("none",) and not a.text_emb, "--kinds test is only for runs without a prior"
    del files["test_window"]
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


# ---------------------------------------------------------------- prior (dense per row, aligned with KTQueDataset rows)
rows = {k: K.parse(pd.read_csv(dpath / f), "question") for k, f in files.items()}
allr = rows["tv"] + rows["test"] + rows.get("test_window", [])
nq = max(int(max(r[1].max() for r in allr)) + 1, 1); ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1


def eval_positions(r_):
    c, q, kc, nkc, r, sm, f = r_
    out = []
    for t in range(len(c)):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            out.append(t)
    return out


def tables_from(rs):
    Kk, V = K15.ig_keys(rs, a.K)
    y = np.concatenate([r_[4][eval_positions(r_)] for r_ in rs]).astype(np.float64) if rs else np.zeros(0)
    return K15.ig_tables(Kk, V, y), K.te_tables(rs, ncon, nq)[1]


def dense_prior(rs, itabs, q_te):
    Kk, V = K15.ig_keys(rs, a.K)
    qt = np.concatenate([r_[1][eval_positions(r_)] for r_ in rs])
    F = K15.ig_lookup(itabs, Kk, V, q_te[qt], a.beta)
    p = np.clip(F[:, a.K - 1], 1e-4, 1 - 1e-4)
    lg = np.log(p / (1 - p))
    D = np.zeros((len(rs), max(len(r_[0]) for r_ in rs)), np.float32); k = 0
    for i, r_ in enumerate(rs):
        pos = eval_positions(r_)
        D[i, pos] = lg[k:k + len(pos)]; k += len(pos)
    assert k == len(lg)
    return D


tr_rows = [r for r in rows["tv"] if r[6] != a.fold]; va_rows = [r for r in rows["tv"] if r[6] == a.fold]
KEEP = None; N_TR = len(tr_rows)
if a.train_frac < 1:                # same rows in both arms (seeded), in file order, so they stay aligned with KTQueDataset
    KEEP = np.flatnonzero(np.random.default_rng(a.seed).random(len(tr_rows)) < a.train_frac)
    tr_rows = [tr_rows[i] for i in KEEP]
PR = {}; FE = {}
SPLITS = {"valid": va_rows, "test": rows["test"], "test_window": rows.get("test_window", [])}
if a.prior.startswith("pop"):
    # population transition memory of kt14 (7 keys, shrunk to q_t difficulty) with the KC-set similarity of kt12b
    import kt14_pairs2 as K14  # noqa: E402
    _argv = sys.argv; sys.argv = [_argv[0], str(dpath.parent), dpath.name]
    import kt12b_generic as G  # noqa: E402
    sys.argv = _argv
    G.set_gq(nq); S = G.sim_from("kc_q", nq)[1]
    lgt = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))

    def pop_tabs(rs):
        Kp, yp, _ = K14.keys(rs, S, nq)
        return K14.tables(Kp, yp), K.te_tables(rs, ncon, nq)[1]

    def pop_rows(rs, ptabs, q_te):
        Kp, _, qt = K14.keys(rs, S, nq)
        p0 = q_te[qt]; F = K14.lookup(ptabs, Kp, p0)
        miss = np.isnan(F[:, 0:14:2])
        pt = np.where(miss, p0[:, None], F[:, 0:14:2])
        X = np.hstack([lgt(pt) - lgt(p0)[:, None], F[:, 1:14:2], miss.astype(np.float32), lgt(p0)[:, None]]).astype(np.float32)
        return X

    def densify(rs, X):
        D = np.zeros((len(rs), max(len(r_[0]) for r_ in rs)) + X.shape[1:], np.float32); k = 0
        for i, r_ in enumerate(rs):
            pos = eval_positions(r_); D[i, pos] = X[k:k + len(pos)]; k += len(pos)
        assert k == len(X)
        return D

    full_p, full_q = pop_tabs(tr_rows)
    parts = []                      # training rows get out-of-fold tables (other inner folds)
    for inner in sorted(set(r[6] for r in tr_rows)):
        idx = [i for i, r in enumerate(tr_rows) if r[6] == inner]
        p_, q_ = pop_tabs([r for r in tr_rows if r[6] != inner])
        parts.append((idx, pop_rows([tr_rows[i] for i in idx], p_, q_)))
    Xb = [None] * len(tr_rows)      # back to tr_rows order
    for ix, X_ in parts:
        k = 0
        for i in ix:
            n_ = len(eval_positions(tr_rows[i])); Xb[i] = X_[k:k + n_]; k += n_
    Xtr = np.concatenate(Xb)
    Xev = {k: pop_rows(v, full_p, full_q) for k, v in SPLITS.items()}
    if a.fe_groups != "est,cnt,miss,dif":
        GCOL = {"est": range(0, 7), "cnt": range(7, 14), "miss": range(14, 21), "dif": range(21, 22)}
        cols = sorted(c for g_ in a.fe_groups.split(",") for c in GCOL[g_])
        Xtr = Xtr[:, cols]; Xev = {k: v[:, cols] for k, v in Xev.items()}
        log(f"plug-in feature groups {a.fe_groups}: {len(cols)} of 22 columns")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    if a.prior == "pop_lr":
        from sklearn.linear_model import LogisticRegression
        ytr = np.concatenate([r_[4][eval_positions(r_)] for r_ in tr_rows])
        lr_ = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, ytr)
        f = lambda X_: lr_.decision_function((X_ - mu) / sd).astype(np.float32)
        PR = {"train": densify(tr_rows, f(Xtr)), **{k: densify(SPLITS[k], f(Xev[k])) for k in SPLITS}}
        yv = np.concatenate([r_[4][eval_positions(r_)] for r_ in va_rows])
        log(f"pop_lr prior alone: valid AUC {roc_auc_score(yv, f(Xev['valid'])):.4f}")
    else:
        FE = {"train": densify(tr_rows, (Xtr - mu) / sd), **{k: densify(SPLITS[k], (Xev[k] - mu) / sd) for k in SPLITS}}
    log("population features built", Xtr.shape)
if a.text_emb:
    import json as _json
    emb = _json.load(open(a.text_emb, encoding="utf8"))
    dim = len(next(iter(emb.values())))
    Etxt = np.zeros((nq, dim), np.float32)
    for kq, v in emb.items():
        if int(kq) < nq:
            Etxt[int(kq)] = v
    Ec = Etxt - Etxt.mean(0)
    Ptxt = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:32].T).astype(np.float32)
    Ptxt /= Ptxt.std(0) + 1e-6
    def text_dense(rs):
        D = np.zeros((len(rs), max(len(r_[0]) for r_ in rs), 32), np.float32)
        for i, r_ in enumerate(rs):
            q = r_[1]; ok = q >= 0
            D[i, np.flatnonzero(ok)] = Ptxt[q[ok]]
        return D
    splits_rows = {"train": tr_rows, "valid": va_rows, "test": rows["test"], "test_window": rows["test_window"]}
    for k_, rs_ in splits_rows.items():
        T_ = text_dense(rs_)
        FE[k_] = np.concatenate([FE[k_][:, :T_.shape[1]], T_], -1) if k_ in FE else T_
    log("question text features added", FE["train"].shape)
if a.prior == "ig":
    full_tabs, full_qte = tables_from(tr_rows)
    D_tr = np.zeros((len(tr_rows), 200), np.float32)
    for inner in sorted(set(r[6] for r in tr_rows)):
        idx = [i for i, r in enumerate(tr_rows) if r[6] == inner]
        t_, q_ = tables_from([r for r in tr_rows if r[6] != inner])
        D_tr[idx] = dense_prior([tr_rows[i] for i in idx], t_, q_)
    PR = {"train": D_tr, "valid": dense_prior(va_rows, full_tabs, full_qte),
          "test": dense_prior(rows["test"], full_tabs, full_qte), "test_window": dense_prior(rows["test_window"], full_tabs, full_qte)}
    log("prior built")

# ---------------------------------------------------------------- data
mk = lambda f, folds: KTQueDataset(str(dpath / f), input_type=dc["input_type"], folds=folds, concept_num=dc["num_c"], max_concepts=dc["max_concepts"])
DS = {"train": mk(files["tv"], set(range(5)) - {a.fold}), "valid": mk(files["tv"], {a.fold}), "test": mk(files["test"], {-1})}
if "test_window" in KINDS:
    DS["test_window"] = mk(files["test_window"], {-1})
if KEEP is not None:
    n_full = len(DS["train"])
    assert n_full == N_TR, ("training rows of the dataset and of the parsed file differ", n_full, N_TR)
    DS["train"] = torch.utils.data.Subset(DS["train"], KEEP.tolist())
    log(f"train_frac {a.train_frac}: {len(KEEP)} of {n_full} training rows kept")
for k, ds in DS.items():
    if PR:
        assert len(ds) == PR[k].shape[0], (k, len(ds), PR[k].shape)
    if FE:
        assert len(ds) == FE[k].shape[0], (k, len(ds), FE[k].shape)


if a.max_train_rows:
    DS["train"] = torch.utils.data.Subset(DS["train"], list(range(min(a.max_train_rows, len(DS["train"])))))
    log(f"smoke: {len(DS['train'])} training rows")


class Idx(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i], i


# ---------------------------------------------------------------- model
if a.model == "qdkt":
    net = QDKTNet(num_q=dc["num_q"], num_c=dc["num_c"], emb_size=300, dropout=0.2).to(dev); lr = 1e-3
elif a.model in ("simplekt", "sparsekt"):                 # defaults of pyKT's wandb_<model>_train.py
    from pykt.models.simplekt import simpleKT
    from pykt.models.sparsekt import sparseKT
    kw = dict(n_question=dc["num_c"], n_pid=dc["num_q"], d_model=256, n_blocks=2, dropout=0.1, d_ff=256, final_fc_dim=256, final_fc_dim2=256,
              num_attn_heads=4, seq_len=200)
    net = (simpleKT(emb_type="qid", **kw) if a.model == "simplekt" else sparseKT(emb_type="qid_sparseattn", sparse_ratio=0.8, k_index=5, stride=1, **kw)).to(dev)
    lr = 1e-4
elif a.model == "dkt":
    from pykt.models.dkt import DKT
    net = DKT(dc["num_c"], 200, dropout=0.2).to(dev); lr = 1e-3
elif a.model == "sakt":
    from pykt.models.sakt import SAKT
    net = SAKT(dc["num_c"], 200, 256, 8, 0.2, num_en=1).to(dev); lr = 1e-3
elif a.model == "dtransformer":                        # defaults of pyKT's wandb_dtransformer_train.py (emb_type qid_cl)
    from pykt.models.dtransformer import DTransformer
    net = DTransformer(dc["num_c"], dc["num_q"], d_model=256, d_ff=256, num_attn_heads=8, n_know=16, n_blocks=4, dropout=0.3,
                       lambda_cl=0.1, proj=True, hard_neg=False, window=1, emb_type="qid_cl").to(dev); lr = 1e-3
elif a.model == "iekt":                                # defaults of pyKT's wandb_iekt_train.py
    from pykt.models.iekt import IEKT
    # pyKT's IEKT wrapper (QueBaseModel) overrides nn.Module.train() with its own fit loop, so the harness handles the
    # inner IEKTNet (net: parameters, state, eval/train mode) and calls the wrapper only for its loss and prediction
    iekt = IEKT(num_q=dc["num_q"], num_c=dc["num_c"], emb_size=64, max_concepts=dc["max_concepts"], lamb=40, n_layer=1,
                cog_levels=10, acq_levels=10, dropout=(0 if a.dropout is None else a.dropout), gamma=0.93, emb_type="qid", device=dev)
    net = iekt.model.to(dev); lr = 1e-3
else:
    n_concept = {"orig": dc["num_c"], "qid": dc["num_q"], "one": 1}[a.kc_mode]
    net = AKT(n_question=n_concept, n_pid=dc["num_q"], d_model=256, n_blocks=1, dropout=0.05, d_ff=256).to(dev); lr = 1e-4
assert a.kc_mode == "orig" or a.model == "akt", "--kc_mode applies to AKT only"
if (a.lr is not None or a.dropout is not None) and a.model not in ('iekt',):
    raise SystemExit("--lr/--dropout: this copy retunes only iekt (append 4 section 2.12a)")
if a.lr is not None:
    lr = a.lr
gamma = torch.nn.Parameter(torch.ones(1, device=dev))
head = None
if FE:
    head = torch.nn.Sequential(torch.nn.Linear(FE["train"].shape[2], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev)
params = list(net.parameters()) + ([gamma] if PR else []) + (list(head.parameters()) if head is not None else [])
opt = torch.optim.Adam(params, lr=lr)


def iekt_batch(d):
    """The dict pyKT's QueBaseModel.batch_to_device builds, restricted to the keys IEKT reads (cq, cc, cr, q)."""
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    return {"cq": torch.cat((d["qseqs"][:, 0:1], d["shft_qseqs"]), 1).long(),
            "cc": torch.cat((d["cseqs"][:, 0:1], d["shft_cseqs"]), 1).long(),
            "cr": torch.cat((d["rseqs"][:, 0:1], d["shft_rseqs"]), 1).float(),
            "q": d["qseqs"].long()}


def seeded(fn):
    """Run fn under a fixed seed without touching the training random stream (IEKT samples at prediction time)."""
    if a.model != "iekt":
        return fn()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev == "cuda" else []):
        torch.manual_seed(a.seed + 7)
        return fn()


def forward(d, idx, split):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    cq = torch.cat((d["qseqs"][:, 0:1], d["shft_qseqs"]), 1).long(); cr = torch.cat((d["rseqs"][:, 0:1], d["shft_rseqs"]), 1).long()
    cc = torch.cat((d["cseqs"][:, 0:1], d["shft_cseqs"]), 1).long()
    if a.model == "qdkt":
        y = net(cq, cc, cr, data={"qshft": d["shft_qseqs"]})["y"]; reg = 0.0
    elif a.model in ("simplekt", "sparsekt"):                # KC-level input: the question's first concept, as for AKT
        dd = {"qseqs": d["qseqs"].long(), "shft_qseqs": d["shft_qseqs"].long(), "rseqs": d["rseqs"].long(), "shft_rseqs": d["shft_rseqs"].long(),
              "cseqs": d["cseqs"][:, :, 0].clamp(min=0).long(), "shft_cseqs": d["shft_cseqs"][:, :, 0].clamp(min=0).long(),
              "masks": d["masks"], "smasks": d["smasks"]}
        out = net(dd)
        y = (out[0] if isinstance(out, tuple) else out)[:, 1:]; reg = 0.0
    elif a.model == "dkt":                                 # state after position t predicts the concept at t + 1
        c0 = cc[:, :, 0].clamp(min=0); r0 = cr.clamp(min=0)
        yall = net(c0, r0)
        y = (yall[:, :-1] * torch.nn.functional.one_hot(c0[:, 1:], dc["num_c"]).float()).sum(-1); reg = 0.0
    elif a.model == "sakt":
        c0 = cc[:, :, 0].clamp(min=0); r0 = cr.clamp(min=0)
        y = net(c0[:, :-1], r0[:, :-1], c0[:, 1:]); reg = 0.0
    elif a.model == "iekt":                             # pyKT's batch_to_device layout; responses stay float as in pyKT
        y = iekt.predict_one_step(iekt_batch(d), process=False); reg = 0.0
    elif a.model == "dtransformer":                     # as pyKT: padding enters as 0 (pyKT multiplies by the mask)
        c0 = cc[:, :, 0].clamp(min=0); r0 = cr.clamp(min=0); q0 = cq.clamp(min=0)
        if net.training:
            preds, reg = net.get_cl_loss(c0, r0, q0)       # contrastive + difficulty regulariser; BCE added below
        else:
            out = net.predict(c0, r0, q0); preds = torch.sigmoid(out[0]); reg = 0.0
        y = preds[:, 1:]
    else:
        main_c = cc[:, :, 0].clamp(min=0)
        if a.kc_mode == "qid":
            main_c = cq
        elif a.kc_mode == "one":
            main_c = torch.zeros_like(cq)
        y, reg = net(main_c, cr, cq); y = y[:, 1:]
    z = torch.logit(y.clamp(1e-5, 1 - 1e-5))
    if PR:
        pr = torch.tensor(PR[split][idx.numpy()][:, 1:], device=dev)
        z = z + gamma * pr[:, :z.shape[1]]
    if head is not None:
        fe = torch.tensor(FE[split][idx.numpy()][:, 1:], device=dev)
        z = z + head(fe[:, :z.shape[1]]).squeeze(-1)
    m = (d["masks"] & d["smasks"]).bool()
    return z, d["shft_rseqs"].float(), m, reg


def evaluate(split, keep=False):
    return seeded(lambda: _evaluate(split, keep))


def _evaluate(split, keep=False):
    net.eval(); P, Y, RO, PO = [], [], [], []
    with torch.no_grad():
        for d, idx in torch.utils.data.DataLoader(Idx(DS[split]), batch_size=int(os.environ.get("EVAL_BS", "128")), shuffle=False):  # EVAL_BS: memory only
            z, y, m, _ = forward(d, idx, split)
            P.append(torch.sigmoid(z)[m].cpu().numpy()); Y.append(y[m].cpu().numpy())
            if keep:                                   # row index in the split's file order, position t = shifted index + 1
                mm = m.cpu().numpy()
                RO.append(np.repeat(idx.numpy()[:, None], mm.shape[1], 1)[mm]); PO.append(np.tile(np.arange(1, mm.shape[1] + 1), (mm.shape[0], 1))[mm])
    net.train()
    p, y = np.concatenate(P), np.concatenate(Y)
    if keep:
        return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y), np.stack([np.concatenate(RO), np.concatenate(PO), p, y])
    return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y)


def audit_kt17(tag):
    net.eval()
    d, idx = next(iter(torch.utils.data.DataLoader(Idx(DS["test"]), batch_size=32, shuffle=False)))
    rng = np.random.default_rng(0)
    m = d["masks"].bool()
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    lens = vf.sum(1).numpy(); B, L = vf.shape
    u = np.array([rng.integers(2, l - 2) if l >= 6 else -1 for l in lens])
    pos = torch.arange(L)[None, :].expand(B, L); ut = torch.tensor(u)[:, None]; has = torch.tensor(u >= 0)[:, None]
    after = (pos > ut) & vf & has; at = (pos == ut) & vf & has; before = (pos < ut) & vf & has

    def full(dd, k):
        return torch.cat((dd[k][:, 0:1], dd["shft_" + k]), 1).clone()

    def put(dd, k, f):
        dd[k] = f[:, :-1].to(dd[k].dtype); dd["shft_" + k] = f[:, 1:].to(dd["shft_" + k].dtype)

    def flip(mask):
        dd = dict(d); r = full(d, "rseqs"); r[mask] = 1 - r[mask]; put(dd, "rseqs", r); return dd

    def new_q(mask):
        dd = dict(d); q = full(d, "qseqs"); c = full(d, "cseqs")
        src = torch.nonzero(vf.reshape(-1)).squeeze(1); pick = src[torch.randint(len(src), (int(mask.sum()),), generator=torch.Generator().manual_seed(0))]
        q[mask] = q.reshape(-1)[pick]; c[mask] = c.reshape(-1, c.shape[-1])[pick] if c.dim() == 3 else c.reshape(-1)[pick]
        put(dd, "qseqs", q); put(dd, "cseqs", c); return dd

    def trunc():
        dd = dict(d); cut = (pos > ut + 2) & has
        for k in ("qseqs", "cseqs", "rseqs"):
            f = full(d, k); f[cut] = 0; put(dd, k, f)
        dd["masks"] = d["masks"].bool() & ~cut[:, 1:]; dd["smasks"] = d["smasks"].bool() & ~cut[:, 1:]
        return dd
    with torch.no_grad():
        P = lambda dd: seeded(lambda: torch.sigmoid(forward(dd, idx, "test")[0]).cpu())
        y0 = P(d); ya = P(flip(after)); yb = P(flip(at)); yc = P(flip(before)); yd = P(new_q(after)); ye = P(trunc())
    sp = pos[:, 1:]; upto = (sp <= ut) & has & m; at_u = (sp == ut) & has
    mx = lambda yy, sel: float((yy - y0).abs()[sel].max()) if sel.any() else None
    r_ = {"tag": tag, "rows": int((u >= 0).sum()), "a_future_flip": mx(ya, upto), "b_label_flip": mx(yb, at_u),
          "c_control_share_changed": float(((yc - y0).abs()[at_u] > 1e-6).float().mean()) if at_u.any() else None,
          "d_future_questions": mx(yd, upto), "e_truncate_future": mx(ye, upto)}
    r_["causal"] = all(v is not None and v < 1e-6 for v in (r_["a_future_flip"], r_["b_label_flip"], r_["d_future_questions"], r_["e_truncate_future"]))
    net.train(); log("audit " + json.dumps(r_)); return r_


AUD = [audit_kt17("random_init")] if a.audit else []
best, bad, best_state = -1, 0, None
EPS = []
for ep in range(a.epochs):
    te = time.time()
    for d, idx in torch.utils.data.DataLoader(Idx(DS["train"]), batch_size=64, shuffle=True):
        if a.model == "iekt":                                # pyKT's IEKT objective (BCE + lamb x policy-gradient terms)
            loss = iekt.train_one_step(iekt_batch(d), process=False)[1]
        else:
            z, y, m, reg = forward(d, idx, "train")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z[m], y[m]) + reg
        opt.zero_grad(); loss.backward()
        if a.model == "dtransformer":                        # as pyKT's train_model for this model
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    t_train = time.time() - te
    auc, acc, _ = evaluate("valid")
    EPS.append({"epoch": ep + 1, "valid_auc": auc, "train_s": t_train, "epoch_s": time.time() - te})
    log(f"epoch {ep + 1}: valid AUC {auc:.4f} ({t_train:.0f}s train, {time.time() - te:.0f}s with validation)" + (f" gamma {gamma.item():.3f}" if PR else ""))
    if auc > best + 1e-4:
        best, bad = auc, 0
        best_state = ({k: v.detach().clone() for k, v in net.state_dict().items()}, gamma.detach().clone(),
                      None if head is None else {k: v.detach().clone() for k, v in head.state_dict().items()})
    else:
        bad += 1
        if bad >= a.patience:
            break
net.load_state_dict(best_state[0]); gamma.data = best_state[1]
if head is not None:
    head.load_state_dict(best_state[2])
if a.audit:
    AUD.append(audit_kt17("trained"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(AUD, open(Path(a.out) / f"audit_{a.dataset}_{a.model}_f{a.fold}.json", "w"), indent=1)
if a.no_test:
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
    peak_r = torch.cuda.max_memory_reserved() / 2 ** 30 if dev == "cuda" else None
    smoke = {"dataset": a.dataset, "model": a.model, "fold": a.fold, "device": dev, "train_rows": len(DS["train"]),
             "valid_rows": len(DS["valid"]), "epochs": EPS, "peak_gpu_gb_allocated": peak, "peak_gpu_gb_reserved": peak_r,
             "audit": AUD}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(smoke, open(Path(a.out) / f"smoke_{a.dataset}_{a.model}_f{a.fold}.json", "w"), indent=1)
    log("smoke done (no test scoring): " + json.dumps({k: smoke[k] for k in ("train_rows", "valid_rows", "peak_gpu_gb_allocated", "peak_gpu_gb_reserved")}))
    sys.exit(0)
res = {"dataset": a.dataset, "model": a.model, "prior": a.prior, "fold": a.fold, "valid_auc": best, "tune_lr": lr, "tune_dropout": a.dropout,
       "kc_mode": a.kc_mode, "max_epochs": a.epochs, "epochs_run": ep + 1, "train_frac": a.train_frac,
       "fe_groups": a.fe_groups}
for split in KINDS:
    auc, acc, n = evaluate(split)
    res[split] = {"auc": auc, "acc": acc, "n": n}
log(json.dumps(res))
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(res, open(Path(a.out) / f"plugin_{a.dataset}_{a.model}_{a.prior}{a.tag}_f{a.fold}.json", "w"))
if a.save_pred:                                         # per-position predictions in the (row, position, p, y) layout of the boosters
    pdir = Path(a.out) / "plugin_pred"; pdir.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "test"):
        np.save(pdir / f"{a.dataset}_{a.model}_{a.prior}{a.tag}_{split}_fold{a.fold}.npy", evaluate(split, keep=True)[3])
    log("predictions saved")
