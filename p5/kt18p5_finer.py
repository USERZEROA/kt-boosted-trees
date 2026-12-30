"""Public copy. Arguments are <data directory> <dataset> <FINER checkout> <fold> --variant fixed --oof --out <private directory>.
FINER is not bundled: clone https://github.com/hyLiu1994/FINER (commit cdc5dc6684cec30cd1f531a5f8416be0b196c994). The study's
own script contained a rewritten copy of FINER's search_in_4. This copy switches off the one condition that the rewrite
removed, in memory and after checking the SHA-256 of Utils/LearningPatternTrie.py, so that no upstream code is redistributed.

FINER (Liu et al., arXiv 2508.08019, official code) as a baseline under the pyKT question-level protocol.

FINER is used unchanged (its model, trie and training loop, imported from its folder); only the data and evaluation
are adapted to pyKT: the rows of train_valid_sequences_quelevel.csv (folds != f) train it, fold f is the validation set
for early stopping, test_sequences_quelevel.csv is the test set; items are question ids; every evaluated position is
t >= 1 with selectmask 1 (position 0 of a row is never scored); all test rows are scored (FINER's own loop drops the last
incomplete batch). Settings follow its README command: --model_type FINER-DKT --num_learningpattern 2
--num_followup_attempts 2, other defaults of its get_parser (Adagrad lr 0.01, wd 5e-5, batch 128, ...).

--variant fixed: the follow-up-trend lookup at position t is made strictly causal. In the official search_in_4 the
decision to reuse the previous lookup ("same (question, answer) as the two previous steps") reads the answer at t,
i.e. the label being predicted; the fixed variant always looks up with the pattern up to t-1 (same trie, same model).

  --save_pred   per-position predictions [row, position, p, y] of the validation fold and of every --kinds file; only the
                scored positions (t >= 1, selectmask 1, real question and answer), i.e. the keys of the other models'
                prediction files: row = row of the file (validation: row among the fold's validation rows in file
                order). Written to <out>/finer_pred/<dataset>_finer_<variant>[_oof]<tag>_<split>_fold<fold>.npy.
                The validation predictions are those of the epoch whose state is kept (best validation AUC).
  --kinds test  test files to score: comma list of <kind>_sequences_quelevel.csv (default test, the file the base wrapper reads)
  --no_test     no test file is scored or saved (smoke runs: time and memory only). The question ids of the --kinds files
                are still read, so the model has the same size as in the full run; the audit then uses validation rows.
  prefix audit  at random initialisation and again after training (state of the best epoch), on up to --audit_rows rows
                of the audited split (the first --kinds file; validation rows with --no_test), one scored position t per
                row drawn with numpy default_rng(0). Follow-up trends are always recomputed from the (perturbed) rows
                with the same trie as the reported predictions. Every prediction at positions <= t of the row must stay
                within 1e-6 when
                  future_flip   the answers at all positions > t are flipped;
                  current_flip  the answer at t (the label) is flipped;
                  truncate      the row is cut after t (later positions set to padding);
                  own_rows      the answers in every other row of the same learner (uid) in the split are flipped
                                (all predictions of the queried row are checked);
                and the trie sources must not contain an audited learner (uid overlap 0: training rows vs the audited
                split; with --oof every inner fold vs the other training folds). Positive controls (the audit must
                detect them):
                  past          flipping the answer at t - 1 moves p_t in at least half of the rows;
                  insample      with tries built from the audited rows themselves (their own answers inside, the leak
                                that the training-only / out-of-fold tries prevent), flipping the answer at t moves p_t
                                in at least one row.
  resources     phase times, per-epoch times, peak GPU memory (torch max allocated / reserved: of the random-init audit,
                of training incl. the per-epoch validation predictions, and of everything after the init audit), peak
                host RSS. The CUDA cache is emptied after the random-init audit, so training starts from an empty cache.
                PYTORCH_CUDA_ALLOC_CONF defaults to expandable_segments:True (allocator only, no numerical effect).
  The audit, the resources, the SHA-256 of this file and of the FINER folder (directory hash: SHA-256 over the sorted
  lines "<relative path>\t<SHA-256>" of all files outside __pycache__ folders) go to
  <out>/finer_<dataset>_<variant>[_oof]_f<fold><tag>_audit.json, which holds no AUC; AUCs stay in the base wrapper JSON.
  Other changes: no bytecode is written (the FINER folder is never modified); predict() fills the last batch by
  wrapping around to the first rows (identical to the base wrapper whenever the split has at least as many rows as the padding,
  as every real split has; needed for the small audit batches); --diag also prints phase times and peak host RSS.
Frozen configuration (append 4, section 2.10): FINER-DKT, 2 learning patterns, 2 follow-up attempts, Adagrad lr 0.01,
wd 5e-5, batch 128, at most 60 epochs, patience 10, --variant fixed --oof --seed 1 (kt18's seed, reported as seed 0).
"""
import argparse
import ast
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # allocator only: less fragmentation
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("finer"); ap.add_argument("fold", type=int)
ap.add_argument("--variant", required=True, choices=["official", "fixed"]); ap.add_argument("--model_type", default="FINER-DKT")
ap.add_argument("--max_epochs", type=int, default=60); ap.add_argument("--diag", action="store_true")
ap.add_argument("--oof", action="store_true"); ap.add_argument("--subset", type=int, default=0); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--tag", default=""); ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--kinds", default="test"); ap.add_argument("--no_test", action="store_true")
ap.add_argument("--audit_rows", type=int, default=200)
A = ap.parse_args()
KINDS = [k for k in A.kinds.split(",") if k]
TOL = 1e-6


def dir_sha256(root):
    """Directory hash: SHA-256 over the sorted lines '<relative path>\\t<file SHA-256>\\n' of every regular file of the
    folder; files inside __pycache__ folders are left out."""
    root = Path(root).resolve(); lines = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if p.is_file() and "__pycache__" not in rel.parts:
            lines.append(f"{rel.as_posix()}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    lines.sort()
    return hashlib.sha256("".join(lines).encode()).hexdigest(), len(lines)


FINER_HASH, FINER_NFILES = dir_sha256(A.finer)
SELF_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.dont_write_bytecode = True                    # importing FINER's modules must not write into its folder
sys.path.insert(0, str(Path(A.finer).resolve()))
import Utils.LearningPatternTrie as LPT  # noqa: E402
from Utils.run import run_one_epoch  # noqa: E402
from Utils.utils import model_select, optim_select  # noqa: E402

if A.variant == "fixed":
    def search_causal(self, seq, similar_user, future_sequence, question_num):
        """search_in_4 of the FINER checkout without the reuse of the previous lookup; the checkout is not changed."""
        if not hasattr(search_causal, "target"):
            source = Path(LPT.__file__); content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != "2e9a0b42c8a45a79db7194e403c56e0727ccd7c8ea7e718e16c1a9aecdf66260":
                raise SystemExit("Utils/LearningPatternTrie.py differs from the version used in the study")
            method, = [x for x in ast.walk(ast.parse(content)) if isinstance(x, ast.FunctionDef) and x.name == "search_in_4"]
            reuse, = [x for x in ast.walk(method) if isinstance(x, ast.If) and x.lineno == 164]
            if reuse.orelse or not isinstance(reuse.body[-1], ast.Continue):
                raise SystemExit("unexpected code at line 164 of Utils/LearningPatternTrie.py")
            reuse.test = ast.copy_location(ast.Constant(value=False), reuse.test)
            scope = vars(LPT).copy()
            exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec", dont_inherit=True), scope)
            search_causal.target = scope["search_in_4"]
        return search_causal.target(self, seq, similar_user, future_sequence, question_num)

    LPT.LearningPatternTrie.search_in_4 = search_causal

t0 = time.time()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
STEM = f"{A.dataset}_{A.variant}{'_oof' if A.oof else ''}_f{A.fold}{A.tag}"
RES = {"script": "p5/kt18p5_finer.py", "script_sha256": SELF_SHA, "finer_dir": str(Path(A.finer).resolve()),
       "finer_dir_sha256": FINER_HASH, "finer_dir_files": FINER_NFILES, "args": vars(A), "phases_s": {}, "epoch_s": []}


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2       # Linux: KB


def phase(name, since):
    RES["phases_s"][name] = round(time.time() - since, 1)
    return time.time()


log(f"kt18p5_finer.py sha256 {SELF_SHA}; FINER folder {Path(A.finer).resolve()} dir-sha256 {FINER_HASH} ({FINER_NFILES} files)")
d = Path(A.data_dir) / A.dataset
tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv")
tests = {k: pd.read_csv(d / f"{k}_sequences_quelevel.csv", usecols=["questions"] if A.no_test else None) for k in KINDS}
arr = lambda s: np.array([int(x) for x in str(s).split(",")])
nq = 1 + max(max(arr(s).max() for s in df["questions"]) for df in [tv] + list(tests.values()))
L = 200


def encode(df):
    """FINER arrays: q = question id + 1 (0 = padding), qa = q + response * n_question; plus the scoring mask."""
    Q = np.zeros((len(df), L)); QA = np.zeros((len(df), L)); M = np.zeros((len(df), L), bool)
    for i, (qs, rs, sm) in enumerate(zip(df["questions"], df["responses"], df["selectmasks"])):
        q, r, s = arr(qs), arr(rs), arr(sm)
        ok = (q >= 0) & (r >= 0)
        n = len(q)
        Q[i, :n] = np.where(ok, q + 1, 0); QA[i, :n] = np.where(ok, q + 1 + r.clip(0) * nq, 0)
        M[i, 1:n] = (s[1:] == 1) & ok[1:]
    return Q, QA, M


tr_df, va_df = tv[tv["fold"] != A.fold], tv[tv["fold"] == A.fold]
if A.subset:
    tr_df, va_df = tr_df.sample(A.subset, random_state=0), va_df.sample(min(len(va_df), max(64, A.subset // 4)), random_state=0)
(Qtr, QAtr, _), (Qva, QAva, Mva) = encode(tr_df), encode(va_df)
ENC = {} if A.no_test else {k: encode(v) for k, v in tests.items()}
log(f"{A.dataset} fold {A.fold}: n_question {nq}, rows train {len(Qtr)} valid {len(Qva)} "
    + ", ".join(f"{k} {len(v[0])} (scored positions {int(v[2].sum())})" for k, v in ENC.items()) + (" (no test)" if A.no_test else ""))
RES.update({"n_question": int(nq), "rows": {"train": len(Qtr), "valid": len(Qva), **{k: len(v[0]) for k, v in ENC.items()}},
            "scored_positions": {"valid": int(Mva.sum()), **{k: int(v[2].sum()) for k, v in ENC.items()}}})


params = argparse.Namespace(gpu=0, seed=A.seed, model_type=A.model_type, max_iter=A.max_epochs, maxgradnorm=50.0, date="00_00", optim="Adagrad",
                            wd=5e-5, init_lr=0.01, lr_decay=0, momentum=0.9, generate_followup_trends=1, num_learningpattern=2,
                            num_followup_attempts=2, batch_size=A.batch, q_embed_dim=50, qa_embed_dim=200, final_fc_dim=100, memory_size=20,
                            vis_pred=0, record_result_over_timestamp_test=0, test_differentpattern=0, n_question=int(nq), seqlen=L,
                            dataset_type=A.dataset, datascalability=1, num_train_test_valid=-1)
torch.manual_seed(A.seed); np.random.seed(A.seed)
ts_ = time.time()
trie = LPT.get_LearningPatternTrie(QAtr, params)                  # FINER builds the trie from the training rows only
ts_ = phase("trie", ts_)


def fpt(QA, trie=trie):
    """FINER's follow-up trends. Adapter: FINER embeds floor(10 * log2(frequency)); with question ids many patterns have
    no follow-up in the training rows (frequency 0 -> log2 = -inf -> invalid index, a CUDA assert). Such entries get
    frequency 1, i.e. index 0 = FINER's own padding embedding ("no information"); their probabilities stay 0."""
    out = list(LPT.load_followup_trend(trie, QA, 2, 2, int(nq)))
    w = out[0]; z = w.sum(-1) == 0
    w[..., 0] = np.where(z, 1, w[..., 0])
    return out


F_va = fpt(QAva)
F_x = {k: fpt(v[1]) for k, v in ENC.items()}
ts_ = phase("followup_valid_test", ts_)
if A.oof:
    # out-of-fold follow-up trends for the training rows: each inner fold is looked up in a trie built from the other
    # training folds, so a row never reads its own future answers (FINER's own code builds one trie from all training
    # rows and looks the training rows up in it)
    inner = tr_df["fold"].to_numpy()
    F_tr = [None] * 4
    for k in np.unique(inner):
        tk = LPT.get_LearningPatternTrie(QAtr[inner != k], params)
        part = fpt(QAtr[inner == k], tk)
        for j in range(4):
            if F_tr[j] is None:
                F_tr[j] = np.zeros((len(QAtr),) + part[j].shape[1:], part[j].dtype)
            F_tr[j][inner == k] = part[j]
else:
    F_tr = fpt(QAtr)
ts_ = phase("followup_train" + ("_oof" if A.oof else ""), ts_)
log("follow-up trends computed")
RES["host_rss_gb_after_trends"] = round(rss_gb(), 2)
if A.diag:
    for nm, F_ in [("train", F_tr), ("valid", F_va)] + list(F_x.items()):
        w = F_[0].astype(np.float64).sum(-1); fi = np.floor(np.log2(np.maximum(w, 1e-12)) * 10)
        print(nm, "shapes", [x.shape for x in F_], "freq-index min/max", fi.min(), fi.max(), "dep min/max", F_[2].min(), F_[2].max(),
              "p min/max", F_[1].min(), F_[1].max(), "zero-sum share", float((w == 0).mean()), flush=True)
    print("Q max", max([Qtr.max(), Qva.max()] + [v[0].max() for v in ENC.values()]), "QA max",
          max([QAtr.max(), QAva.max()] + [v[1].max() for v in ENC.values()]), "n_question", nq)
    print("diag resources", json.dumps({"phases_s": RES["phases_s"], "peak_host_rss_gb": round(rss_gb(), 2),
                                        "train_positions": int((QAtr > 0).sum())}), flush=True)
    raise SystemExit
torch.cuda.set_device(0)
model = model_select(params); model.init_embeddings(); model.cuda()
opt = optim_select(params, model)


@torch.no_grad()
def predict(Q, QA, F):
    model.eval(); B = params.batch_size; n = len(Q); out = np.zeros((n, L), np.float32)
    for s in range(0, n, B):
        e = min(s + B, n)
        ix = np.arange(s, s + B) % n                       # fill the last batch with real rows from the start (outputs dropped)
        q = torch.LongTensor(Q[ix]).cuda(); qa = torch.LongTensor(QA[ix]).cuda()
        f = [torch.LongTensor(F[0][ix]).cuda(), torch.FloatTensor(F[1][ix]).cuda(), torch.LongTensor(F[2][ix]).cuda(), torch.LongTensor(F[3][ix]).cuda()]
        tgt = torch.zeros(B * L, 1).cuda()
        res = model.forward(q, qa, f, tgt, -1)
        out[s:e] = res[3][1].detach().cpu().numpy()[: e - s]
    return out


def score(P, QA, M):
    y = (QA[M] > nq).astype(int); p = P[M]
    return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), int(M.sum())


# ---------------------------------------------------------------- prefix audit (no AUC is computed here)
def flip(QA, mask):
    """flip the answers at the real positions of mask (qa = q + 1 + r * nq)"""
    out = QA.copy(); m = mask & (out > 0); cor = out > nq
    out[m & cor] -= nq; out[m & ~cor] += nq
    return out


def uid_overlaps(split_uids):
    if "uid" not in tv.columns or split_uids is None:
        return None
    tr_u = set(tr_df["uid"].tolist()); out = {"train_vs_audited_split": len(tr_u & set(split_uids))}
    if A.oof:
        inner = tr_df["fold"].to_numpy(); uu = tr_df["uid"].to_numpy()
        out["oof_inner_vs_other_training_folds"] = int(sum(len(set(uu[inner == k]) & set(uu[inner != k])) for k in np.unique(inner)))
    return out


if A.no_test or not ENC:                           # audited split: the first --kinds file, else the validation rows
    AUD = ("valid", (Qva, QAva, Mva), va_df["uid"].to_numpy() if "uid" in va_df.columns else None)
else:
    _u = pd.read_csv(d / f"{KINDS[0]}_sequences_quelevel.csv", usecols=["uid"]) if "uid" in tv.columns else None
    AUD = (KINDS[0], ENC[KINDS[0]], _u["uid"].to_numpy() if _u is not None else None)


def audit(stage):
    split, (Q, QA, M), uids = AUD
    ta = time.time(); rng = np.random.default_rng(0)
    cand = np.flatnonzero(M.any(1))
    rows = np.sort(rng.choice(cand, min(A.audit_rows, len(cand)), replace=False))
    tpos = np.array([rng.choice(np.flatnonzero(M[i])) for i in rows])
    n = len(rows); ar = np.arange(L); ri = np.arange(n)
    Qs, QAs = Q[rows], QA[rows]
    upto = (ar[None, :] <= tpos[:, None]) & (Qs > 0)
    after = ar[None, :] > tpos[:, None]; at = ar[None, :] == tpos[:, None]; prev = ar[None, :] == (tpos - 1)[:, None]
    P0 = predict(Qs, QAs, fpt(QAs))

    def dmax(P1, mask):
        x = np.abs(P1.astype(np.float64) - P0)[mask]
        return float(x.max()) if x.size else 0.0
    r = {"stage": stage, "split": split, "rows": int(n), "tol": TOL}
    QA1 = flip(QAs, after); r["future_flip_max_dp"] = dmax(predict(Qs, QA1, fpt(QA1)), upto)
    QA2 = flip(QAs, at); r["current_flip_max_dp"] = dmax(predict(Qs, QA2, fpt(QA2)), upto)
    Q3, QA3 = Qs.copy(), QAs.copy(); Q3[after] = 0; QA3[after] = 0
    r["truncate_max_dp"] = dmax(predict(Q3, QA3, fpt(QA3)), upto)
    # the learner's other rows in the split (not themselves audited) flipped; predictions of the audited rows checked
    if uids is not None:
        mine = set(rows.tolist()); want = set(uids[rows].tolist())
        others = np.array(sorted(i for i in np.flatnonzero(np.isin(uids, list(want))) if i not in mine), np.int64)[:400]
        allr = np.concatenate([rows, others]); pos_aud = np.arange(n)
        Qa, QAa = Q[allr], QA[allr]
        QAo = QAa.copy(); QAo[n:] = flip(QAa[n:], np.ones_like(QAa[n:], bool))
        Pa = predict(Qa, QAa, fpt(QAa)); Po = predict(Qa, QAo, fpt(QAo))
        x = np.abs(Po[pos_aud].astype(np.float64) - Pa[pos_aud])[Qs > 0]
        r["own_rows_flipped"] = int(len(others)); r["own_rows_max_dp"] = float(x.max()) if x.size else 0.0
    else:
        r["own_rows_flipped"] = None; r["own_rows_max_dp"] = None
    r["uid_overlap"] = uid_overlaps(uids)
    # positive controls
    QA5 = flip(QAs, prev); d5 = np.abs(predict(Qs, QA5, fpt(QA5)).astype(np.float64) - P0)[ri, tpos]
    r["pc_past_share_changed"] = float((d5 > TOL).mean())
    tin0 = LPT.get_LearningPatternTrie(QAs, params); tin1 = LPT.get_LearningPatternTrie(QA2, params)
    d6 = np.abs(predict(Qs, QA2, fpt(QA2, tin1)).astype(np.float64) - predict(Qs, QAs, fpt(QAs, tin0)))[ri, tpos]
    r["pc_insample_rows_changed"] = int((d6 > TOL).sum())
    checks = {"future_flip": r["future_flip_max_dp"] <= TOL, "current_flip": r["current_flip_max_dp"] <= TOL,
              "truncate": r["truncate_max_dp"] <= TOL,
              "own_rows": r["own_rows_max_dp"] is None or r["own_rows_max_dp"] <= TOL,
              "uid_overlap": r["uid_overlap"] is None or all(v == 0 for v in r["uid_overlap"].values()),
              "pc_past": r["pc_past_share_changed"] >= 0.5, "pc_insample": r["pc_insample_rows_changed"] >= 1}
    r["checks"] = checks; r["pass"] = bool(all(checks.values())); r["seconds"] = round(time.time() - ta, 1)
    log(f"prefix audit ({stage}, {split}, {n} rows): {'PASS' if r['pass'] else 'FAIL'} "
        + " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in checks.items()))
    return r


def gpu_peak():
    return {"allocated": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2), "reserved": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)}


RES["audit"] = [audit("random_init")]
RES["peak_gpu_gb_init_audit"] = gpu_peak()
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()   # training starts from an empty cache, as in the base wrapper
ts_ = time.time()
best, bad, best_state, Pva_best, best_ep = -1, 0, None, None, 0
for ep in range(A.max_epochs):
    te_ = time.time()
    tl, tacc, tauc, _ = run_one_epoch("train", model, params, [Qtr, QAtr], F_tr, optimizer=opt)
    Pva = predict(Qva, QAva, F_va)
    auc, acc, _ = score(Pva, QAva, Mva)
    log(f"epoch {ep + 1}: train loss {tl:.4f} train AUC {tauc:.4f} | valid AUC {auc:.4f} | valid pred mean {Pva[Mva].mean():.3f} sd {Pva[Mva].std():.3f}")
    RES["epoch_s"].append(round(time.time() - te_, 1))
    if auc > best + 1e-4:
        best, bad, best_state, Pva_best, best_ep = auc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}, Pva.copy(), ep + 1
    else:
        bad += 1
        if bad >= A.patience:
            break
ts_ = phase("training", ts_)
RES["epochs_run"] = len(RES["epoch_s"]); RES["best_epoch"] = best_ep; RES["peak_gpu_gb_training"] = gpu_peak()
model.load_state_dict(best_state)
res = {"dataset": A.dataset, "fold": A.fold, "variant": A.variant + ("+oof" if A.oof else ""), "model_type": A.model_type, "valid_auc": best}
PX = {}
for kind, (Qk, QAk, Mk) in ENC.items():
    PX[kind] = predict(Qk, QAk, F_x[kind])
    auc, acc, n = score(PX[kind], QAk, Mk)
    if kind == "test":
        res.update({"test_auc": auc, "test_acc": acc, "n_test_positions": n})
    else:
        res.update({f"{kind}_auc": auc, f"{kind}_acc": acc, f"n_{kind}_positions": n})
if "test" in ENC:
    Qte, QAte, Mte = ENC["test"]
    # future-leak check on test rows: flip the answer at a random scored position t and see whether p_t moves
    rng = np.random.default_rng(0); rows = rng.choice(len(Qte), min(200, len(Qte)), replace=False)
    QA2 = QAte[rows].copy(); ts = []
    for k, i in enumerate(rows):
        cand = np.flatnonzero(Mte[i])
        if len(cand):
            t = rng.choice(cand); ts.append((k, t))
            QA2[k, t] = QA2[k, t] - nq if QA2[k, t] > nq else QA2[k, t] + nq
    F2 = fpt(QA2)
    P1, P2 = predict(QAte[rows] * 0 + Qte[rows], QAte[rows], fpt(QAte[rows])), predict(Qte[rows], QA2, F2)
    dp = np.array([abs(P2[k, t] - P1[k, t]) for k, t in ts])
    res.update({"label_flip_share_changed": float((dp > 1e-6).mean()), "label_flip_max_dp": float(dp.max())})
if A.no_test:
    res["no_test"] = True
log(json.dumps(res))
json.dump(res, open(OUT / f"finer_{STEM}.json", "w"), indent=1)
if A.save_pred:                                    # (row, position, p, y) layout of the other models' prediction files
    pdir = OUT / "finer_pred"; pdir.mkdir(parents=True, exist_ok=True)
    pstem = f"{A.dataset}_finer_{A.variant}{'_oof' if A.oof else ''}{A.tag}"

    def keyed(P, QA, M):
        ro, po = np.nonzero(M)                     # rows in file order, positions ascending
        return np.stack([ro, po, P[ro, po], (QA[ro, po] > nq).astype(np.float32)])
    np.save(pdir / f"{pstem}_valid_fold{A.fold}.npy", keyed(Pva_best, QAva, Mva))
    for kind, (Qk, QAk, Mk) in ENC.items():
        np.save(pdir / f"{pstem}_{kind}_fold{A.fold}.npy", keyed(PX[kind], QAk, Mk))
    log("predictions saved")
RES["audit"].append(audit("trained"))
RES["audit_pass"] = bool(all(a_["pass"] for a_ in RES["audit"]))
RES["peak_gpu_gb"] = gpu_peak()                    # since training started: training, prediction, trained audit
RES["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
RES["peak_host_rss_gb"] = round(rss_gb(), 2); RES["total_s"] = round(time.time() - t0, 1)
RES["finer_dir_sha256_at_end"] = dir_sha256(A.finer)[0]
json.dump(RES, open(OUT / f"finer_{STEM}_audit.json", "w"), indent=1)
log(f"audit {'PASS' if RES['audit_pass'] else 'FAIL'}; peak GPU {RES['peak_gpu_gb']} GB, peak host RSS {RES['peak_host_rss_gb']} GB; "
    f"FINER folder unchanged: {RES['finer_dir_sha256_at_end'] == FINER_HASH}")
