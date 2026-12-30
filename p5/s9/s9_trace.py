"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

Paper 5 S9 (DBE-KT22): the post-freeze trace of append 3 sections 12.2-12.4 (plan 修27, 修28, SH54, SH102, XC-M5,
AC10 L15) with the rules append 5c section 3 adds before this script is stamped (修34, 修35, 修36, SH113, SH124).
It computes no AUC and no difference between models; it writes the eligibility table that link_s9.sh and s9_extra.py
read (append 3, 12.3 and 15). Nothing here changes a framework file, a fit or a prediction file.

Subcommands (all write owner-only files under <private root>/trace; stdout carries status lines and hashes only):
  replay STATE.pt [STATE.pt ...]   one child process per state file (neural fits). Device rules of 12.2: IEKT on an
        RTX A5000 or the card type of its fit, DTransformer on an RTX A6000 or RTX PRO 6000, the other neural models on
        the card type of their fit or on the CPU; the rule is checked from the state and the replay device and recorded.
        In the child the framework runs from its recorded argv with --epochs 1 and --out in the trace directory (the
        framework cannot reach its scoring code without a training loop; that one epoch is thrown away). In the child
        sklearn.metrics.roc_auc_score and accuracy_score are replaced by a function returning the constant 0.5 before
        the framework is loaded, so no AUC or ACC of the one-epoch model (or of the saved weights) is computed, logged
        or written (the framework's own result JSON and log carry 0.5). When it is
        about to write its test file, the saved weights (every module state_dict and top-level tensor of the state,
        CoKT's peer states included) are loaded, the plug-in side arrays are compared with the saved ones and replaced
        by them, and then, on the saved weights only:
          ledger replay  the framework's evaluate("test") is re-run twice with `forward` wrapped (s9_ledger) and the
                         keys, time steps, question and first-KC channels, labels and scores are compared with the raw
                         capture of the fit: "exact" (float32 bit-identical), "within_tol" (<= 1e-5) or "exceeds";
          strict replay  the strict export route of the fit (s9_ledger._strict_neural: test_window slot, or CoKT's
                         temporary test split) is re-run and compared with the strict capture the same way;
          audits         forbidden inputs (eligibility conditions, 12.2 / 12.3): flipping the answer at t, flipping
                         every answer after t, changing the question (and its KC) at t + 1, or the side vector of a
                         plug-in head at t + 1, leaves every score at positions <= t unchanged; changing the question
                         at t leaves every score before t unchanged; flipping the answers of the other learners of a
                         batch leaves a learner's scores unchanged (AC10 L15). "Unchanged" means bit-identical when the
                         two capture runs were identical, else within 1e-5 (reported);
          probes         diagnostics only (SH102): another target question at t (different first KC; same first KC
                         when one exists), another first KC at t, the side vector at t, flipped earlier answers:
                         share of keys whose score changed; a tie is never a reason;
          isolation      append 5c 3.1 (修34): every test learner scored alone (batch of one); "keyed_identical" when
                         every key is float32-identical to the batched replay, else "rank_equivalent" when every
                         correct / incorrect pair of the fold's scored keys keeps its order and ties, else not proven.
                         IEKT (sampling at prediction): batch shape and random-stream position fixed, only the earlier
                         answers of the other learners of the batch flipped; bit-identical scores -> proven
                         ("fixed_stream_flip"). A 1e-5 tolerance alone never proves isolation;
          CoKT cache     the peer cache the framework loaded is hashed and compared with the hash in the state (a
                         difference makes the cell ineligible in the table); the test, validation and training peers
                         are retrieved again with CoKT's own retrieve() and compared with the cache (reported);
          CoKT 修36      (append 5c 3.3 甲) the number of kept strict targets with at least one hidden history row; when
                         it is not 0, the peers of those strict rows are retrieved again from their strict history only
                         (CoKT's own retrieve(), same frozen training index; each strict row is a pseudo learner whose
                         earlier row holds the learner's interactions in earlier test rows that were submitted when the
                         key was opened, start_h < start_r and end_h <= start_r with a known end (times from the ZIP,
                         --zip), the last W of them, so that the query window crosses rows as in production) and the
                         strict rows are scored with them; the evidence holds when the strict scores of the same replay
                         run and these reference scores keep the order and ties of every correct / incorrect pair of
                         the fold's strict-version keys.
  isoaudit STATE.pt [STATE.pt ...]   (append 5i; GPU task on the card type of the fit) the same child process as replay
        (recorded argv, --epochs 1, AUC and ACC replaced, saved weights, side arrays and CoKT cache checked) with
        another hook, writing <work>/isoaudit/<name>.isoaudit.json (refused when it exists):
          fixed_shape_perturbation  修34 evidence of append 5i. The test split is cut into the production batches
                         (EVAL_BS, CoKT 64, file order). For every row (the target) of every batch the batch is scored
                         again with the batch size and the target's position kept and every other position holding
                         another row (whole rows: questions, KCs, answers, length, and through the row index the
                         plug-in side vectors and CoKT peers of that row):
                           rows_of_other_batches                  rows outside this batch (cyclic, from the next batch);
                           rows_of_same_batch_permuted            the other rows of this batch, shifted by one (each
                                                                  position gets another row);
                           rows_of_same_batch_permuted_answers_flipped   the same, every answer of those rows flipped.
                         Proven when the unchanged batch scores bit-identically twice, every perturbed batch has the
                         shape of the original, every target with another row in its batch got the rows-of-other-
                         batches replacement (so a split of one batch is never proven), at least one same-batch
                         replacement was applied, and, under every applied replacement, every target's mask and
                         float32 scores equal those of the unchanged batch. Labels are not read.
          alone_vs_batched          description only (no longer a criterion): every row scored in a batch of one
                         against the batched ledger of the same run on the post-T keys: largest and 99.9% quantile of
                         |difference|, share of keys with difference 0, key pairs whose order changes (strictly
                         flipped, tie made or broken; all key pairs, labels not read), the largest batched gap among
                         strictly flipped pairs; the batched ledger against the ledger of the fit (scores, reported).
        The table counts the record as 修34 evidence of a neural cell other than IEKT whose replay gave none, when the
        record is complete, from the cell's state (SHA-256), written by this version of the script, on the card type of
        the fit, with weights and side arrays loaded, the CoKT cache equal to the state's, no planted fault, its batched
        ledger with the keys of the fit's ledger and scores within the replay standard of append 5g (exact or
        within_tol), and fixed_shape_perturbation proven.
  cpu   the tree probe, -trans, the KC-restricted probe and Best-LR+: the saved booster / coefficients predict the saved
        design matrix again (test and strict captures); compared with the ledger as above; model and design hashes
        checked against the capture record (a difference makes the capture's ledger "fail" in the table).
  design (CPU job; append 3, 12.2 "trees and Best-LR+", second sentence) for every CPU capture record: the registered
        feature-construction code (kt12b_generic -> kt14_pairs2, kt14p5_var.py with the KC switches of s9_cpu.sbatch,
        kt25_bestlrplus.py; hashes of append 3, 17.3, checked before anything runs) is run again from the record's argv
        and environment, with --out in the trace directory, and every test and strict design matrix it builds is
        compared with the saved design matrix bit for bit (same shape, same values, missing values in the same places),
        with the same keys and labels. The probe's xgboost.train is replaced by the saved booster (the features are built
        before training and do not depend on it); Best-LR+ refits with its own deterministic code (its setting and C are
        chosen on validation, so the test design depends on that choice). Nothing is written but the comparison record;
        the run stops after the last test or strict design. A cell whose test design differs, or was not rebuilt, is
        ineligible; a differing strict design makes the cell's pure-prefix and strict versions not computable.
  table builds the per-cell evidence of 12.2 / 12.3 for the 16 series x 5 folds (mapping of every key to list B and the
        data file: key set, coverage, labels, channels, unique source transaction; identity of the export and of the
        strict export against the raw capture, recomputed from the files; replay; audits; both label classes, printed
        only as yes / no), decides eligibility with s9_ledger.eligibility (rules fixed before any fit), and adds the
        append 5c fields that s9_extra.py applies at confirmation level: fit-state binding (修35: one attempt per task
        from the private run-log names, the done record and the state, or for CPU jobs from sacct; the state loaded is
        the framework's best state), isolation evidence (修34: keyed_identical, rank_equivalent, fixed_stream_flip for
        IEKT, dependency_6_8 for the CPU paths, and from append 5i fixed_shape_perturbation for the other neural
        cells), CoKT 修36 per fold, device conformity, and the SH113 and
        SH124 counts and the two E5 counts of append 5b 1.5 (label-free; answer_state is read only as the E5 validity
        flag; scored keys are grouped by the student id of their source transaction). Refuses to run without the cpu
        record (cpu_replay.json). Library warnings go to the private log <work>/table.log. Writes the table JSON and
        prints its SHA-256. --previous TABLE (append 5i): the differences from the stamped table outside the isolation
        fields, the per-cell detail and _meta must be none; otherwise their number is printed, nothing is written and
        the exit code is 1.

Study-specific trace interface for inspecting replay, isoaudit, cpu, design and table.
Supply an absolute --private_root and use --kit and --code_kit for the separate, authorised environment.
The table stage uses --zip, --sacct, --out and the applicable --previous table. Replay needs the original states.
Preserve original hashes, equipment constraints and timing. Fault injection is disabled in this public copy.
"""
import os

os.umask(0o077)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import runpy  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
D = "dbe_kt22_gt70"
TOL = 1e-5
REPLAY_OK = ("exact", "within_tol")          # replay standard of append 5g (12.3 tolerance TOL)
TE, TV, TEQ = "test_sequences_quelevel.csv", "train_valid_sequences_quelevel.csv", "test_quelevel.csv"
REGISTERED = {"kt17_plugin.py": "2ace5719dfa2b5025f3ddc918cc2f0d4d45357bfee08a7131322395c17452f2f",
              "kt17_more.py": "663c335378034b8d1993e6c7eaa832aa5dde7e5004c740b5fff569feb2261cd9",
              "kt17_backoff.py": "1e6dc21e961d0a511ecfb57f1cdf77343f9b875dbc934d878a764c234cab4100",
              "kt17_cokt.py": "4c5dbfe7799c968ac8c30966bef0f2b4480aa07aa4bf2f1169bed0c1a73d8428",
              "kt17_iekt.py": "524d9b884405ddce899283878a4ee6a578541bc4de58c6ce25bcfe005c12dc70"}
# the 16 test-file series (the same list as link_s9.sh); kind: cpu fits or neural fits
SERIES = [("probe", f"gt/{D}_question_s_full", "cpu")]
SERIES += [(m, f"gt/plugin_pred/{D}_{m}_none", "neural") for m in
           ("akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt")]
SERIES += [("bestlrplus", f"gt_bestlr/{D}_question_bestlrplus", "cpu"),
           ("iekt", f"p5/iekt/plugin_pred/{D}_iekt_none_p5", "neural"),
           ("mtrans", f"p5/ablation/{D}_question_p5_mtrans", "cpu"), ("kc_sym", f"p5/kc_sym/{D}_question_p5_kcsym", "cpu"),
           ("plug", f"p5/plugin/plugin_pred/{D}_akt_pop_mlp_p5", "neural"),
           ("plugneu", f"p5/plugin_neu/plugin_pred/{D}_akt_pop_mlp_p5neu", "neural")]
TREES = {"probe", "mtrans", "kc_sym"}
# registered feature-construction code for the design-row rebuild (append 3, 17.3 and 7; s9_cpu.sbatch a8eb1638...)
DESIGN_CODE = {"kt12b_generic.py": ("ours", "a2e79d9d488f95a34aaf8fd390321a98ca362ff2c141e3451430f9f0ef61f30c"),
               "kt14p5_var.py": ("p5", "6943e7ab098fcd93366489ec83a439034fba92e743a70e4799428c8a9facfce7"),
               "kt25_bestlrplus.py": ("ours", "027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5")}
PROBE_MODULES = {"kt14_pairs2.py": "1040a743f4ba57a12980b9690cc0c4eed31cc1a1110ad8482040684b40864c02",
                 "kt1_gbdt.py": "0f5c69b1909bbb7ad6288923003798a922fe2549664e0af2565aa8724b5bbd7a",
                 "kt7_semantic.py": "5f9b195642771e1ba46423e7d57ce694e92d7341f96f487e464359f4720b7039",
                 "kt8_rich.py": "9970de9efb74a9d19be1be826e668284ff8e4668ff530e4018e885c8e0a83792",
                 "kt9_rich2.py": "f03636e5343205b297457b1d718947d4c9db3ca6d70136769e283f16bf9170b0"}
KC_SWITCHES = {"P5_KC_FIRST": "1", "P5_KC_UNKNOWN": "1"}          # s9_cpu.sbatch (append 5 / 3 section 7)
ENV_KEYS = ("TS_SHIFT", "NO_IDORDER", "NO_TS", "KT_KINDS", "FOLDS", "DROP", "QM_TRAIN_ONLY")
STATUS = None


def status(msg):
    print(f"s9_trace: {msg}", file=STATUS or sys.__stdout__, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def ledger_mod():
    return load_mod("s9_ledger", HERE / "s9_ledger.py")


def redirect(log_path):
    """every later byte on fd 1 / 2 goes to the private log; status lines keep the original stdout."""
    global STATUS
    sys.stdout.flush(); sys.stderr.flush()
    keep = os.dup(1)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    STATUS = os.fdopen(keep, "w", buffering=1)


def set_opt(argv, name, val):
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            argv[i + 1] = val; return argv
        if x.startswith(name + "="):
            argv[i] = f"{name}={val}"; return argv
    return argv + [name, val]


# ---------------------------------------------------------------------------------------------------- comparisons
def compare_scores(p_ref, p_new, tol=TOL):
    """'exact' (float32 bit-identical), 'within_tol' or 'exceeds'; with the largest difference and the keys over tol."""
    a, b = np.asarray(p_ref, np.float64), np.asarray(p_new, np.float64)
    if a.shape != b.shape:
        return {"status": "exceeds", "why": "different number of scores"}
    d = np.abs(a - b)
    out = {"max_abs_diff": float(d.max()) if len(d) else 0.0, "keys_over_tol": int((d > tol).sum()),
           "keys_differing": int((d > 0).sum())}
    if np.array_equal(np.asarray(p_ref).astype(np.float32), np.asarray(p_new).astype(np.float32)):
        out["status"] = "exact"
    else:
        out["status"] = "within_tol" if out["max_abs_diff"] <= tol else "exceeds"
    return out


def compare_ledgers(orig, new, channels=True):
    """two ledgers (npz-like dicts): same keys, time steps, channels and labels, then the scores."""
    for k in ("ro", "po", "y") + (("q", "c") if channels else ()):
        if k not in orig or k not in new or len(orig[k]) != len(new[k]) or not np.array_equal(
                np.asarray(orig[k]), np.asarray(new[k])):
            return {"status": "exceeds", "why": f"ledger field {k} differs (keys, steps, channels or labels)"}
    return compare_scores(orig["p"], new["p"])


def rank_equivalent(a, b, y, chunk=512):
    """plan 修34 / append 5c 3.1 (claims_5c.rank_equivalent): every correct-incorrect pair keeps its order and ties."""
    a, b, y = np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(y) > 0.5
    pa, na, pb, nb = a[y], a[~y], b[y], b[~y]
    for s in range(0, len(pa), chunk):
        if not np.array_equal(np.sign(pa[s:s + chunk, None] - na[None, :]), np.sign(pb[s:s + chunk, None] - nb[None, :])):
            return False
    return True


def device_ok(model, fit_device, replay_device):
    """append 3, 12.2: IEKT on an A5000 or the fit's card type; DTransformer on an A6000 or RTX PRO 6000; the others on
    the fit's card type or the CPU."""
    r, f = str(replay_device), str(fit_device)
    if model == "iekt":
        return "A5000" in r or r == f
    if model == "dtransformer":
        return "A6000" in r or "RTX PRO 6000" in r
    return r == f or r == "cpu"


# ---------------------------------------------------------------------------------------------------- replay (child)
class _Done(Exception):
    pass


def _collate(G, split, rows):
    import torch
    ds = G["DS"][split]
    return torch.utils.data.default_collate([ds[int(i)] for i in rows]), torch.tensor(np.asarray(rows, np.int64))


def _fwd(G, d, idx, split):
    import torch
    G["net"].eval()
    with torch.no_grad():
        dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
        f = lambda: G["forward"](dd, idx, split)   # noqa: E731
        out = G["seeded"](f) if "seeded" in G else f()
    return torch.sigmoid(out[0]).float().cpu().numpy(), out[2].cpu().numpy().astype(bool)


FIELDS = {"q": ("qseqs", "shft_qseqs"), "c": ("cseqs", "shft_cseqs"), "r": ("rseqs", "shft_rseqs")}


def _get(d, key, i, j):
    base, sh = FIELDS[key]
    return (d[sh][i, j - 1] if j >= 1 else d[base][i, 0]).clone()


def _set(d, key, i, j, v):
    """full position j of row i (0 .. L-1): base tensors hold positions 0 .. L-2, shifted ones 1 .. L-1."""
    base, sh = FIELDS[key]
    if j <= d[base].shape[1] - 1:
        d[base][i, j] = v
    if j >= 1:
        d[sh][i, j - 1] = v


def _batches(G, split, bs):
    n = len(G["DS"][split])
    for s in range(0, n, bs):
        rows = np.arange(s, min(n, s + bs))
        d, idx = _collate(G, split, rows)
        yield rows, d, idx


def _pools(G, split, bs):
    """(question, concept vector) pairs present in the split, for replacement inputs."""
    pairs = {}
    for _, d, _ in _batches(G, split, bs):
        q = d["shft_qseqs"].reshape(-1).numpy(); c = d["shft_cseqs"].reshape(len(q), -1).numpy()
        for qq, cc in zip(q, c):
            if qq >= 0 and int(qq) not in pairs:
                pairs[int(qq)] = cc.copy()
    return pairs


def audits(G, split, det, bs, seed=0, fault=None):
    """forbidden-input audits (eligibility) and probes (diagnostics); see the module docstring."""
    import torch
    noise = 0.0 if det else TOL
    rng = np.random.default_rng(seed)
    pairs = _pools(G, split, bs)
    qs = np.array(sorted(pairs)); first = {q: int(pairs[q][0]) for q in qs}
    side = [k for k in ("FE", "PR") if isinstance(G.get(k), dict) and split in G.get(k, {})]
    fail = {k: 0 for k in ("flip_answer_at_t", "flip_answers_after_t", "change_question_at_t_plus_1",
                           "change_question_at_t_earlier_scores", "side_vector_at_t_plus_1", "other_learners_answers")}
    maxd = {k: 0.0 for k in fail}
    probe = {k: [0, 0] for k in ("question_at_t_other_kc", "question_at_t_same_kc", "first_kc_at_t", "side_vector_at_t",
                                 "earlier_answers", "answer_at_t_minus_1")}
    n_keys = 0
    for rows, d, idx in _batches(G, split, bs):
        p0, m = _fwd(G, d, idx, split)
        valid = d["masks"].numpy().astype(bool)
        L1 = m.shape[1]
        tsel = {}
        for i in range(len(rows)):
            cand = [j for j in range(1, L1) if m[i, j - 1] and valid[i, j]]      # t scored and t + 1 present
            if cand:
                tsel[i] = int(rng.choice(cand))
        if not tsel:
            continue
        n_keys += len(tsel)

        def run(edit, side_edit=None):
            dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
            for i, t in tsel.items():
                edit(dd, i, t)
            keep = {}
            if side_edit is not None:
                for k in side:
                    keep[k] = G[k][split]; arr = np.array(G[k][split], copy=True)
                    for i, t in tsel.items():
                        side_edit(arr, int(rows[i]), t)
                    G[k][split] = arr
            try:
                return _fwd(G, dd, idx, split)[0]
            finally:
                for k, v in keep.items():
                    G[k][split] = v

        def upto(p1, key, strict_before=False):
            for i, t in tsel.items():
                hi = t - 1 if strict_before else t                 # positions 1..hi are z indices 0..hi-1
                sel = m[i, :hi]
                dv = float(np.abs(p1[i, :hi][sel] - p0[i, :hi][sel]).max()) if sel.any() else 0.0
                maxd[key] = max(maxd[key], dv)
                fail[key] += dv > noise

        def at_t(p1, key):
            for i, t in tsel.items():
                probe[key][0] += abs(float(p1[i, t - 1]) - float(p0[i, t - 1])) > noise; probe[key][1] += 1

        def flip(dd, i, j):
            r = _get(dd, "r", i, j)
            if r >= 0:
                _set(dd, "r", i, j, 1 - r)

        def change_q(dd, i, j, same_kc=False):
            """another question at j: with its own KCs (first KC different), or keeping the KC input (same first KC)."""
            q0, c0 = int(_get(dd, "q", i, j)), int(_get(dd, "c", i, j)[0])
            cand = [q for q in qs if q != q0 and (same_kc or first[q] != c0)]
            if not cand:
                return False
            q1 = int(rng.choice(cand))
            _set(dd, "q", i, j, q1)
            if not same_kc:
                _set(dd, "c", i, j, torch.tensor(pairs[q1]))
            return True

        upto(run(lambda dd, i, t: flip(dd, i, t)), "flip_answer_at_t")
        upto(run(lambda dd, i, t: [flip(dd, i, j) for j in range(t + 1, L1 + 1)]), "flip_answers_after_t")
        upto(run(lambda dd, i, t: change_q(dd, i, t + 1)), "change_question_at_t_plus_1")
        p_q = run(lambda dd, i, t: change_q(dd, i, t))
        upto(p_q, "change_question_at_t_earlier_scores", strict_before=True)
        at_t(p_q, "question_at_t_other_kc")
        at_t(run(lambda dd, i, t: change_q(dd, i, t, same_kc=True)), "question_at_t_same_kc")

        def change_kc(dd, i, j):
            c0 = _get(dd, "c", i, j)
            other = [q for q in qs if first[q] != int(c0[0])]
            if other:
                _set(dd, "c", i, j, torch.tensor(pairs[int(rng.choice(other))]))
        at_t(run(change_kc), "first_kc_at_t")
        at_t(run(lambda dd, i, t: [flip(dd, i, j) for j in range(0, t)]), "earlier_answers")
        at_t(run(lambda dd, i, t: flip(dd, i, t - 1)), "answer_at_t_minus_1")
        if side:
            def bump(pos):
                def e(arr, r, t):
                    arr[r, t + pos] = arr[r, t + pos] + 1.0
                return e
            upto(run(lambda dd, i, t: None, bump(1)), "side_vector_at_t_plus_1")
            at_t(run(lambda dd, i, t: None, bump(0)), "side_vector_at_t")
        # other learners (AC10 L15): flip every answer of the other half of the batch
        for par in (0, 1):
            dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
            for i in range(len(rows)):
                if i % 2 != par:
                    for j in range(0, L1 + 1):
                        flip(dd, i, j)
            p1 = _fwd(G, dd, idx, split)[0]
            for i in range(len(rows)):
                if i % 2 == par and m[i].any():
                    dv = float(np.abs(p1[i][m[i]] - p0[i][m[i]]).max())
                    maxd["other_learners_answers"] = max(maxd["other_learners_answers"], dv)
                    fail["other_learners_answers"] += dv > noise
    if not side:
        fail.pop("side_vector_at_t_plus_1"); maxd.pop("side_vector_at_t_plus_1"); probe.pop("side_vector_at_t")
    ok = all(v == 0 for v in fail.values()) and n_keys > 0
    shares = {k: (round(v[0] / v[1], 6) if v[1] else None) for k, v in probe.items()}
    wiring = {"target_question_share": shares["question_at_t_other_kc"],
              "previous_answer_share": shares["answer_at_t_minus_1"]}
    wiring["wired_on_marked_data"] = bool(all((v or 0) >= 0.9 for v in wiring.values()))
    return {"ok": ok, "audited_keys": n_keys, "failures": fail, "max_abs_change": maxd, "noise_allowed": noise,
            "probe_changed_share": shares, "wiring": wiring,
            "probes": {k: ("changed" if (s or 0) > 0 else "tie") for k, s in shares.items() if s is not None}}


def isolation(G, split, bs, rep_ledger, scored_mask, det, is_iekt):
    """append 5c 3.1 evidence 2 / 3 (see the module docstring)."""
    import torch
    out = {}
    if is_iekt:
        ok, n = True, 0
        for rows, d, idx in _batches(G, split, bs):
            p0, m = _fwd(G, d, idx, split)
            for par in (0, 1):
                dd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
                for i in range(len(rows)):
                    if i % 2 != par:
                        r = dd["rseqs"][i]; r[r >= 0] = 1 - r[r >= 0]
                        s = dd["shft_rseqs"][i]; s[s >= 0] = 1 - s[s >= 0]
                p1 = _fwd(G, dd, idx, split)[0]
                for i in range(len(rows)):
                    if i % 2 == par and m[i].any():
                        n += 1; ok &= bool(np.array_equal(p0[i][m[i]], p1[i][m[i]]))
        out["fixed_stream_flip_identical"] = bool(ok and n > 0)
    key = {(int(r), int(t)): k for k, (r, t) in enumerate(zip(rep_ledger["ro"], rep_ledger["po"]))}
    alone = np.full(len(rep_ledger["p"]), np.nan, np.float32)
    n = len(G["DS"][split])
    for i in range(n):
        d, idx = _collate(G, split, [i])
        p, m = _fwd(G, d, idx, split)
        for j in np.flatnonzero(m[0]):
            k = key.get((i, j + 1))
            if k is not None:
                alone[k] = p[0, j]
    batched = np.asarray(rep_ledger["p"], np.float32)
    sm = np.asarray(scored_mask, bool)
    out["keyed_identical"] = bool(not np.isnan(alone[sm]).any() and np.array_equal(alone[sm], batched[sm]))
    out["rank_equivalent"] = bool(not np.isnan(alone[sm]).any() and
                                  rank_equivalent(batched[sm], alone[sm], np.asarray(rep_ledger["y"])[sm]))
    if is_iekt:
        out["proven"] = out["fixed_stream_flip_identical"] or out["keyed_identical"] or out["rank_equivalent"]
        out["type"] = ("fixed_stream_flip" if out["fixed_stream_flip_identical"] else
                       "keyed_identical" if out["keyed_identical"] else "rank_equivalent" if out["rank_equivalent"] else None)
    else:
        out["proven"] = out["keyed_identical"] or out["rank_equivalent"]
        out["type"] = "keyed_identical" if out["keyed_identical"] else "rank_equivalent" if out["rank_equivalent"] else None
    return out


FSP_VARIANTS = ("rows_of_other_batches", "rows_of_same_batch_permuted", "rows_of_same_batch_permuted_answers_flipped")


def fixed_shape_perturbation(G, split, bs):
    """append 5i, 修34 evidence (see the module docstring, isoaudit). Label-free: only the forward's scores and mask."""
    import torch
    n = len(G["DS"][split])
    allrows = np.arange(n)
    var = {v: {"targets_tested": 0, "targets_changed": 0, "positions_compared": 0, "max_abs_change": 0.0}
           for v in FSP_VARIANTS}
    out = {"batch_size": int(bs), "rows": int(n), "batches": 0, "repeat_identical": True, "shape_kept": True,
           "rows_alone_in_batch": 0, "rows_without_variant": 0}
    for s in range(0, n, bs):
        rows = allrows[s:s + bs]
        B = len(rows)
        out["batches"] += 1
        d0, idx0 = _collate(G, split, rows)
        p0, m0 = _fwd(G, d0, idx0, split)
        p0b, m0b = _fwd(G, d0, idx0, split)
        out["repeat_identical"] &= bool(np.array_equal(p0, p0b) and np.array_equal(m0, m0b))
        outside = np.concatenate([allrows[s + B:], allrows[:s]])          # cyclic, from the next batch on
        for pos in range(B):
            if B == 1:                                                    # no other learner in this batch
                out["rows_alone_in_batch"] += 1
                continue
            others = [int(r) for j, r in enumerate(rows) if j != pos]
            plans = {}
            if len(outside):
                plans[FSP_VARIANTS[0]] = ([int(outside[(k + pos) % len(outside)]) for k in range(B - 1)], False)
            if len(others) >= 2:
                shifted = others[1:] + others[:1]
                plans[FSP_VARIANTS[1]] = (shifted, False)
                plans[FSP_VARIANTS[2]] = (shifted, True)
            if not plans:
                out["rows_without_variant"] += 1
                continue
            for v, (donors, flip_answers) in plans.items():
                new = donors[:pos] + [int(rows[pos])] + donors[pos:]
                d1, idx1 = _collate(G, split, new)
                if flip_answers:
                    for i in range(B):
                        if i != pos:
                            for f in FIELDS["r"]:
                                r = d1[f][i]; r[r >= 0] = 1 - r[r >= 0]
                out["shape_kept"] &= bool(all(torch.is_tensor(d1.get(k)) and tuple(d1[k].shape) == tuple(x.shape)
                                              for k, x in d0.items() if torch.is_tensor(x)))
                p1, m1 = _fwd(G, d1, idx1, split)
                sel = m0[pos]
                same_mask = bool(np.array_equal(m1[pos], sel))
                same = same_mask and bool(np.array_equal(p1[pos][sel], p0[pos][sel]))
                rec = var[v]
                rec["targets_tested"] += 1
                rec["targets_changed"] += int(not same)
                rec["positions_compared"] += int(sel.sum())
                if same_mask and sel.any():
                    rec["max_abs_change"] = max(rec["max_abs_change"], float(np.abs(
                        p1[pos][sel].astype(np.float64) - p0[pos][sel].astype(np.float64)).max()))
                elif not same_mask:
                    rec["mask_changed"] = rec.get("mask_changed", 0) + 1
    applied = [v for v in FSP_VARIANTS if var[v]["targets_tested"] > 0]
    need = n - out["rows_alone_in_batch"]                 # targets with at least one other row in their batch
    same_batch = [v for v in FSP_VARIANTS[1:] if var[v]["targets_tested"] > 0]
    out["variants"] = var
    out["variants_applied"] = applied
    out["targets_with_other_rows"] = int(need)
    out["targets_with_other_batch_replacement"] = int(var[FSP_VARIANTS[0]]["targets_tested"])
    why = []
    if not out["repeat_identical"]:
        why.append("the unchanged batch does not score bit-identically twice")
    if not out["shape_kept"]:
        why.append("a perturbed batch changed shape")
    if need == 0:
        why.append("no target has another row in its batch")
    if out["batches"] < 2:
        why.append("one batch only: no rows outside the batch for the rows-of-other-batches replacement")
    elif var[FSP_VARIANTS[0]]["targets_tested"] != need:
        why.append("not every target with other rows got the rows-of-other-batches replacement")
    if not same_batch:
        why.append("no same-batch replacement applied")
    why += [f"{v}: {var[v]['targets_changed']} targets changed" for v in applied if var[v]["targets_changed"]]
    out["why_not_proven"] = why
    out["proven"] = not why
    return out


def order_discord(a, b):
    """label-free order comparison of two score vectors over the same keys (a: alone, b: batched): key pairs strictly
    flipped, pairs tied in one and not in the other, the largest batched gap among strictly flipped pairs (Fenwick
    tree over the ranks of a, keys visited in increasing b)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    o = np.lexsort((a, b)); bb, aa = b[o], a[o]
    ua, ar = np.unique(aa, return_inverse=True); m = len(ua); rr = m - ar.reshape(-1)    # larger a -> smaller rank
    cnt = np.zeros(m + 1, np.int64); mn = np.full(m + 1, np.inf); inv = 0; gap = 0.0
    for j in range(len(bb)):
        q = int(rr[j]) - 1; c = 0; lo = np.inf
        while q > 0:
            c += cnt[q]; lo = min(lo, mn[q]); q -= q & -q
        inv += int(c)
        if c:
            gap = max(gap, float(bb[j] - lo))
        q = int(rr[j])
        while q <= m:
            cnt[q] += 1; mn[q] = min(mn[q], bb[j]); q += q & -q

    def ties(*cols):
        if not len(cols[0]):
            return 0
        _, c = np.unique(np.stack(cols, 1), axis=0, return_counts=True)
        return int((c * (c - 1) // 2).sum())
    tb, ta, tab = ties(b), ties(a), ties(a, b)
    return {"pairs_total": int(len(a) * (len(a) - 1) // 2), "pairs_strictly_flipped": int(inv),
            "pairs_tied_batched_not_alone": tb - tab, "pairs_tied_alone_not_batched": ta - tab,
            "pairs_order_changed": int(inv) + (tb - tab) + (ta - tab), "max_batched_gap_among_flipped": gap}


def alone_vs_batched(G, split, led, scored_mask):
    """append 5i, description only: every row scored alone against the batched ledger `led` (ro, po, p) of the same
    run, on the post-T keys. Returns the summary and the two score vectors (label-free)."""
    key = {(int(r), int(t)): k for k, (r, t) in enumerate(zip(led["ro"], led["po"]))}
    alone = np.full(len(led["p"]), np.nan, np.float32)
    for i in range(len(G["DS"][split])):
        d, idx = _collate(G, split, [i])
        p, m = _fwd(G, d, idx, split)
        for j in np.flatnonzero(m[0]):
            k = key.get((i, j + 1))
            if k is not None:
                alone[k] = p[0, j]
    sm = np.asarray(scored_mask, bool)
    a, b = alone[sm].astype(np.float64), np.asarray(led["p"], np.float32)[sm].astype(np.float64)
    out = {"keys": int(sm.sum()), "keys_missing_alone": int(np.isnan(a).sum())}
    if len(a) and not np.isnan(a).any():
        dd = np.abs(a - b)
        out.update(max_abs_diff=float(dd.max()), q999_abs_diff=float(np.quantile(dd, 0.999)),
                   share_zero=float((dd == 0).mean()), keys_differing=int((dd > 0).sum()),
                   keyed_identical=bool(np.array_equal(a.astype(np.float32), b.astype(np.float32))))
        out.update(order_discord(a, b))
    return out, alone


def cokt_peers_for(G, sub, hist=None):
    """CoKT's own retrieve() with its test split replaced by `sub` (a RAW-like dict of rows); every row is its own
    pseudo learner, so a row's peers depend only on that learner's interactions and the frozen training index (append
    5c 3.3 甲). hist (optional, RAW-like, one row per row of sub): the same pseudo learner's earlier row, placed just
    before it, so that the history window of the first positions of the row reaches into it as in production (the
    production retrieval concatenates every test row of a learner and takes the last W interactions). Returns the peers
    of the rows of sub."""
    n = len(sub["q"])
    uid = (10 ** 12 + np.arange(n)).astype(np.int64)
    if hist is None:
        S = dict(sub); S["uid"] = uid; sel = np.arange(n)
    else:
        S = {"tcol": sub.get("tcol"), "uid": np.repeat(uid, 2), "fold": np.full(2 * n, -1)}
        for k in ("q", "r", "t", "c"):
            x = np.empty((2 * n,) + sub[k].shape[1:], sub[k].dtype)
            x[0::2] = np.asarray(hist[k], sub[k].dtype); x[1::2] = sub[k]
            S[k] = x
        sel = np.arange(1, 2 * n, 2)
    keep = G["RAW"]["test"]; G["RAW"]["test"] = S
    try:
        PE = G["retrieve"]()
    finally:
        G["RAW"]["test"] = keep
    return PE["peers_test"][sel]


def cokt_history(Rt, tids, keys, tx, W):
    """append 5c 3.3 甲, across rows: for each strict row (its key (main_row, main_pos) in `keys`), the interactions of
    the same learner in earlier test rows (file order) that were submitted when the key was opened: start_h < start_r
    and end_h <= start_r with a known end (the rule of the strict file, dbe_kt22_check.availability), the last W of
    them. Rt: the main test split as CoKT parses it (uid, q, r, t, c by test row); tids: source transaction ids per test
    row (list B); tx: tid -> (start, end or None, status). Returns a RAW-like dict with one row per key and the number
    of earlier-row interactions kept / hidden."""
    n, Lr = len(keys), Rt["q"].shape[1]
    H = {"q": np.full((n, Lr), -1, Rt["q"].dtype), "r": np.full((n, Lr), -1, Rt["r"].dtype),
         "t": np.full((n, Lr), -1, Rt["t"].dtype), "c": np.full((n,) + Rt["c"].shape[1:], -1, Rt["c"].dtype)}
    uid = np.asarray(Rt["uid"])
    kept = hidden = 0
    for k, (mr, mp) in enumerate(keys):
        s_r = float(Rt["t"][mr, mp])
        av = []
        for i in range(mr):
            if uid[i] != uid[mr]:
                continue
            for j in np.flatnonzero(Rt["q"][i] >= 0):
                x = tx.get(int(tids[i][j]))
                ok = bool(x and x[2] == "ok" and x[1] is not None and float(Rt["t"][i, j]) < s_r and x[1] <= s_r)
                if ok:
                    av.append((i, j))
                else:
                    hidden += 1
        av = av[-W:] if W > 0 else []
        kept += len(av)
        for c_, (i, j) in enumerate(av):
            for f in ("q", "r", "t"):
                H[f][k, c_] = Rt[f][i, j]
            H["c"][k, c_] = Rt["c"][i, j]
    return H, {"earlier_row_interactions_kept": kept, "earlier_row_interactions_hidden": hidden}


def cokt_reference(G, LG, prod_strict, tx):
    """append 5c 3.3 甲 (修36); see the module docstring. prod_strict: the strict ledger of this replay run (the same
    scoring run as the reference); tx: transaction times of the ZIP (None -> no evidence when a target needs it)."""
    import pandas as pd
    import torch
    dpath = Path(G["dpath"])
    km = pd.read_csv(dpath / LG.STRICT_KEYS)
    S = km[(km["kind"] == "S") & (km["strict_version"] == 1)]
    out = {"targets_with_hidden_rows": int(len(S)), "compared_with": "strict ledger of this replay run"}
    if len(S) == 0:
        out.update(ok=True, evidence="count_zero")
        return out
    if tx is None:
        out.update(ok=False, evidence="no_transaction_times (replay without --zip)")
        return out
    full = G["parse"](dpath / LG.STRICT, {-1})
    nrow = len(full["uid"])
    sel = S["strict_row"].to_numpy(np.int64)
    sub = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == nrow else v) for k, v in full.items()}
    Rt = G["RAW"]["test"]
    # dpath is the framework's pykt-toolkit/data/<D> link; list B sits in the private work tree it points into
    bte = pd.read_csv(dpath.resolve().parent.parent / "manifest" / "B_S" / TE, dtype=str, keep_default_na=False)
    if len(bte) != len(Rt["uid"]):
        raise RuntimeError("list B of the test file does not match CoKT's test split")
    tids = [np.array(s.split(","), np.int64) for s in bte["timestamps"]]
    W_ = int(getattr(G.get("a"), "W", 50))
    hist, hc = cokt_history(Rt, tids, list(zip(S["main_row"].astype(int), S["main_pos"].astype(int))), tx, W_)
    out.update(hc, window_W=W_)
    newP = torch.tensor(cokt_peers_for(G, sub, hist).astype(np.int64))
    ds_s = G["mk"](LG.STRICT, {-1})
    P0 = G["PEERS"]["test"]
    Ps = torch.zeros((len(ds_s),) + tuple(P0.shape[1:]), dtype=P0.dtype)
    for sr, mr, pos in zip(km["strict_row"], km["main_row"], km["positions"]):
        pl = [int(v) for v in str(pos).split()]
        Ps[int(sr), :len(pl)] = P0[int(mr), pl]
    out["rows_with_changed_peers"] = int((Ps[sel] != newP).reshape(len(sel), -1).any(1).sum())
    Ps[sel] = newP
    kept = (G["DS"]["test"], G["PEERS"]["test"])
    G["DS"]["test"], G["PEERS"]["test"] = ds_s, Ps
    try:
        ref = G["evaluate"]("test", keep=True)[3]
    finally:
        G["DS"]["test"], G["PEERS"]["test"] = kept
    sv = set(km.loc[km["strict_version"] == 1, "strict_row"].astype(int))
    pp = {int(r): float(p) for r, p in zip(prod_strict["ro"], prod_strict["p"])}
    rr = {int(r): (float(p), float(y)) for r, p, y in zip(ref[0], ref[2], ref[3])}
    keys = sorted(k for k in sv if k in pp and k in rr)
    a = np.array([pp[k] for k in keys]); b = np.array([rr[k][0] for k in keys]); y = np.array([rr[k][1] for k in keys])
    out["strict_version_keys"] = len(keys)
    out["keyed_identical"] = bool(np.array_equal(a.astype(np.float32), b.astype(np.float32)))
    out["rank_equivalent"] = bool(len(keys) == len(sv) and rank_equivalent(a, b, y))
    out["ok"] = out["rank_equivalent"]
    out["evidence"] = "reference_rank_equivalent" if out["ok"] else "reference_order_differs"
    return out


def plant_fault(G, fault):
    """synthetic tests only: wrong wiring the trace must detect (append 3, 12.4)."""
    import torch
    orig = G["forward"]

    def fwd(d, idx, split):
        d = dict(d)
        if fault == "step":                     # target of t - 1 used at t
            d["shft_qseqs"] = d["qseqs"].clone(); d["shft_cseqs"] = d["cseqs"].clone()
        elif fault == "channel":                # another learner's question channel (same batch, rolled)
            d["shft_qseqs"] = torch.roll(d["shft_qseqs"], 1, 0); d["shft_cseqs"] = torch.roll(d["shft_cseqs"], 1, 0)
        out = orig(d, idx, split)
        if fault == "attempt":                  # score of an earlier attempt at the same question
            z = out[0].clone(); q = d["shft_qseqs"]
            for i in range(z.shape[0]):
                last = {}
                for j in range(z.shape[1]):
                    qq = int(q[i, j])
                    if qq >= 0 and qq in last:
                        z[i, j] = out[0][i, last[qq]]
                    last[qq] = j
            out = (z,) + tuple(out[1:])
        elif fault == "batchleak":              # append 5i: cross-learner leak, mean-pooling over the batch
            out = (out[0] + 0.5 * out[0].mean(0, keepdim=True),) + tuple(out[1:])
        elif fault == "batchsize":              # append 5i: batch-size arithmetic only, element-wise on a row's own
            out = (out[0] + 0.05 * torch.sin(997.0 * out[0] * out[0].shape[0]),) + tuple(out[1:])   # logits
        return out
    G["forward"] = fwd


def load_saved(G, st, a):
    """the saved weights and side arrays into the framework's globals, the CoKT peer cache against the state (shared by
    replay and isoaudit; the code of the replay, moved here unchanged)."""
    import torch
    r = {}
    for k, sd in st["modules"].items():
        G[k].load_state_dict(sd)
    for k, v in st["tensors"].items():
        if isinstance(G.get(k), torch.Tensor):
            with torch.no_grad():
                G[k].data.copy_(v.to(G[k].device))
    same = all(torch.equal(G[k].state_dict()[kk].detach().cpu(), vv) for k, sd in st["modules"].items()
               for kk, vv in sd.items())
    same &= all(torch.equal(G[k].detach().cpu(), v) for k, v in st["tensors"].items() if isinstance(G.get(k), torch.Tensor))
    r["weights_loaded"] = bool(same)
    if a.fault == "sideswap":                   # test only: the saved side vectors of adjacent steps exchanged
        for k in ("FE", "PR"):
            v = st["arrays"].get(k)
            if isinstance(v, dict) and "test" in v:
                arr = np.array(v["test"], copy=True)
                for t in range(1, arr.shape[1] - 1, 2):
                    arr[:, [t, t + 1]] = arr[:, [t + 1, t]]
                v["test"] = arr
    eq = {}
    for k, v in st["arrays"].items():
        if isinstance(v, dict):
            for s, arr in v.items():
                eq[f"{k}.{s}"] = bool(np.array_equal(np.asarray(G[k][s]), arr)); G[k][s] = arr
        else:
            eq[k] = bool(isinstance(G.get(k), np.ndarray) and np.array_equal(G[k], v))
    r["side_arrays_equal_to_state"] = eq
    if "retrieve" in G:                         # CoKT: the peer cache against the state's hash, and retrieved again
        cc = st.get("cokt_cache") or {}
        cp = Path(str(G.get("cache")))
        r["cokt_cache"] = {"state_path": cc.get("path"), "loaded_path": str(cp),
                           "same_path": bool(cc.get("path") and Path(cc["path"]).resolve() == cp.resolve()),
                           "sha_matches_state": bool(cc.get("sha256") and cp.exists() and sha256(cp) == cc["sha256"])}
        PE2 = G["retrieve"]()
        r["cokt_cache"]["peers_recomputed_equal"] = {
            k: bool(k in G["PE"] and np.array_equal(np.asarray(PE2[k]), np.asarray(G["PE"][k])))
            for k in ("peers_test", "peers_valid", "peers_train")}
    return r


def post_t_mask(G, led):
    """the post-T keys of a ledger (gt_info.json T and the test file's times; label-free)."""
    import pandas as pd
    dpath = Path(G["dpath"])
    T = float(json.loads((dpath / "gt_info.json").read_text())["T"])
    te = pd.read_csv(dpath / TE)
    tt = [np.array(str(s).split(","), dtype=np.float64) for s in te["timestamps"]]
    return np.array([tt[int(rw)][int(p_)] >= T for rw, p_ in zip(led["ro"], led["po"])], bool)


def iso_hook(G, path, st, a, out_dir, LG, state_dir):
    """append 5i: fixed_shape_perturbation and the alone-vs-batched description on the saved weights (isoaudit)."""
    import torch
    r = load_saved(G, st, a)
    if a.fault:
        r["planted_fault"] = a.fault
        if a.fault != "sideswap":
            plant_fault(G, a.fault)
    name, stem = st["name"], path.name[:-4]
    _, r1 = LG._neural_ledger(G, "test")
    led = {k: np.concatenate([x[k] for x in r1]) for k in ("ro", "po", "p")}           # labels are not kept
    orig = dict(np.load(state_dir / f"{name}__{stem}.ledger.npz"))
    same_keys = bool(len(orig["ro"]) == len(led["ro"]) and np.array_equal(orig["ro"], led["ro"])
                     and np.array_equal(orig["po"], led["po"]))
    r["batched_vs_fit_ledger"] = dict(compare_scores(orig["p"], led["p"]) if same_keys else
                                      {"status": "exceeds", "why": "keys differ"}, keys_equal=same_keys)
    bs = 64 if "retrieve" in G else int(os.environ.get("EVAL_BS", "128"))
    r["fixed_shape_perturbation"] = fixed_shape_perturbation(G, "test", bs)
    sm = post_t_mask(G, led)
    r["alone_vs_batched"], alone = alone_vs_batched(G, "test", led, sm)
    np.savez_compressed(out_dir / "isoaudit_scores.npz", ro=led["ro"], po=led["po"], batched=led["p"], alone=alone,
                        post_t=sm)
    cuda = torch.cuda.is_available() and str(G.get("dev", "cpu")).startswith("cuda")
    r["device"] = {"fit": st["device"]["name"], "replay": torch.cuda.get_device_name(0) if cuda else "cpu",
                   "threads": torch.get_num_threads()}
    r["device"]["same_card_as_fit"] = bool(r["device"]["fit"] == r["device"]["replay"])
    return r


def at_hook(G, path, st, a, out_dir, LG, state_dir):
    import pandas as pd
    import torch
    r = load_saved(G, st, a)
    if a.fault:
        r["planted_fault"] = a.fault
        if a.fault != "sideswap":
            plant_fault(G, a.fault)
    name = st["name"]
    stem = path.name[:-4]
    a1, r1 = LG._neural_ledger(G, "test")
    a2, _ = LG._neural_ledger(G, "test")
    det = bool(np.array_equal(a1, a2))
    cat = {k: np.concatenate([x[k] for x in r1]) for k in ("ro", "po", "q", "c", "p", "y")}
    np.savez_compressed(out_dir / "replay_test.ledger.npz", **cat)
    orig = dict(np.load(state_dir / f"{name}__{stem}.ledger.npz"))
    r["deterministic"] = det
    r["replay_test"] = compare_ledgers(orig, cat)
    sname = LG.TEST_FILE.sub(lambda m_: f"_test_strict_fold{m_.group(2)}.npy", path.name)
    try:
        srec = LG._strict_neural(G, path, out_dir, "rp", np.save)
        new_s = dict(np.load(out_dir / f"rp__{sname[:-4]}.ledger.npz"))
        orig_s = dict(np.load(state_dir / f"{name}__{sname[:-4]}.ledger.npz"))
        r["replay_strict"] = compare_ledgers(orig_s, new_s)
        r["replay_strict"]["route"] = srec.get("route")
    except Exception as e:                                                   # noqa: BLE001 (recorded)
        r["replay_strict"] = {"status": "exceeds", "why": f"{type(e).__name__}: {e}"}
        new_s = None
    bs = 64 if "retrieve" in G else int(os.environ.get("EVAL_BS", "128"))
    r["audits"] = audits(G, "test", det, bs, seed=int((st.get("args") or {}).get("fold", 0) or 0))
    dpath = Path(G["dpath"])
    T = float(json.loads((dpath / "gt_info.json").read_text())["T"])
    te = pd.read_csv(dpath / TE)
    tt = [np.array(str(s).split(","), dtype=np.float64) for s in te["timestamps"]]
    sm = np.array([tt[int(rw)][int(p_)] >= T for rw, p_ in zip(cat["ro"], cat["po"])], bool)
    is_iekt = (st.get("args") or {}).get("model") == "iekt"
    r["isolation"] = isolation(G, "test", bs, cat, sm, det, is_iekt)
    if "retrieve" in G:
        if new_s is None:
            r["cokt_m36"] = {"ok": False, "evidence": "no strict replay in this run"}
        else:
            try:
                tx = None
                if a.zip:
                    DC = load_mod("dbe_kt22_check", HERE / "dbe_kt22_check.py")
                    tx = DC.transaction_times(a.zip)[0]
                r["cokt_m36"] = cokt_reference(G, LG, new_s, tx)
            except Exception as e:                                           # noqa: BLE001
                r["cokt_m36"] = {"ok": False, "evidence": "error", "error": f"{type(e).__name__}: {e}"}
    cuda = torch.cuda.is_available() and str(G.get("dev", "cpu")).startswith("cuda")
    r["device"] = {"fit": st["device"]["name"], "replay": torch.cuda.get_device_name(0) if cuda else "cpu",
                   "threads": torch.get_num_threads()}
    return r


def replay1(a, kind="replay"):
    """kind "replay" (append 3 12.2, 5c) or "isoaudit" (append 5i): the same child, another hook and directory."""
    import torch
    st = torch.load(a.state, weights_only=False, map_location="cpu")
    name = st["name"]
    W = Path(a.work) / kind; W.mkdir(parents=True, exist_ok=True)
    out_dir = W / name
    res_path = W / f"{name}.{kind}.json"
    if out_dir.exists() or res_path.exists():
        status(f"{name}: refused: a {kind} of this state exists already"); sys.exit(2)
    out_dir.mkdir()
    redirect(W / f"{name}.log")
    status(f"{name}: {kind} started")
    hook = at_hook if kind == "replay" else iso_hook
    LG = ledger_mod()
    res = {"name": name, "state": str(Path(a.state).resolve()), "state_sha256": sha256(a.state),
           "trace_sha256": sha256(__file__), "ledger_code_sha256": sha256(HERE / "s9_ledger.py"),
           "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "start": time.time()}
    try:
        fw = Path(st["framework"]); h = sha256(fw)
        if h != st["framework_sha256"]:
            raise RuntimeError("the framework file changed since the fit")
        if not a.allow_unregistered and REGISTERED.get(fw.name) != h:
            raise RuntimeError("the framework file is not one of the registered files")
        argv = set_opt(set_opt(list(st["argv"]), "--epochs", "1"), "--out", str(out_dir / "out"))
        for k in ("EVAL_BS", "CUBLAS_WORKSPACE_CONFIG"):
            v = (st.get("env") or {}).get(k)
            if v is not None:
                os.environ[k] = v
        torch.set_num_threads(int(st["threads"]["torch"]))
        state_dir = Path(a.state).resolve().parent
        orig_save = np.save

        def save(file, arr, *x, **k):
            m_ = LG.TEST_FILE.search(str(file))
            if m_ and not m_.group(1):
                np.save = orig_save
                res.update(hook(sys._getframe(1).f_globals, Path(str(file)), st, a, out_dir, LG, state_dir))
                raise _Done()
            return orig_save(file, arr, *x, **k)
        np.save = save
        import sklearn.metrics as skm                # no AUC and no ACC is computed in the replay or the isoaudit
        import sklearn.metrics._classification as skc   # (constant 0.5, never NaN; the frameworks import both
        import sklearn.metrics._ranking as skr          # from sklearn.metrics after this point)

        def _no_auc(*x, **k):
            return 0.5
        skm.roc_auc_score = _no_auc; skr.roc_auc_score = _no_auc
        skm.accuracy_score = _no_auc; skc.accuracy_score = _no_auc
        res["auc_disabled"] = True
        res["acc_disabled"] = True
        sys.argv = [str(fw)] + argv
        os.chdir(st["cwd"])
        try:
            runpy.run_path(str(fw), run_name="__main__")
            raise RuntimeError("the framework finished without writing its test file")
        except _Done:
            pass
        model = (st.get("args") or {}).get("model", "cokt")
        res["model"] = model
        res["device"]["rule_ok"] = bool(device_ok(model, res["device"]["fit"], res["device"]["replay"]))
        res["device"]["allow_any_device"] = bool(a.allow_any_device)
        res["best_state_loaded_at_fit"] = st.get("best_state_loaded")
        res["completed"] = True
    except BaseException as e:                                                # noqa: BLE001
        traceback.print_exc()
        res["completed"] = False; res["error"] = type(e).__name__
    res["end"] = time.time()
    res_path.write_text(json.dumps(res, indent=1, default=str))
    sys.stdout.flush(); sys.stderr.flush()
    status(f"{name}: {kind} {'finished' if res['completed'] else 'failed (' + res.get('error', '') + ')'}; "
           f"record sha256 {sha256(res_path)}")
    os._exit(0 if res["completed"] else 1)


def cmd_replay(a, child="replay1"):
    rc = 0
    for s in a.states:
        cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), child, s, "--work", str(a.work)]
        cmd += ["--private_root", str(a.private_root), "--kit", str(a.kit), "--code_kit", str(a.code_kit)]
        cmd += ["--fault", a.fault] if a.fault else []
        cmd += ["--zip", str(Path(a.zip).resolve())] if a.zip else []   # the child changes its directory
        rc |= subprocess.run(cmd).returncode
    sys.exit(1 if rc else 0)


# ---------------------------------------------------------------------------------------------------- cpu replay
def cmd_cpu(a):
    import scipy.sparse as sp
    sdir = Path(a.private_root) / "results" / "state"
    out = {}
    for rp in sorted(sdir.glob("*.capture.json")):
        recs = json.loads(rp.read_text())
        if not (isinstance(recs, list) and recs and isinstance(recs[0], dict) and "captures" in recs[0]):
            continue
        rec = recs[0]
        for c in rec["captures"]:
            base = sdir / f"{rec['name']}__{c['file'][:-4]}"
            r = {"record": rp.name, "name": rec["name"]}
            try:
                lg = np.load(f"{base}.ledger.npz")
                r["design_sha_ok"] = sha256(f"{base}.design.npz") == c.get("design_sha256")
                try:
                    X = sp.load_npz(f"{base}.design.npz")
                except Exception:                                         # noqa: BLE001 (dense design)
                    X = np.load(f"{base}.design.npz")["X"]
                if Path(f"{base}.model.json").exists():
                    import xgboost as xgb
                    r["model_sha_ok"] = sha256(f"{base}.model.json") == c.get("model_sha256")
                    bst = xgb.Booster(); bst.load_model(f"{base}.model.json")
                    p2 = bst.predict(xgb.DMatrix(X), iteration_range=tuple(c["iteration_range"]))
                else:
                    from sklearn.linear_model import LogisticRegression
                    r["model_sha_ok"] = sha256(f"{base}.model.npz") == c.get("model_sha256")
                    mdl = np.load(f"{base}.model.npz")
                    clf = LogisticRegression(); clf.coef_ = mdl["coef"]; clf.intercept_ = mdl["intercept"]
                    clf.classes_ = mdl["classes"]
                    p2 = clf.predict_proba(X)[:, 1]
                r.update(compare_scores(lg["p"], p2))
                if not (r["design_sha_ok"] and r["model_sha_ok"]):
                    r["status"] = "exceeds"; r["why"] = "model or design file differs from the capture record"
            except Exception as e:                                            # noqa: BLE001
                r.update(status="exceeds", why=f"{type(e).__name__}: {e}")
            out[c["file"]] = r
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    p = W / "cpu_replay.json"
    p.write_text(json.dumps(out, indent=1))
    st = sorted({v["status"] for v in out.values()})
    status(f"cpu replay of {len(out)} captures; statuses {st}; record sha256 {sha256(p)}")
    sys.exit(0 if out and st == ["exact"] else 1)


# ---------------------------------------------------------------------------------------------------- design rebuild
def same_design(X, base):
    """bit-for-bit comparison of a rebuilt design matrix with the saved one (dense: values and missing positions)."""
    import scipy.sparse as sp
    try:
        S = sp.load_npz(f"{base}.design.npz")
    except Exception:                                                     # noqa: BLE001 (dense design)
        S = np.load(f"{base}.design.npz")["X"]
    out = {"shape_rebuilt": list(X.shape), "shape_saved": list(S.shape)}
    if tuple(X.shape) != tuple(S.shape):
        out.update(equal=False, why="shape differs")
        return out
    if sp.issparse(X) or sp.issparse(S):
        A, B = sp.csr_matrix(X).astype(np.float64), sp.csr_matrix(S).astype(np.float64)
        Dm = (A != B).tocoo()
        out.update(equal=bool(Dm.nnz == 0), cells_differing=int(Dm.nnz), columns_differing=int(len(set(Dm.col.tolist()))))
    else:
        A, B = np.asarray(X), np.asarray(S)
        neq = ~((A == B) | (np.isnan(A) & np.isnan(B)))
        out.update(equal=bool(not neq.any() and A.dtype == B.dtype), dtype=[str(A.dtype), str(B.dtype)],
                   cells_differing=int(neq.sum()), columns_differing=int(neq.any(0).sum()))
    return out


def design1(a):
    import torch  # noqa: F401  (same import order as the fit)
    rp = Path(a.states[0])
    rec = json.loads(rp.read_text())[0]
    name = rec["name"]
    W = Path(a.work) / "design"; W.mkdir(parents=True, exist_ok=True)
    out_dir, res_path = W / name, W / f"{name}.json"
    if out_dir.exists() or res_path.exists():
        status(f"{name}: refused: a design rebuild of this record exists already"); sys.exit(2)
    out_dir.mkdir()
    redirect(W / f"{name}.log")
    status(f"{name}: design rebuild started")
    sdir = Path(a.private_root) / "results" / "state"
    res = {"record": rp.name, "record_sha256": sha256(rp), "trace_sha256": sha256(__file__), "files": {},
           "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "start": time.time()}
    try:
        script = Path(rec["script"]).name
        if script not in DESIGN_CODE:
            raise RuntimeError(f"no registered feature-construction code for {script}")
        kit = Path(a.code_kit)
        path = kit / DESIGN_CODE[script][0] / script
        code = {script: sha256(path)}
        if code[script] != DESIGN_CODE[script][1]:
            raise RuntimeError(f"{script} differs from its registered hash")
        if script != "kt25_bestlrplus.py":
            code.update({m: sha256(kit / "ours" / m) for m in PROBE_MODULES})
            code["kt12b_generic.py"] = sha256(kit / "ours" / "kt12b_generic.py")
            bad = [m for m, h in PROBE_MODULES.items() if code[m] != h]
            if bad or code["kt12b_generic.py"] != DESIGN_CODE["kt12b_generic.py"][1]:
                raise RuntimeError(f"probe modules differ from their registered hashes: {bad}")
        res["registered_code_sha256"] = code
        for k in ENV_KEYS:
            v = (rec.get("env") or {}).get(k)
            if v is not None:
                os.environ[k] = v
        os.environ["XGB_DEVICE"] = "cpu"
        if script == "kt14p5_var.py":
            os.environ.update(KC_SWITCHES)
        caps = {c["file"]: c for c in rec["captures"]}
        expected = set(caps)
        if script != "kt25_bestlrplus.py":                      # the saved booster in place of training
            import xgboost
            mj = {c.get("model_sha256") for c in caps.values()}
            if len(mj) != 1:
                raise RuntimeError("the captures of one run hold different boosters")
            c0 = next(iter(caps.values()))
            mpath = sdir / f"{name}__{c0['file'][:-4]}.model.json"
            if sha256(mpath) != c0.get("model_sha256"):
                raise RuntimeError("saved booster differs from its capture record")
            calls = []

            def train(params, dtrain, *x, **k):
                calls.append(1)
                b = xgboost.Booster(); b.load_model(str(mpath))
                b.set_attr(best_iteration=str(int(c0["iteration_range"][1]) - 1))
                return b
            xgboost.train = train
            res["booster"] = "saved booster used in place of xgboost.train"
        orig_save = np.save
        done = set()

        def save(file, arr, *x, **k):
            fn = Path(str(file)).name
            if fn in expected:
                L = sys._getframe(1).f_locals
                if "Xte" in L:
                    X, ro, po, y = L["Xte"], L["ro"], L["po"], L["yte"]
                else:
                    X, ro, po, y = L["X"], L["ro"], L["po"], L["y"]
                base = sdir / f"{name}__{fn[:-4]}"
                lg = np.load(f"{base}.ledger.npz")
                r = same_design(X, base)
                r["keys_equal"] = bool(np.array_equal(np.asarray(ro), lg["ro"]) and np.array_equal(np.asarray(po), lg["po"])
                                       and np.array_equal(np.asarray(y, np.float64), np.asarray(lg["y"], np.float64)))
                r["design_sha_matches_capture"] = sha256(f"{base}.design.npz") == caps[fn].get("design_sha256")
                res["files"][fn] = r
                done.add(fn)
                if done == expected:
                    raise _Done()
            return None                                       # nothing is written
        np.save = save
        sys.argv = [str(path)] + set_opt(list(rec["argv"]), "--out", str(out_dir))
        os.chdir(kit / "ours")
        try:
            runpy.run_path(str(path), run_name="__main__")
            raise RuntimeError(f"the script ended before every design was rebuilt: {sorted(expected - done)}")
        except _Done:
            pass
        np.save = orig_save
        if script != "kt25_bestlrplus.py" and len(calls) != 1:
            raise RuntimeError(f"xgboost.train called {len(calls)} times (one fold per run expected)")
        res["completed"] = True
    except BaseException as e:                                            # noqa: BLE001
        traceback.print_exc()
        res["completed"] = False; res["error"] = f"{type(e).__name__}: {e}"[:300]
    res["end"] = time.time()
    res_path.write_text(json.dumps(res, indent=1, default=str))
    ok = res["completed"] and all(v["equal"] and v["keys_equal"] for v in res["files"].values())
    sys.stdout.flush(); sys.stderr.flush()
    status(f"{name}: design rebuild {'finished' if res['completed'] else 'failed'}; designs "
           f"{'all equal' if ok else 'NOT all equal'}; record sha256 {sha256(res_path)}")
    os._exit(0 if ok else 1)


def cmd_design(a):
    sdir = Path(a.private_root) / "results" / "state"
    rc = 0
    for rp in sorted(sdir.glob("*.capture.json")):
        recs = json.loads(rp.read_text())
        if not (isinstance(recs, list) and recs and isinstance(recs[0], dict) and "captures" in recs[0]):
            continue
        folds = {int(m_.group(1)) for c in recs[0]["captures"] for m_ in [re.search(r"_fold(\d+)\.npy$", c["file"])] if m_}
        if a.fold is not None and folds != {a.fold}:
            continue
        cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "design1", str(rp), "--work", str(a.work),
               "--private_root", str(a.private_root), "--kit", str(a.kit), "--code_kit", str(a.code_kit)]
        rc |= subprocess.run(cmd).returncode
    sys.exit(1 if rc else 0)


# ---------------------------------------------------------------------------------------------------- table
def _read(p):
    import pandas as pd
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def _toks(s):
    return str(s).split(",")


class Data:
    """the test file, list B and the strict key map, read once (append 3, 3.10, 5, 6.11)."""

    def __init__(self, priv):
        import pandas as pd
        g = priv / "data" / D
        self.T = float(json.loads((g / "gt_info.json").read_text())["T"])
        te, bte = _read(g / TE), _read(priv / "manifest" / "B_S" / TE)
        self.uid = te["uid"].astype(int).to_numpy()
        self.q = [np.array(_toks(s), np.int64) for s in te["questions"]]
        self.c = [np.array([int(x.split("_")[0]) for x in _toks(s)], np.int64) for s in te["concepts"]]
        self.r = [np.array(_toks(s), np.int64) for s in te["responses"]]
        self.t = [np.array(_toks(s), np.float64) for s in te["timestamps"]]
        self.sm = [np.array(_toks(s), np.int64) for s in te["selectmasks"]]
        self.tid = [np.array(_toks(s), np.int64) for s in bte["timestamps"]]
        self.scored = [(i, p) for i in range(len(self.q)) for p in range(1, len(self.q[i]))
                       if self.t[i][p] >= self.T and self.sm[i][p] == 1 and self.r[i][p] in (0, 1) and self.q[i][p] >= 0]
        self.scored_set = set(self.scored)
        self.km = pd.read_csv(g / "test_strict_keys.csv")
        st, bst = _read(g / "test_strict_sequences_quelevel.csv"), _read(priv / "manifest" / "B_strict" / "test_strict_sequences_quelevel.csv")
        self.sq = [np.array(_toks(s), np.int64) for s in st["questions"]]
        self.sc = [np.array([int(x.split("_")[0]) for x in _toks(s)], np.int64) for s in st["concepts"]]
        self.sr = [np.array(_toks(s), np.int64) for s in st["responses"]]
        self.stid = [np.array(_toks(s), np.int64) for s in bst["timestamps"]]
        labels = [self.r[i][p] for i, p in self.scored]
        self.both_classes = bool(0 in labels and 1 in labels)


def mapping_main(L, export, neural, Dt):
    """12.2 correspondence for one test export and its ledger: post-T keys equal the registered scored keys (each once),
    labels, channels (neural), one source transaction per key."""
    ro, po = np.asarray(L["ro"], np.int64), np.asarray(L["po"], np.int64)
    out = {}
    keys = list(zip(ro.tolist(), po.tolist()))
    post = [k for k in keys if Dt.t[k[0]][k[1]] >= Dt.T]
    out["duplicates"] = len(post) - len(set(post))
    out["missing"] = len(Dt.scored_set - set(post))
    out["extra"] = len(set(post) - Dt.scored_set)
    out["excluded_before_T"] = len(keys) - len(post)
    out["row_head_positions_after_T"] = int(sum(int(Dt.t[i][0] >= Dt.T) for i in range(len(Dt.t))))
    y = np.array([Dt.r[i][p] for i, p in keys], np.float64)
    out["labels_ok"] = bool(np.array_equal(y, np.asarray(L["y"], np.float64)) and
                            np.array_equal(np.asarray(export[3], np.float64), np.asarray(L["y"], np.float64)))
    if neural:
        q = np.array([Dt.q[i][p] for i, p in keys]); c = np.array([Dt.c[i][p] for i, p in keys])
        out["channels_ok"] = bool(np.array_equal(q, np.asarray(L["q"])) and np.array_equal(c, np.asarray(L["c"])))
    tids = [int(Dt.tid[i][p]) for i, p in Dt.scored]
    out["unique_source_transactions"] = bool(len(set(tids)) == len(tids) and min(tids) >= 0)
    out["ok"] = bool(out["duplicates"] == 0 and out["missing"] == 0 and out["extra"] == 0 and out["labels_ok"]
                     and out.get("channels_ok", True) and out["unique_source_transactions"])
    return out


def mapping_strict(L, export, neural, Dt):
    """the strict export: every strict row scored once, at its key position, with the key's question, KC, label and
    source transaction (6.11)."""
    km = Dt.km
    ro, po = np.asarray(L["ro"], np.int64), np.asarray(L["po"], np.int64)
    out = {"rows": int(len(km)), "scored": int(len(ro))}
    seen = set(ro.tolist())
    pos_ok, ch_ok, lab_ok, tid_ok = True, True, True, True
    want = {int(sr): len(str(p).split()) - 1 for sr, p in zip(km["strict_row"], km["positions"])}
    main = {int(sr): (int(a), int(b)) for sr, a, b in zip(km["strict_row"], km["main_row"], km["main_pos"])}
    for k, (r, p) in enumerate(zip(ro.tolist(), po.tolist())):
        if want.get(r) != p:
            pos_ok = False; continue
        a, b = main[r]
        lab_ok &= int(Dt.sr[r][p]) == int(Dt.r[a][b]) == int(L["y"][k])
        tid_ok &= int(Dt.stid[r][p]) == int(Dt.tid[a][b])
        if neural:
            ch_ok &= int(L["q"][k]) == int(Dt.sq[r][p]) == int(Dt.q[a][b]) and int(L["c"][k]) == int(Dt.sc[r][p]) == int(Dt.c[a][b])
    out.update(each_row_once=bool(len(seen) == len(ro) == len(km) and seen == set(want)), positions_ok=pos_ok,
               labels_ok=lab_ok and bool(np.array_equal(np.asarray(export[3], np.float64), np.asarray(L["y"], np.float64))),
               channels_ok=ch_ok, source_transactions_ok=tid_ok)
    out["ok"] = bool(out["each_row_once"] and pos_ok and out["labels_ok"] and ch_ok and tid_ok)
    return out


def captures_index(sdir):
    """export file name -> (task name, capture record, kind)."""
    idx = {}
    for rp in sorted(sdir.glob("*.capture.json")):
        recs = json.loads(rp.read_text())
        if recs and isinstance(recs[0], dict) and "captures" in recs[0]:
            for c in recs[0]["captures"]:
                idx.setdefault(c["file"], []).append((recs[0]["name"], c, "cpu", recs[0]))
        else:
            name = rp.name[:-len(".capture.json")]
            for c in recs:
                idx.setdefault(c.get("file"), []).append((name, c, "neural", None))
    return idx


def read_sacct(path):
    jobs = {}
    if not path:
        return None
    for ln in Path(path).read_text().splitlines():
        f = ln.strip().split("|")
        if len(f) < 4 or "." in f[0] or not f[0].strip():
            continue
        jobs[f[0].strip()] = {"name": f[1].strip(), "state": f[2].strip(), "exit": f[3].strip()}
    return jobs


def binding_neural(name, st_env, kit, runs_dir, best_loaded):
    """修35 (append 5c 3.2): one attempt (one private run log), its job equals the done record and the state's job, and
    the state holds the framework's best state."""
    logs = sorted(p.name for p in runs_dir.glob(f"{name}__*.log"))
    done = sorted(p.name for p in (kit / "wq" / "done").glob(f"*/0050_{name}__*"))
    jobs_log = {n[len(name) + 2:].split("__")[0] for n in logs}
    jobs_done = {n.rsplit("__", 1)[1] for n in done}
    job_state = str((st_env or {}).get("SLURM_JOB_ID"))
    out = {"attempts": len(logs), "done_records": len(done), "best_state_loaded": best_loaded}
    out["first_pass_bound"] = bool(len(logs) == 1 and len(done) == 1 and jobs_log == jobs_done == {job_state}
                                   and best_loaded is True)
    out["status"] = "first_pass_bound" if out["first_pass_bound"] else ("retried_unverified" if len(logs) > 1 else "unverified")
    return out


def binding_cpu(rec, sacct):
    job = str((rec.get("env") or {}).get("SLURM_JOB_ID"))
    out = {"job": job}
    if sacct is None:
        out.update(first_pass_bound=False, status="unverified (no sacct file)")
        return out
    j = sacct.get(job)
    same = [k for k, v in sacct.items() if j and v["name"] == j["name"]]
    out.update(job_state=j and j["state"], job_exit=j and j["exit"], jobs_with_this_name=len(same))
    out["first_pass_bound"] = bool(j and j["state"].startswith("COMPLETED") and j["exit"] == "0:0" and len(same) == 1)
    out["status"] = "first_pass_bound" if out["first_pass_bound"] else "unverified"
    return out


def sh113(test_q_times, test_seq_rows_tids, test_q_tids, T, maxlen=200, min_len=3):
    """append 5c 3.4 甲 (SH113), label-free. test_q_times / test_q_tids: per test learner the kept sequence before the
    200-step cut (test_quelevel: times and source ids); test_seq_rows_tids: the ids in the cut sequence file.
    Candidate target = a kept transaction at or after T that is not the first position of its row; it is kept with
    the help of a later valid answer when it sits at position 1 of its row (the row reaches 3 positions only through a
    later one); dropped as a short piece when its piece has fewer than 3 positions (E8)."""
    in_file = set(int(x) for row in test_seq_rows_tids for x in row if int(x) >= 0)
    c = {"dependent_targets": 0, "dependent_learners": 0, "dropped_short_targets": 0, "dropped_short_learners": 0,
         "row_head_positions_after_T": 0, "candidates_kept": 0, "reconciled": True}
    for times, tids in zip(test_q_times, test_q_tids):
        n = len(times); dep = drop = False
        for k in range(n):
            if times[k] < T:
                continue
            seg, sp_ = k // maxlen, k % maxlen
            seglen = min(maxlen, n - seg * maxlen)
            kept = seglen >= min_len
            c["reconciled"] &= kept == (int(tids[k]) in in_file)
            if sp_ == 0:
                c["row_head_positions_after_T"] += kept
                continue
            if not kept:
                c["dropped_short_targets"] += 1; drop = True
                continue
            c["candidates_kept"] += 1
            if sp_ == 1:
                c["dependent_targets"] += 1; dep = True
        c["dependent_learners"] += dep; c["dropped_short_learners"] += drop
    return c


def sh124(tx, gtv_rows, T, km, test_t, test_uid):
    """append 5c 3.4 乙 (SH124), label-free. gtv_rows: (fold, [source ids]) of the G-arm training file; tx: tid -> (start,
    end or None, status). Per fold: late (end > T) and unknown-time labels used for fitting, early stopping, donor tables
    and CoKT's peer index; T, T_late, and keys / learners before and after the T_late and non-empty-history filters."""
    pos = []
    for f, tids in gtv_rows:
        for b in tids:
            s, e, stt = tx.get(int(b), (None, None, "unknown_transaction"))
            pos.append((int(f), "unknown" if stt != "ok" else ("late" if e > T else "ontime"), e if stt == "ok" else None))
    late_ends = [e for _, k, e in pos if k == "late"]
    T_late = max([T] + late_ends)
    per = {}
    for k in range(5):
        def cnt(sel):
            return {"late": sum(1 for f, kk, _ in pos if sel(f) and kk == "late"),
                    "unknown": sum(1 for f, kk, _ in pos if sel(f) and kk == "unknown"),
                    "positions": sum(1 for f, _, _ in pos if sel(f))}
        fit = cnt(lambda f: f != k)
        per[k] = {"fitting": fit, "early_stopping": cnt(lambda f: f == k), "donor_tables": fit, "cokt_peer_index": fit}
    P = km[km["kind"] == "P"]
    st = np.array([test_t[int(a)][int(b)] for a, b in zip(P["main_row"], P["main_pos"])], np.float64)
    nonempty = (P["n_avail"].to_numpy() > 0)
    ok_t = st >= T_late
    u = np.array([test_uid[int(a)] for a in P["main_row"]])

    def kl(m):
        return {"keys": int(m.sum()), "learners": int(len(set(u[m].tolist())))}
    return {"T": T, "T_late": T_late, "T_late_minus_T_ms": T_late - T, "per_fold": per,
            "keys_all": kl(np.ones(len(P), bool)), "keys_start_at_or_after_T_late": kl(ok_t),
            "keys_nonempty_strict_history": kl(nonempty), "keys_both_filters": kl(ok_t & nonempty)}


def e5_counts(bad_by_learner, keys_by_learner):
    """append 5b 1.5 (check 1), label-free: (i) rows of scoring learners removed by E5; (ii) scored keys r with an
    E5-removed transaction h of the same learner ordered before r by (start_time, id) and not submitted when r was
    opened (end_h > start_r, or end_h unknown). bad_by_learner: sid -> [(start, tid, end or None)]; keys_by_learner:
    sid -> [(start_r, tid_r)]."""
    i_rows, ii = 0, 0
    for sid, keys in keys_by_learner.items():
        bad = bad_by_learner.get(sid, [])
        i_rows += len(bad)
        for sr, tr in keys:
            ii += any((s_, t_) < (sr, tr) and (e_ is None or e_ > sr) for s_, t_, e_ in bad)
    return {"e5_rows_of_scoring_learners": i_rows, "affected_scored_keys": ii}


def e5_inputs(zip_path, split_path, Dt, DC, tx):
    """E1-E4 as the converter (integer ids, first row of a duplicated id, parseable start), then the E5 validity flag of
    each test learner's rows; answer_state is reduced to that flag at once and never counted by value. Both sides are
    grouped by the raw student_id: a scored key takes the student id of its source transaction (list B -> ZIP), since
    the uid of the sequence file is pyKT's mapped index. Returns (bad, keys, scored keys whose source transaction has
    no student id in the ZIP)."""
    import io
    import zipfile
    import pandas as pd
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read(DC.INNER)))
    df = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), dtype=str, keep_default_na=False, encoding="utf-8-sig",
                     usecols=["id", "student_id", "question_id", "start_time", "answer_state"])
    df["valid"] = df["answer_state"].str.strip().str.lower().isin({"true", "false", "1", "0", "t", "f"})
    df = df.drop(columns=["answer_state"])
    ok = (df["id"].str.strip().str.fullmatch(r"[+-]?\d+") & df["student_id"].str.strip().str.fullmatch(r"[+-]?\d+")
          & df["question_id"].str.strip().str.fullmatch(r"[+-]?\d+"))
    df = df[ok].assign(tid=lambda x: x["id"].str.strip().astype(np.int64),
                       sid=lambda x: x["student_id"].str.strip().astype(np.int64))
    df = df.drop_duplicates("tid", keep="first")
    sp = pd.read_csv(split_path, dtype={"student_id": np.int64})
    test = set(sp.loc[sp["role"] == "test", "student_id"].tolist())
    bad = {}
    for sid, tid, v in zip(df["sid"], df["tid"], df["valid"]):
        s_, e_, st_ = tx.get(int(tid), (None, None, "unknown"))
        if sid in test and not v and s_ is not None:
            bad.setdefault(int(sid), []).append((s_, int(tid), e_ if st_ == "ok" else None))
    sid_of = dict(zip(df["tid"].tolist(), df["sid"].tolist()))
    keys, unmatched = {}, 0
    for i, p in Dt.scored:
        tid = int(Dt.tid[i][p]); s_ = tx.get(tid, (None,))[0]
        sid = sid_of.get(tid)
        if sid is None:
            unmatched += 1; continue
        keys.setdefault(int(sid), []).append((s_ if s_ is not None else float(Dt.t[i][p]), tid))
    return bad, keys, unmatched


def fixed_shape_record(W, name, sdir, model):
    """append 5i: the isoaudit record of a neural cell and whether the table counts it as 修34 evidence (see the module
    docstring). IEKT keeps its own evidence path (fixed_stream_flip, keyed_identical, rank_equivalent)."""
    p = W / "isoaudit" / f"{name}.isoaudit.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    fs, dev, sp = j.get("fixed_shape_perturbation") or {}, j.get("device") or {}, sdir / f"{name}.pt"
    checks = {"completed": bool(j.get("completed")),
              "same_state": bool(sp.exists() and j.get("state_sha256") == sha256(sp)),
              "same_card_as_fit": bool(dev.get("fit") is not None and dev.get("fit") == dev.get("replay")),
              "weights_loaded": bool(j.get("weights_loaded")),
              "side_arrays_equal_to_state": bool(all((j.get("side_arrays_equal_to_state") or {}).values())),
              "cokt_cache_matches_state": bool((j.get("cokt_cache") or {}).get("sha_matches_state"))
              if ("cokt_cache" in j or "cokt" in name) else True,
              "no_planted_fault": not j.get("planted_fault"),
              # the audited route is the production route: same keys, scores within the replay standard of append
              # 5g (exact or within_tol, TOL as compare_scores)
              "batched_matches_fit_ledger": bool((j.get("batched_vs_fit_ledger") or {}).get("status") in REPLAY_OK
                                                 and (j.get("batched_vs_fit_ledger") or {}).get("keys_equal") is True),
              "same_trace_code": j.get("trace_sha256") == sha256(__file__),
              "fixed_shape_perturbation_proven": bool(fs.get("proven"))}
    applies = model != "iekt"
    return {"accepted": bool(applies and all(checks.values())), "applies_to_model": applies, "checks": checks,
            "why_not_accepted": ([] if applies else ["IEKT keeps its own evidence path"])
            + [k for k, v in checks.items() if not v] + list(fs.get("why_not_proven") or []),
            "fixed_shape_perturbation": fs, "alone_vs_batched": j.get("alone_vs_batched"),
            "batched_vs_fit_ledger": j.get("batched_vs_fit_ledger"), "device": dev,
            "trace_sha256": j.get("trace_sha256"), "record_sha256": sha256(p)}


def compare_tables(prev, new):
    """append 5i: the regenerated table against the stamped one. Everything must be equal except the isolation fields
    (evidence_5c.isolation_proven / isolation_type), the per-cell detail and _meta. Returns the differing paths."""
    diff = []
    for k in sorted(set(prev) | set(new)):
        if k in ("_meta", "cells"):
            continue
        if json.dumps(prev.get(k), sort_keys=True, default=str) != json.dumps(new.get(k), sort_keys=True, default=str):
            diff.append(k)
    pc, nc = prev.get("cells", {}), new.get("cells", {})
    for c in sorted(set(pc) | set(nc)):
        a_, b_ = dict(pc.get(c) or {}), dict(nc.get(c) or {})
        for x in (a_, b_):
            x.pop("detail", None)
            x["evidence_5c"] = {"binding_ok": (x.get("evidence_5c") or {}).get("binding_ok")}
        if json.dumps(a_, sort_keys=True, default=str) != json.dumps(b_, sort_keys=True, default=str):
            diff.append(f"cells/{c}")
    return diff


def cmd_table(a):
    LG = ledger_mod()
    priv, kit = Path(a.private_root), Path(a.kit)
    R, sdir, W = priv / "results", priv / "results" / "state", Path(a.work)
    if Path(a.out).exists():
        status("refused: the eligibility table exists already (it is written once, append 3, 12.3)"); sys.exit(2)
    if not (W / "cpu_replay.json").exists():
        status("refused: no cpu replay record (run the cpu subcommand first)"); sys.exit(2)
    redirect(W / "table.log")                   # library warnings go to the private log; status lines stay on stdout
    Dt = Data(priv)
    caps = captures_index(sdir)
    cpu_rep = json.loads((W / "cpu_replay.json").read_text())
    sacct = read_sacct(a.sacct)
    chk = priv / "checks"
    xl = json.loads((chk / "xlearner.json").read_text()).get("all_pass") if (chk / "xlearner.json").exists() else None
    pla = chk / "probe_leak_audit.txt"
    probe_audit = bool(pla.exists() and re.search(r"rows with any difference: 0\b", pla.read_text()))
    design = {}
    for dp in sorted((W / "design").glob("*.json")) if (W / "design").exists() else []:
        dj = json.loads(dp.read_text())
        for fn, v in dj.get("files", {}).items():
            design[fn] = dict(v, completed=dj.get("completed"), record_sha256=sha256(dp))
    cells, extra = {}, {}
    for m, stem, kind in SERIES:
        for k in range(5):
            ex, sx = R / f"{stem}_test_fold{k}.npy", R / f"{stem}_test_strict_fold{k}.npy"
            key = f"{m}|{k}"
            ev = {"mapping_ok": False, "ledger": None, "replay": None, "audits_ok": None, "probes": {},
                  "strict_ledger": None, "both_classes": Dt.both_classes}
            info = {"export": ex.exists(), "strict_export": sx.exists()}
            hits = caps.get(ex.name, [])
            if not ex.exists() or len(hits) != 1:
                info["why"] = "export missing" if not ex.exists() else f"{len(hits)} capture records for this export"
                cells[(m, k)] = ev; extra[key] = info
                continue
            name, cap, ckind, crec = hits[0]
            neural = ckind == "neural"
            arr = np.load(ex)
            info["export_sha_matches_capture"] = sha256(ex) == cap.get("export_sha256")
            lpath = sdir / f"{name}__{ex.name[:-4]}.ledger.npz"
            if lpath.exists():
                L = dict(np.load(lpath))
                idn = LG.identity(arr, np.stack([L["ro"], L["po"]]), L["p"], deterministic=bool(cap.get("deterministic", True)))
                ev["ledger"] = idn["status"] if info["export_sha_matches_capture"] else "fail"
                info["identity"] = {k_: v for k_, v in idn.items() if k_ != "why"}
                mp = mapping_main(L, arr, neural, Dt)
                ev["mapping_ok"] = mp["ok"]; info["mapping"] = mp
            # strict export
            scap = (cap.get("strict") if neural else
                    next((c for c in (crec or {}).get("captures", []) if c["file"] == sx.name), None))
            slp = sdir / f"{name}__{sx.name[:-4]}.ledger.npz"
            if sx.exists() and scap and slp.exists():
                SL = dict(np.load(slp)); sarr = np.load(sx)
                sid = LG.identity(sarr, np.stack([SL["ro"], SL["po"]]), SL["p"], deterministic=bool(scap.get("deterministic", True)))
                sm_ = mapping_strict(SL, sarr, neural, Dt)
                sha_ok = sha256(sx) == scap.get("export_sha256")
                ev["strict_ledger"] = sid["status"] if (sha_ok and sm_["ok"]) else "fail"
                info["strict"] = {"identity": sid["status"], "sha_matches_capture": sha_ok, "mapping": sm_}
            # replay, audits, binding, isolation
            if neural:
                rp = W / "replay" / f"{name}.replay.json"
                rj = json.loads(rp.read_text()) if rp.exists() else None
                import torch
                st = torch.load(sdir / f"{name}.pt", weights_only=False, map_location="cpu") if (sdir / f"{name}.pt").exists() else {}
                info["binding"] = binding_neural(name, st.get("env"), kit, priv / "runs", st.get("best_state_loaded"))
                if rj and rj.get("completed"):
                    t_, s_ = rj["replay_test"], rj["replay_strict"]
                    ev["replay"] = {"exact": "exact", "within_tol": "within_tol"}.get(t_["status"], "exceeds")
                    ev["replay_max_abs_diff"] = t_.get("max_abs_diff"); ev["replay_keys_over_tol"] = t_.get("keys_over_tol")
                    dev_ok = rj["device"].get("rule_ok") or (a.allow_any_device and rj["device"].get("allow_any_device"))
                    ev["audits_ok"] = bool(rj["audits"]["ok"] and rj["weights_loaded"]
                                           and all(rj["side_arrays_equal_to_state"].values()))
                    ev["probes"] = rj["audits"]["probes"]
                    info["replay"] = {"test": t_, "strict": s_, "device": rj["device"], "device_rule_ok": bool(dev_ok),
                                      "wiring": rj["audits"]["wiring"],
                                      "weights_loaded": rj["weights_loaded"],
                                      "side_arrays_equal_to_state": rj["side_arrays_equal_to_state"],
                                      "audits": {k_: rj["audits"][k_] for k_ in ("ok", "audited_keys", "failures",
                                                                                 "max_abs_change", "probe_changed_share")},
                                      "record_sha256": sha256(rp)}
                    if not dev_ok:                       # neither the replay nor its audits count (12.2 devices)
                        ev["replay"] = None; ev["audits_ok"] = False
                        info["replay"]["why"] = "replay device outside the rule of 12.2"
                    if s_["status"] not in ("exact", "within_tol") and ev["strict_ledger"] in ("exact", "order_equivalent"):
                        info["strict_replay_beyond_tolerance"] = True
                    info["isolation"] = rj["isolation"]
                    fsr = fixed_shape_record(W, name, sdir, m)                  # append 5i
                    if fsr is not None:
                        info["isolation_fixed_shape"] = fsr
                        if fsr["accepted"] and not rj["isolation"].get("proven"):
                            info["isolation"] = dict(rj["isolation"], proven=True, type="fixed_shape_perturbation")
                    if "cokt_m36" in rj:
                        info["cokt_m36"] = rj["cokt_m36"]
                    if "cokt" in name or "cokt_cache" in rj:       # CoKT: the loaded peer cache must be the state's
                        info["cokt_cache"] = rj.get("cokt_cache")
                        if not (rj.get("cokt_cache") or {}).get("sha_matches_state"):
                            ev["audits_ok"] = False
                            info["replay"]["why_cache"] = "CoKT peer cache differs from the hash in the state or unchecked"
                else:                                    # the audits are applicable and were not run
                    ev["audits_ok"] = False
                    info["replay"] = {"missing_or_failed": True}
                    info["isolation"] = {"proven": False, "type": None, "why": "no completed replay"}
            else:
                cr = cpu_rep.get(ex.name)
                ev["replay"] = None if cr is None else {"exact": "exact", "within_tol": "within_tol"}.get(cr["status"], "exceeds")
                if cr is not None:
                    ev["replay_max_abs_diff"] = cr.get("max_abs_diff"); ev["replay_keys_over_tol"] = cr.get("keys_over_tol")
                if not (cr and cr.get("model_sha_ok") and cr.get("design_sha_ok")):    # 5g 2.1: hashes must agree
                    ev["ledger"] = "fail"
                    info["ledger_fail_why"] = "model or design file hash differs from the capture record, or no cpu replay"
                cs = cpu_rep.get(sx.name)
                if ev["strict_ledger"] in ("exact", "order_equivalent") and not (
                        cs and cs.get("model_sha_ok") and cs.get("design_sha_ok")):
                    ev["strict_ledger"] = "fail"
                info["replay"] = cr
                info["strict_replay"] = cs
                info["binding"] = binding_cpu(crec or {}, sacct)
                if m == "probe":
                    ev["audits_ok"] = bool(probe_audit and xl is True)
                elif m in TREES:
                    ev["audits_ok"] = None if xl is None else bool(xl)
                info["audit_sources"] = {"probe_prefix_audit_6_5": probe_audit, "xlearner_6_8": xl,
                                         "note": "6.5 and 6.8 ran on the full probe's scoring entry; -trans, the KC-"
                                                 "restricted probe and Best-LR+ carry them as registered in append 5c 3.1"}
                info["isolation"] = {"proven": bool(xl is True), "type": "dependency_6_8" if xl is True else None}
                dz, dzs = design.get(ex.name), design.get(sx.name)            # 12.2: design rows rebuilt
                info["design_rebuild"] = {"test": dz, "strict": dzs}
                if not (dz and dz.get("completed") and dz.get("equal") and dz.get("keys_equal")):
                    ev["audits_ok"] = False
                    info["design_rebuild"]["why"] = "test design not rebuilt or differs from the saved design"
                if ev["strict_ledger"] in ("exact", "order_equivalent") and not (
                        dzs and dzs.get("completed") and dzs.get("equal") and dzs.get("keys_equal")):
                    ev["strict_ledger"] = "fail"
            cells[(m, k)] = ev
            extra[key] = info
    table = LG.eligibility(cells)
    # append 5c fields applied by s9_extra.py at confirmation level
    for key, info in extra.items():
        c = table["cells"][key]
        c["evidence_5c"] = {"binding_ok": bool((info.get("binding") or {}).get("first_pass_bound")),
                            "isolation_proven": bool((info.get("isolation") or {}).get("proven")),
                            "isolation_type": (info.get("isolation") or {}).get("type")}
        c["detail"] = info
    m36 = {}
    for k in range(5):
        x = extra.get(f"cokt|{k}", {}).get("cokt_m36")
        m36[k] = {"ok": bool(x and x.get("ok")), "evidence": (x or {}).get("evidence"),
                  "targets_with_hidden_rows": (x or {}).get("targets_with_hidden_rows")}
    table["cokt_m36"] = m36
    # SH113 and SH124 counts (label-free)
    g = priv / "data" / D
    teq, bteq = _read(priv / "data" / "dbe_kt22" / TEQ), _read(priv / "manifest" / "B_S" / TEQ)
    table["sh113"] = sh113([np.array(_toks(s), np.float64) for s in teq["timestamps"]],
                           [_toks(s) for s in _read(priv / "manifest" / "B_S" / TE)["timestamps"]],
                           [_toks(s) for s in bteq["timestamps"]], Dt.T)
    plog = priv / "data" / "dbe_kt22" / "prepare_log.json"
    if plog.exists():
        table["sh113"]["E7_rows_and_learners_by_role"] = json.loads(plog.read_text()).get("E7")
    if a.zip:
        DC = load_mod("dbe_kt22_check", HERE / "dbe_kt22_check.py")
        tx, agree = DC.transaction_times(a.zip)
        gtv, bgtv = _read(g / TV), _read(priv / "manifest" / "B_G" / TV)
        rows = [(f, [b for q, b in zip(_toks(qs), _toks(bs)) if q != "-1"])
                for f, qs, bs in zip(gtv["fold"], gtv["questions"], bgtv["timestamps"])]
        table["sh124"] = sh124(tx, rows, Dt.T, Dt.km, Dt.t, Dt.uid)
        split = Path(a.split) if a.split else priv.parent / "split" / "dbe_kt22_idsplit.csv"
        bad_, keys_, unmatched = e5_inputs(a.zip, split, Dt, DC, tx)
        table["e5_5b"] = e5_counts(bad_, keys_)
        table["e5_5b"]["scored_keys_without_student_id"] = unmatched
        if unmatched:                           # a key not attributable to a learner: the count is missing (5b 1.5)
            table["e5_5b"]["affected_scored_keys"] = None
    table["both_classes"] = Dt.both_classes
    table["_meta"] = {"trace_sha256": sha256(__file__), "ledger_code_sha256": sha256(HERE / "s9_ledger.py"),
                      "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": socket.gethostname(),
                      "job": os.environ.get("SLURM_JOB_ID"), "sacct_file": a.sacct and sha256(a.sacct),
                      "cpu_replay_sha256": sha256(W / "cpu_replay.json") if (W / "cpu_replay.json").exists() else None,
                      "isoaudit_records": sorted(p.name for p in (W / "isoaudit").glob("*.isoaudit.json"))
                      if (W / "isoaudit").exists() else []}
    if a.previous:                              # append 5i: same as the stamped table outside the isolation fields
        prev = json.loads(Path(a.previous).read_text())
        table["_meta"]["previous"] = {"path": str(a.previous), "sha256": sha256(a.previous),
                                      "differences_outside_isolation": compare_tables(prev, json.loads(
                                          json.dumps(table, default=str)))}
        nd = len(table["_meta"]["previous"]["differences_outside_isolation"])
        if nd:
            status(f"refused: {nd} differences from the previous table outside the isolation fields; "
                   f"the table is not written")
            sys.exit(1)
    Path(a.out).write_text(json.dumps(table, indent=1, default=str))
    nel = sum(1 for v in table["cells"].values() if v["eligible"])
    niso = sum(1 for v in table["cells"].values() if v["evidence_5c"]["isolation_proven"])
    if a.previous:
        nd = len(table["_meta"]["previous"]["differences_outside_isolation"])
        status(f"isolation evidence in {niso} of {len(table['cells'])} cells; differences from the previous table "
               f"outside the isolation fields: {nd}")
    status(f"eligibility table written: {nel} of {len(table['cells'])} cells eligible; claims "
           f"{ {c: v['eligible'] for c, v in table['claims'].items()} }; sha256 {sha256(a.out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["replay", "replay1", "isoaudit", "isoaudit1", "cpu", "design", "design1", "table"])
    ap.add_argument("states", nargs="*")
    ap.add_argument("--private_root", required=True); ap.add_argument("--kit", required=True)
    ap.add_argument("--work"); ap.add_argument("--zip"); ap.add_argument("--sacct"); ap.add_argument("--out")
    ap.add_argument("--split"); ap.add_argument("--fold", type=int); ap.add_argument("--code_kit", required=True)
    ap.add_argument("--previous", help="table: the stamped eligibility table to compare with (append 5i)")
    ap.add_argument("--allow_unregistered", action="store_true"); ap.add_argument("--allow_any_device", action="store_true")
    ap.add_argument("--fault", choices=["step", "channel", "attempt", "sideswap", "batchleak", "batchsize"])
    a = ap.parse_args()
    if not all(Path(p).is_absolute() for p in (a.private_root, a.kit, a.code_kit)):
        ap.error("--private_root, --kit and --code_kit must be absolute")
    private = Path(a.private_root).resolve()
    if private == HERE.parents[1] or HERE.parents[1] in private.parents:
        ap.error("use a separate private workspace")
    for location in (a.work, a.out):
        if location and private not in Path(location).resolve().parents:
            ap.error("--work and --out must be below --private_root")
    if a.allow_unregistered or a.fault or a.allow_any_device:
        ap.error("test overrides are disabled in the public copy")
    # S9_EXCLUDED_HOSTS: name prefixes, separated by spaces, of computers on which the restricted data must not be used
    if socket.gethostname().lower().startswith(tuple(os.environ.get("S9_EXCLUDED_HOSTS", "").lower().split())):
        status("refused: this host is excluded for the restricted study"); sys.exit(2)
    a.work = a.work or str(Path(a.private_root) / "trace")
    if (a.fault or a.allow_any_device) and not a.allow_unregistered:
        status("refused: --fault and --allow_any_device are for synthetic tests only (with --allow_unregistered)")
        sys.exit(2)
    if a.cmd == "replay1":
        a.state = a.states[0]; replay1(a)
    elif a.cmd == "isoaudit1":
        a.state = a.states[0]; replay1(a, "isoaudit")
    elif a.cmd == "isoaudit":
        cmd_replay(a, "isoaudit1")
    elif a.cmd == "replay":
        if not a.zip and not a.allow_unregistered:
            status("refused: replay needs --zip (transaction times for CoKT's 修36 reference, label-free)"); sys.exit(2)
        cmd_replay(a)
    elif a.cmd == "cpu":
        cmd_cpu(a)
    elif a.cmd == "design":
        cmd_design(a)
    elif a.cmd == "design1":
        design1(a)
    else:
        if not a.out:
            status("refused: table needs --out"); sys.exit(2)
        if not a.sacct and not a.allow_unregistered:
            status("refused: table needs --sacct (fit-state binding of the CPU jobs, append 5c 3.2)"); sys.exit(2)
        if not a.zip:
            status("refused: table needs --zip (SH124 and the append 5b 1.5 counts, label-free)"); sys.exit(2)
        cmd_table(a)


if __name__ == "__main__":
    main()
