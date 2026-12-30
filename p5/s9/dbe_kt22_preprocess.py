"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

DBE-KT22 (ADA, doi:10.26193/6DZWOH) -> pyKT question-level files for Paper 5 S9 (append 3, sections 2, 3 and 3.10).

Rewrite of the draft of 2026-12-12 14:23 EST (SHA-256 e0589a66...), which is void and was never run. Every rule is fixed
here (append 3, section 3):
  read      Transaction.csv (every column read as a string) and Question_KC_Relationships.csv from the inner ZIP
            2_DBE_KT22_datafiles_100102_csv.zip, in memory; nothing is extracted to disk.
  exclude   in this order, with row and learner counts per step and per role (train / test / unlisted / unknown) in
            prepare_log.json:
            E1 student_id, question_id or start_time missing;
            E2 student_id or question_id not an integer;
            E3 start_time not parseable by pd.to_datetime(errors="coerce", utc=True) (the parse of dbe_kt22_idsplit.py);
            E4 repeated transaction id (only an equal id is a repeat; the first row in file order is kept);
            E5 answer_state missing or not boolean (stripped and lower-cased, not in true/false/1/0/t/f); only the type
               of the value is looked at, never its distribution;
            E6 learner not in the ID-only split list (the list holds exactly the learners that had >= 3 usable rows when
               it was made, so every learner removed here must have < 3 rows left; one with >= 3 stops the run);
            E7 listed learner with fewer than 3 rows left (pyKT min_seq_len = 3; a listed learner with no row left counts
               here too);
            E8 pieces shorter than 3 positions that pyKT drops when it cuts rows at 200 positions (generate_sequences'
               dropnum), counted for the training/validation and the test file;
            E9 (G arm) counted by the 'gt' step after ours/make_gt.py.
            No row is dropped by any other column (is_hidden, hint_used, selection_change, feedback, answer text/choice);
            is_hidden, hint_used, selection_change, difficulty_feedback and trust_feedback are only counted
            (prepare_log.json: columns_reported_only, all input rows and the kept rows).
  repeats   rows with different ids but the same learner, question and start_time are separate attempts ordered by id;
            their groups and rows are counted.
  order     within a learner by (full-precision UTC start_time, transaction id); learners by ascending student_id, which
            is also the order of the split list and of every written file.
  responses answer_state true / 1 / t -> 1; false / 0 / f -> 0.
  concepts  the question's knowledgecomponent_ids, de-duplicated, ascending by value, joined by "_" (e.g. 3_17); a
            question without a KC gets the single concept "nokc". pyKT maps each KC to an index keeping that order, so a
            single-concept model reads the KC with the smallest original id.
  time      UTC milliseconds since the epoch, floored (the pyKT unit: utils.change2timestamp multiplies by 1000, the
            probe's parse_ts divides by 1000). end_time and every other column are written nowhere; data.txt line 6 is
            "NA", so pyKT makes no usetimes column.
  split     role and fold come from the list (test -> fold -1; train -> its fold 0-4); pyKT 0.0.38 read_data,
            id_mapping_que, generate_sequences and generate_window_sequences (maxlen 200, min_seq_len 3, pad -1) run
            unchanged; only train_test_split and KFold_split are replaced. Question-level files only (no KC-level
            split_datasets). The pyKT data_config entry is written to a private file <S dir>/data_config_dbe_kt22.json.
  manifests list A (listA_order.csv): every learner's ordered transaction ids, written before the KC join and asserted
            unchanged after it. List B (<manifest>/B_S/): the same pipeline with the timestamp line replaced by the
            transaction id, so the 'timestamps' column of every file, row and position names its source transaction;
            asserted identical to the official files in every other column. The 'gt' step cuts the list-B training rows
            to make_gt's actual lengths (<manifest>/B_G/).
Prints counts, column names and hashes only: never a value, a row or a per-learner number. Sets umask 077.

usage:
  python -I dbe_kt22_preprocess.py convert <ADA zip> <split list csv> <pykt-toolkit dir> <S-arm dir> <manifest dir>
         [--pre_t T --train_only]       (SH78 pass B only: drop rows at or after T and the test learners at the entry)
  python -I dbe_kt22_preprocess.py gt <S-arm dir> <G-arm dir> <manifest dir>         (after ours/make_gt.py)
"""
import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

INNER = "2_DBE_KT22_datafiles_100102_csv.zip"
SPLIT_SHA256 = "fdff128c5b2bc82e2d43fbae49a5f72ab4f3e8d05ca74d901794367096c33280"
PYKT_SHA256 = {"split_datasets_que.py": "1f5e7a4fdd3e0db26aa69bf5dc63296b615fb7174e4435ef046eef63d9941101",
               "utils.py": "3899c3f8e1239ce013f06b7a5ef92f6b4c7972d2ae759dd30e15d1678a010299",
               "split_datasets.py": "83d6047474ec01d32750c48c8e506883eb6bf233e81aa9e895807f565e60a2b7"}
TRUE, FALSE = ("true", "1", "t"), ("false", "0", "f")
MIN_LEN, MAXLEN, KFOLD = 3, 200, 5
ROLES = ("train", "test", "unlisted", "unknown")
NAME = "dbe_kt22"
TV, TVO = "train_valid_sequences_quelevel.csv", "train_valid_quelevel.csv"
TE, TEO, TW = "test_sequences_quelevel.csv", "test_quelevel.csv", "test_window_sequences_quelevel.csv"
FILES = (TVO, TV, TEO, TE, TW)
OTHER_CONFIG = {"train_valid_original_file_quelevel": TVO, "train_valid_file_quelevel": TV, "test_file_quelevel": TE,
                "test_window_file_quelevel": TW, "test_original_file_quelevel": TEO}


def say(*a):
    print(*a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def stop(msg):
    raise SystemExit(f"STOP (outside the registered rules, append 3, 6.6): {msg}")


# ---------------------------------------------------------------------------------------------------- reading
def read_raw(zip_path):
    """Transaction.csv (all columns as strings) and Question_KC_Relationships.csv, in memory."""
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read(INNER)))
    tx = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), dtype=str)
    qkc = pd.read_csv(io.BytesIO(inner.read("Question_KC_Relationships.csv")), dtype=str)
    return tx, qkc


def read_split(path, expect=SPLIT_SHA256):
    digest = sha256(path)
    if expect and digest != expect:
        stop(f"split list SHA-256 {digest} differs from the registered {expect}")
    s = pd.read_csv(path)
    if list(s.columns) != ["student_id", "role", "fold"] or s["student_id"].duplicated().any():
        stop("split list columns or duplicate learners")
    s["student_id"] = s["student_id"].astype("int64"); s["fold"] = s["fold"].astype("int64")
    ok = ((s.role == "test") & (s.fold == -1)) | ((s.role == "train") & s.fold.between(0, KFOLD - 1))
    if not ok.all():
        stop("split list holds a role / fold outside {test: -1, train: 0-4}")
    return s


def as_int(s):
    """(float values, mask) of the entries that can be converted to an integer (E2 reading)."""
    v = pd.to_numeric(s.astype(str).str.strip(), errors="coerce")
    ok = v.notna() & np.isfinite(v) & (v == np.floor(v))
    return v, ok


def parse_time(s):
    return pd.to_datetime(s, errors="coerce", utc=True)


def to_ns(ts):
    return ts.dt.as_unit("ns").astype("int64")


def floor_ms(ns):
    return np.floor_divide(np.asarray(ns, dtype=np.int64), 1_000_000)


# ---------------------------------------------------------------------------------------------------- exclusions
def _by_role(frame, col="role"):
    vc = frame[col].value_counts()
    return {r: int(vc.get(r, 0)) for r in ROLES}


def _learners(frame):
    out = {}
    for r in ROLES:
        f = frame[frame["role"] == r]
        out[r] = int(f["student_id"].nunique()) if len(f) else 0
    return out


def _step(removed, after):
    return {"rows_removed": _by_role(removed), "learners_with_rows_removed": _learners(removed),
            "rows_after": _by_role(after), "learners_after": _learners(after)}


def exclude(tx, split, pre_t=None, train_only=False):
    """E1-E7 in the registered order. Returns the kept rows (tid, sid, qid, ns, ms, resp, role, fold) and the log."""
    role_of = dict(zip(split["student_id"], split["role"]))
    fold_of = dict(zip(split["student_id"], split["fold"]))
    df = tx[["id", "student_id", "question_id", "start_time", "answer_state"]].copy()
    sv, sok = as_int(df["student_id"])
    df["role"] = "unknown"
    df.loc[sok, "role"] = [role_of.get(int(v), "unlisted") for v in sv[sok]]
    log = {"rows_in": int(len(df)), "rows_in_by_role": _by_role(df)}
    if pre_t is not None or train_only:                    # SH78 pass B: filter at the raw entry, then the same rules
        keep = pd.Series(True, index=df.index)
        if train_only:
            keep &= df["role"] != "test"
        if pre_t is not None:                              # unparseable times stay and meet E1 / E3 as usual
            t0 = parse_time(df["start_time"]); ok0 = t0.notna()
            ms0 = pd.Series(np.nan, index=df.index)
            ms0[ok0] = floor_ms(to_ns(t0[ok0])).astype(float)
            keep &= ~(ok0 & (ms0 >= pre_t))
        log["entry_filter"] = {"pre_t": pre_t, "train_only": bool(train_only), "rows_removed": _by_role(df[~keep])}
        df = df[keep].copy()
    steps = {}
    m = df[["student_id", "question_id", "start_time"]].isna().any(axis=1)              # E1
    steps["E1"] = _step(df[m], df[~m]); df = df[~m].copy()
    sv, sok = as_int(df["student_id"]); qv, qok = as_int(df["question_id"])            # E2
    m = ~(sok & qok)
    steps["E2"] = _step(df[m], df[~m]); df = df[~m].copy()
    df["sid"] = sv[~m].astype("int64"); df["qid"] = qv[~m].astype("int64")
    ts = parse_time(df["start_time"])                                                   # E3
    m = ts.isna()
    steps["E3"] = _step(df[m], df[~m]); df = df[~m].copy()
    df["ns"] = to_ns(ts[~m]); df["ms"] = floor_ms(df["ns"])
    iv, iok = as_int(df["id"])                                                          # E4
    if not iok.all():
        stop(f"{int((~iok).sum())} rows without an integer transaction id")
    df["tid"] = iv.astype("int64")
    m = df["tid"].duplicated(keep="first")
    steps["E4"] = _step(df[m], df[~m]); steps["E4"]["repeated_id_groups"] = int(df.loc[m, "tid"].nunique())
    df = df[~m].copy()
    a = df["answer_state"].str.strip().str.lower()                                     # E5 (type of value only)
    m = ~a.isin(TRUE + FALSE)
    steps["E5"] = _step(df[m], df[~m])
    steps["E5"]["share_of_rows_before"] = float(m.mean()) if len(m) else 0.0
    df = df[~m].copy(); df["resp"] = a[~m].isin(TRUE).astype("int64")
    m = df["role"].eq("unlisted")                                                       # E6
    left = df[m].groupby("sid").size()
    steps["E6"] = _step(df[m], df[~m]); steps["E6"]["max_rows_of_a_removed_learner"] = int(left.max()) if len(left) else 0
    if len(left) and left.max() >= MIN_LEN:
        stop(f"{int((left >= MIN_LEN).sum())} learners outside the split list still have >= {MIN_LEN} rows")
    df = df[~m].copy()
    if df["role"].eq("unknown").any():
        stop("rows of unknown learners survived E1-E6")
    n = df.groupby("sid").size()                                                        # E7
    short = set(n[n < MIN_LEN].index)
    listed = split if not train_only else split[split.role == "train"]
    absent = listed[~listed["student_id"].isin(n.index)]
    m = df["sid"].isin(short)
    steps["E7"] = _step(df[m], df[~m])
    steps["E7"]["learners_removed"] = {r: int(sum(1 for u in short if role_of[u] == r)) +
                                       int((absent["role"] == r).sum()) for r in ("train", "test")}
    steps["E7"]["listed_learners_without_any_row"] = {r: int((absent["role"] == r).sum()) for r in ("train", "test")}
    df = df[~m].copy()
    df["fold"] = df["sid"].map(fold_of).astype("int64")
    log["steps"] = steps
    return df[["tid", "sid", "qid", "ns", "ms", "resp", "role", "fold"]], log


def order_rows(df):
    """registered order: learners ascending; within a learner (full-precision time, transaction id)."""
    return df.sort_values(["sid", "ns", "tid"], kind="mergesort").reset_index(drop=True)


def repeat_groups(df):
    """3.3: groups of rows with the same learner, question and start_time but different ids (all kept)."""
    g = df.groupby(["sid", "qid", "ns"])["tid"].nunique()
    big = g[g > 1]
    rows = int(df.set_index(["sid", "qid", "ns"]).index.isin(big.index).sum()) if len(big) else 0
    return {"groups": int(len(big)), "rows": rows}


def kc_table(qkc):
    """question -> concept string (KC ids de-duplicated, ascending by value, joined by '_')."""
    if not {"question_id", "knowledgecomponent_id"} <= set(qkc.columns):
        stop("Question_KC_Relationships.csv lacks question_id / knowledgecomponent_id")
    q, qok = as_int(qkc["question_id"]); k, kok = as_int(qkc["knowledgecomponent_id"])
    if not (qok & kok).all():
        stop(f"{int((~(qok & kok)).sum())} KC rows with a missing or non-integer id")
    pairs = pd.DataFrame({"qid": q.astype("int64"), "kc": k.astype("int64")}).drop_duplicates()
    return (pairs.groupby("qid")["kc"].apply(lambda s: "_".join(str(v) for v in sorted(s.tolist())))
            .rename("concept").reset_index())


def join_kc(df, kct):
    """KC join; list A (ordered transaction ids) is taken before and asserted unchanged after it."""
    before = df["tid"].to_numpy().copy()
    out = df.merge(kct, on="qid", how="left", validate="many_to_one")
    out["concept"] = out["concept"].fillna("nokc")
    if len(out) != len(before) or not np.array_equal(out["tid"].to_numpy(), before):
        stop("the KC join changed the ordered transaction sequence (list A)")
    return out


def kc_log(df, kct):
    multi = kct[kct["concept"].str.contains("_")]["qid"]
    qs = df["qid"].unique()
    nokc_q = ~pd.Series(qs).isin(kct["qid"])
    nk = df["concept"].str.split("_")
    return {"questions": int(len(qs)), "questions_with_kc": int((~nokc_q).sum()),
            "questions_nokc": int(nokc_q.sum()), "rows_nokc": int((df["concept"] == "nokc").sum()),
            "questions_multi_kc": int(pd.Series(qs).isin(multi).sum()),
            "multi_kc_share_questions": float(pd.Series(qs).isin(multi).mean()) if len(qs) else 0.0,
            "multi_kc_share_rows": float(df["qid"].isin(multi).mean()) if len(df) else 0.0,
            "kcs_used": int(len({k for c in df["concept"].unique() if c != "nokc" for k in c.split("_")})),
            "max_kcs_per_question": int(nk.str.len().max()) if len(df) else 0}


def datatxt(df, ts_col):
    """pyKT data.txt lines: uid,length / questions / concepts / responses / timestamps (or ids) / NA."""
    lines = []
    for sid, g in df.groupby("sid", sort=True):
        lines += [f"{sid},{len(g)}", ",".join(map(str, g["qid"])), ",".join(g["concept"]),
                  ",".join(map(str, g["resp"])), ",".join(map(str, g[ts_col])), "NA"]
    return lines


REPORT_ONLY = ("is_hidden", "hint_used", "selection_change", "difficulty_feedback", "trust_feedback")


def column_report(tx, kept_tids):
    """no row is dropped by these columns; their counts are reported (all input rows and the kept
    rows). answer_text / answer_choice_id (answer content) and end_time are not summarised."""
    iv, iok = as_int(tx["id"])
    first = iok & ~iv.duplicated(keep="first")
    out = {}
    for name, sel in (("input_rows", pd.Series(True, index=tx.index)), ("kept_rows", first & iv.isin(kept_tids))):
        part = {}
        for c in REPORT_ONLY:
            if c not in tx.columns:
                part[c] = "column absent"; continue
            s = tx.loc[sel, c].str.strip().str.lower()
            vc = s.value_counts()
            part[c] = {"rows": int(sel.sum()), "missing": int(s.isna().sum()), "distinct": int(len(vc))}
            if len(vc) <= 10:
                part[c]["values"] = {str(k): int(v) for k, v in vc.sort_index().items()}
            if c == "selection_change":
                part[c]["zero"] = int((s == "0").sum())
        out[name] = part
    return out


def e8_counts(df):
    """positions pyKT's generate_sequences drops: the last piece of a row cut at 200 when it is shorter than 3."""
    n = df.groupby("sid").agg(n=("tid", "size"), role=("role", "first"))
    rest = n["n"] - MAXLEN * (n["n"] // MAXLEN)
    drop = rest.where(rest < MIN_LEN, 0)
    out = {}
    for r in ("train", "test"):
        sel = n["role"] == r
        out[r] = {"positions_dropped": int(drop[sel].sum()), "pieces_dropped": int((drop[sel] > 0).sum())}
    return out


# ---------------------------------------------------------------------------------------------------- pyKT
def load_pykt(pykt_dir):
    pre = Path(pykt_dir) / "pykt" / "preprocess"
    got = {f: sha256(pre / f) for f in PYKT_SHA256}
    for f, h in got.items():
        if h != PYKT_SHA256[f]:
            stop(f"pyKT {f} SHA-256 {h} differs from the registered {PYKT_SHA256[f]}")
    sys.path.insert(0, str(Path(pykt_dir).resolve()))
    from pykt.preprocess import split_datasets as SD          # noqa: E402
    from pykt.preprocess import split_datasets_que as SQ      # noqa: E402
    return SD, SQ


def pykt_files(SD, SQ, fname, dname, configf, split):
    """split_datasets_que.main of pyKT 0.0.38 with train_test_split / KFold_split replaced by the split list."""
    stares = []
    total_df, effective_keys = SD.read_data(fname)
    max_concepts = SD.get_max_concepts(total_df) if "concepts" in effective_keys else -1
    SD.calStatistics(total_df, stares, "original")
    total_df, dkeyid2idx = SQ.id_mapping_que(total_df)
    dkeyid2idx["max_concepts"] = max_concepts
    SQ.save_id2idx(dkeyid2idx, os.path.join(dname, "keyid2idx.json"))
    effective_keys.add("fold")
    keys = [k for k in SD.ALL_KEYS if k in effective_keys]
    idx2sid = {v: int(k) for k, v in dkeyid2idx["uid"].items()}
    sid = total_df["uid"].astype(int).map(idx2sid)
    role = sid.map(dict(zip(split["student_id"], split["role"])))
    fold = sid.map(dict(zip(split["student_id"], split["fold"])))
    if role.isna().any():
        stop("a learner of data.txt is not in the split list")
    is_tv, is_te = role.eq("train").to_numpy(), role.eq("test").to_numpy()
    tv = total_df[is_tv].copy(); tv["fold"] = fold[is_tv].astype(int).to_numpy()
    te = total_df[is_te].copy(); te["fold"] = [-1] * te.shape[0]
    tv[keys].to_csv(os.path.join(dname, TVO), index=None)
    SQ.generate_sequences(tv, effective_keys, MIN_LEN, MAXLEN).to_csv(os.path.join(dname, TV), index=None)
    if len(te):
        te_seqs = SQ.generate_sequences(te, list(effective_keys), MIN_LEN, MAXLEN)
        te_win = SQ.generate_window_sequences(te, list(effective_keys), MAXLEN)
        te[keys].to_csv(os.path.join(dname, TEO), index=None)
        te_seqs.to_csv(os.path.join(dname, TE), index=None)
        te_win.to_csv(os.path.join(dname, TW), index=None)
    SD.write_config(dataset_name=NAME, dkeyid2idx=dkeyid2idx, effective_keys=effective_keys, configf=configf,
                    dpath=dname, k=KFOLD, min_seq_len=MIN_LEN, maxlen=MAXLEN, other_config=dict(OTHER_CONFIG))
    return dkeyid2idx


def read_csv_str(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def positions(df):
    return int(sum(sum(1 for v in s.split(",") if v != "-1") for s in df["questions"]))


def pykt_resplit_check(SD, kept_sids, split):
    """only reported: pyKT's own split_datasets shuffle on the kept learners (ascending), compared with the list."""
    users = pd.DataFrame({"uid": sorted(kept_sids)})
    tr, te = SD.train_test_split(users, 0.2)
    kf = SD.KFold_split(tr, KFOLD)
    mine = dict(zip(split["student_id"], split["fold"]))
    got = {int(u): int(f) for u, f in zip(kf["uid"], kf["fold"])}
    got.update({int(u): -1 for u in te["uid"]})
    differ = sum(1 for u, f in got.items() if mine.get(u) != f)
    return {"learners": len(got), "learners_with_other_role_or_fold": int(differ), "identical": differ == 0}


# ---------------------------------------------------------------------------------------------------- convert
def convert(zip_path, split_path, pykt_dir, out_dir, man_dir, pre_t=None, train_only=False, split_sha=SPLIT_SHA256):
    out_dir, man_dir = Path(out_dir), Path(man_dir)
    for d in (out_dir, man_dir, man_dir / "B_S"):
        d.mkdir(parents=True, exist_ok=True)
    if any((out_dir / f).exists() for f in FILES + ("data.txt", "PREPARED_OK")):
        stop(f"{out_dir} already holds converter output; use a new directory")
    SD, SQ = load_pykt(pykt_dir)
    split = read_split(Path(split_path), split_sha)
    tx, qkc = read_raw(zip_path)
    say(f"Transaction.csv rows {len(tx)}; columns {list(tx.columns)}")
    say(f"Question_KC_Relationships.csv rows {len(qkc)}; columns {list(qkc.columns)}")
    kept, log = exclude(tx, split, pre_t=pre_t, train_only=train_only)
    log["columns_reported_only"] = column_report(tx, set(kept["tid"]))
    del tx
    kept = order_rows(kept)
    log["same_learner_question_time_groups"] = repeat_groups(kept)
    # list A: ordered transaction ids per learner, before the KC join
    la = kept.groupby("sid", sort=True).agg(role=("role", "first"), fold=("fold", "first"), n=("tid", "size"),
                                            tids=("tid", lambda s: " ".join(map(str, s))))
    la.reset_index().rename(columns={"sid": "student_id"}).to_csv(man_dir / "listA_order.csv", index=False)
    kct = kc_table(qkc)
    kept = join_kc(kept, kct)
    log["kc"] = kc_log(kept, kct)
    log["E8"] = e8_counts(kept)
    # data.txt (official) and data_B.txt (timestamp line = transaction id)
    (out_dir / "data.txt").write_text("\n".join(datatxt(kept, "ms")) + "\n")
    (man_dir / "B_S" / "data_B.txt").write_text("\n".join(datatxt(kept, "tid")) + "\n")
    used = split[split["student_id"].isin(kept["sid"].unique())]
    cfg = out_dir / f"data_config_{NAME}.json"
    cfg.write_text("")
    k2i = pykt_files(SD, SQ, str(out_dir / "data.txt"), str(out_dir), str(cfg), used)
    cfg_b = man_dir / "B_S" / "data_config_B.json"
    cfg_b.write_text("")
    k2i_b = pykt_files(SD, SQ, str(man_dir / "B_S" / "data_B.txt"), str(man_dir / "B_S"), str(cfg_b), used)
    if k2i != k2i_b:
        stop("list B id mapping differs from the official one")
    # list B equals the official files in every column but 'timestamps'; official times = ms of the named transaction
    ms_of = dict(zip(kept["tid"], kept["ms"]))
    files_log, seen = {}, {}
    for f in FILES:
        if not (out_dir / f).exists():
            continue
        a, b = read_csv_str(out_dir / f), read_csv_str(man_dir / "B_S" / f)
        other = [c for c in a.columns if c != "timestamps"]
        if list(a.columns) != list(b.columns) or not a[other].equals(b[other]) or "usetimes" in a.columns:
            stop(f"list B differs from the official {f} outside the timestamps column")
        bad = 0
        for ta, tb in zip(a["timestamps"], b["timestamps"]):
            for x, y in zip(ta.split(","), tb.split(",")):
                if y == "-1":
                    bad += x != "-1"
                else:
                    bad += int(x) != ms_of[int(y)]
                    if f in (TV, TE):
                        seen[int(y)] = seen.get(int(y), 0) + 1
        if bad:
            stop(f"{bad} positions of {f} whose time is not the time of their list-B transaction")
        files_log[f] = {"rows": int(len(a)), "positions": positions(a), "learners": int(a["uid"].nunique())}
    # each kept transaction appears once in the sequence files, except E8's dropped pieces
    n_e8 = sum(v["positions_dropped"] for v in log["E8"].values())
    if any(c != 1 for c in seen.values()) or len(seen) != len(kept) - n_e8:
        stop("a kept transaction does not appear exactly once in the sequence files (E8 pieces excepted)")
    for r, f, fo in (("train", TV, TVO), ("test", TE, TEO)):
        if fo in files_log and files_log[fo]["positions"] - files_log[f]["positions"] != log["E8"][r]["positions_dropped"]:
            stop(f"E8 count of the {r} file differs from pyKT's output")
    log["files"] = files_log
    log["final"] = {"learners": {r: int(kept.loc[kept.role == r, "sid"].nunique()) for r in ("train", "test")},
                    "events": {r: int((kept.role == r).sum()) for r in ("train", "test")},
                    "questions": int(kept["qid"].nunique()), "num_q": len(k2i["questions"]),
                    "num_c": len(k2i["concepts"]), "max_concepts": int(k2i["max_concepts"])}
    log["pykt_resplit_on_kept_learners"] = pykt_resplit_check(SD, kept["sid"].unique().tolist(), split) \
        if not train_only else None
    log["inputs"] = {"zip_sha256": sha256(zip_path), "split_sha256": sha256(split_path),
                     "pykt_sha256": dict(PYKT_SHA256), "converter_sha256": sha256(__file__)}
    (out_dir / "prepare_log.json").write_text(json.dumps(log, indent=1))
    hashes = {f: sha256(out_dir / f) for f in sorted(os.listdir(out_dir)) if (out_dir / f).is_file()}
    hashes.update({f"manifest/{p.relative_to(man_dir)}": sha256(p) for p in sorted(man_dir.rglob("*")) if p.is_file()})
    (out_dir / "PREPARED_OK").write_text(json.dumps(hashes, indent=1) + "\n")
    say("prepare_log: " + json.dumps({k: log[k] for k in ("rows_in", "same_learner_question_time_groups", "kc", "E8",
                                                           "final", "pykt_resplit_on_kept_learners",
                                                           "columns_reported_only")}))
    say("steps: " + json.dumps({k: {"rows_removed": v["rows_removed"], "learners_with_rows_removed":
                                     v["learners_with_rows_removed"]} for k, v in log["steps"].items()}))
    say("files: " + json.dumps(files_log))
    say("sha256: " + json.dumps(hashes))
    return log


# ---------------------------------------------------------------------------------------------------- gt step
def cut_len(qs, ts, T):
    """make_gt.py's cut: first valid position with time >= T (or < 0); else the number of valid positions."""
    q = np.array([float(v) for v in qs.split(",")]); t = np.array([float(v) for v in ts.split(",")])
    valid = q >= 0
    bad = np.flatnonzero(valid & ((t >= T) | (t < 0)))
    return int(bad[0]) if len(bad) else int(valid.sum())


def cut_row(row, cols, L):
    out = dict(row)
    for c in cols:
        v = str(row[c]).split(",")
        out[c] = ",".join(v[:L] + ["-1"] * (len(v) - L))
    return out


def gt_step(s_dir, g_dir, man_dir):
    s_dir, g_dir, man_dir = Path(s_dir), Path(g_dir), Path(man_dir)
    info = json.loads((g_dir / "gt_info.json").read_text())
    T = float(info["T"])
    S, G, BS = read_csv_str(s_dir / TV), read_csv_str(g_dir / TV), read_csv_str(man_dir / "B_S" / TV)
    cols = [c for c in S.columns if c not in ("fold", "uid")]
    if list(G.columns) != list(S.columns) or list(BS.columns) != list(S.columns):
        stop("G-arm or list-B columns differ from the S arm")
    exp_rows, b_rows, cut_pos = [], [], 0
    for i in range(len(S)):
        s = S.iloc[i]
        L = cut_len(s["questions"], s["timestamps"], T)
        nv = sum(1 for v in s["questions"].split(",") if v != "-1")
        if L < MIN_LEN:
            continue
        cut_pos += nv - L
        exp_rows.append(cut_row(s, cols, L)); b_rows.append(cut_row(BS.iloc[i], cols, L))
    E = pd.DataFrame(exp_rows, columns=S.columns).reset_index(drop=True)
    if not E.equals(G):
        stop("the G-arm training file is not the registered cut of the S-arm file (make_gt rule)")
    BG = pd.DataFrame(b_rows, columns=S.columns)
    other = [c for c in S.columns if c != "timestamps"]
    if not BG[other].reset_index(drop=True).equals(G[other]):
        stop("list B of the G arm differs from the G-arm file outside the timestamps column")
    (man_dir / "B_G").mkdir(parents=True, exist_ok=True)
    BG.to_csv(man_dir / "B_G" / TV, index=False)
    e9 = {"T": T, "rows_before": int(len(S)), "rows_after": int(len(G)), "rows_dropped": int(len(S) - len(G)),
          "positions_before": positions(S), "positions_after": positions(G),
          "positions_removed_by_cut_in_kept_rows": int(cut_pos),
          "learners_before": int(S["uid"].nunique()), "learners_after": int(G["uid"].nunique()),
          "gt_info": {k: info[k] for k in info if k != "source"}}
    # reported only (append 3, 3.2): test learners without a post-T event; post-T test events at position 0 of a row
    teo, te = read_csv_str(s_dir / TEO), read_csv_str(s_dir / TE)
    no_post = sum(1 for s in teo["timestamps"] if not any(float(v) >= T for v in s.split(",") if v != "-1"))
    pos0 = 0
    for qs, ts in zip(te["questions"], te["timestamps"]):
        q0, t0 = qs.split(",")[0], ts.split(",")[0]
        pos0 += q0 != "-1" and float(t0) >= T
    rep = {"test_learners": int(teo["uid"].nunique()), "test_learners_without_post_T_event": int(no_post),
           "post_T_test_events_at_row_position_0": int(pos0)}
    log_p = s_dir / "prepare_log.json"
    log = json.loads(log_p.read_text())
    log["E9"] = e9; log["reported_only_T"] = rep
    log_p.write_text(json.dumps(log, indent=1))
    say("E9: " + json.dumps({k: v for k, v in e9.items() if k != "gt_info"}))
    say("reported only: " + json.dumps(rep))
    say(f"sha256 listB_G {sha256(man_dir / 'B_G' / TV)} prepare_log {sha256(log_p)}")
    return e9, rep


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    for x in ("zip", "split", "pykt", "out", "manifest"):
        c.add_argument(x)
    c.add_argument("--pre_t", type=float, default=None); c.add_argument("--train_only", action="store_true")
    c.add_argument("--split_sha256", default=SPLIT_SHA256, help="synthetic tests only; the real run keeps the default")
    g = sub.add_parser("gt")
    for x in ("s_dir", "g_dir", "manifest"):
        g.add_argument(x)
    a = ap.parse_args()
    say(f"dbe_kt22_preprocess.py sha256 {sha256(__file__)}")
    if a.cmd == "convert":
        if (a.pre_t is None) != (not a.train_only):
            stop("--pre_t and --train_only go together (SH78 pass B)")
        if a.split_sha256 != SPLIT_SHA256:
            say(f"NOTE: split list hash {a.split_sha256} is not the registered one (synthetic test run)")
        convert(a.zip, a.split, a.pykt, a.out, a.manifest, a.pre_t, a.train_only, a.split_sha256)
    else:
        gt_step(a.s_dir, a.g_dir, a.manifest)
    say("done")


if __name__ == "__main__":
    main()
