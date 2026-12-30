"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

DBE-KT22 (Paper 5 S9): read-only schema and count check, allowed before append 3 is stamped. Never reads a label.

Reads, in memory from the ADA ZIP: the member names, the header line of every CSV, the row count of every CSV, and of
Transaction.csv only the columns id, student_id, question_id and start_time (pandas usecols; answer_state, answer_text,
answer_choice_id, end_time and the feedback columns are never parsed). Reads Question_KC_Relationships.csv (item
metadata, no learner data) and the ID-only split list. Prints column names, counts and hashes only: no value, no row,
no per-learner number.

What it checks (all label-free):
  * format of the ID columns (integer strings), of start_time (fractional seconds, offsets) and whether the registered
    parse pd.to_datetime(errors="coerce", utc=True) gives the same instants whatever rows precede it;
  * the label-free exclusion steps E1-E4, E6 and E7 of append 3, 3.2 (E5 needs answer_state and is not computed here,
    so the E6/E7 counts are upper bounds of the post-E5 values only in the sense that E5 can only remove rows);
  * ties that the ordering rule (full-precision start_time, then id) has to break, and the same-(learner, question,
    start_time) groups of 3.3;
  * the KC table: questions with / without a KC, multi-KC share, duplicate (question, KC) pairs;
  * the split list: hash, roles, folds, and that its learners equal the eligible learners of dbe_kt22_idsplit.py.

usage: python -I dbe_kt22_schema_check.py <ADA zip> <dbe_kt22_idsplit.csv>
"""
import hashlib
import os
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

INNER = "2_DBE_KT22_datafiles_100102_csv.zip"
TX_COLS = ["id", "student_id", "question_id", "start_time"]


def say(k, v):
    print(f"{k}: {v}", flush=True)


def as_int(s):
    """integer value of a string column, NaN where it is not an integer (registered E2 reading: 'can be converted to
    an integer'); returns (values as float, mask ok)."""
    v = pd.to_numeric(s.astype(str).str.strip(), errors="coerce")
    ok = v.notna() & np.isfinite(v) & (v == np.floor(v))
    return v, ok


def main():
    os.umask(0o077)
    zpath, spath = Path(sys.argv[1]), Path(sys.argv[2])
    say("zip_sha256", hashlib.sha256(zpath.read_bytes()).hexdigest())
    outer = zipfile.ZipFile(zpath)
    say("outer_members", sorted(outer.namelist()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(INNER)))
    say("inner_members", sorted(inner.namelist()))
    for name in sorted(n for n in inner.namelist() if n.lower().endswith(".csv")):
        raw = inner.read(name)
        head = raw.split(b"\n", 1)[0].decode("utf-8-sig").strip()
        n_rows = len(pd.read_csv(io.BytesIO(raw), usecols=[0], dtype=str))
        say(f"csv {name}", f"rows {n_rows}; columns {head}")

    # ---------------------------------------------------------------- Transaction.csv, label-free columns only
    tx = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), usecols=TX_COLS, dtype=str)
    say("transaction_rows", len(tx))
    for c in TX_COLS:
        s = tx[c]
        say(f"{c}_missing", int(s.isna().sum()))
    for c in ("id", "student_id", "question_id"):
        s = tx[c].dropna()
        digits = s.str.fullmatch(r"\d+")
        v, ok = as_int(s)
        say(f"{c}_pure_digit_strings", int(digits.sum()))
        say(f"{c}_integer_valued_not_pure_digits", int((ok & ~digits).sum()))
        say(f"{c}_not_integer", int((~ok).sum()))
    st = tx["start_time"].dropna().astype(str)
    say("start_time_with_fraction", int(st.str.contains(r"\d:\d\d\.\d", regex=True).sum()))
    frac = st.str.extract(r":\d\d\.(\d+)")[0].dropna().str.len()
    say("start_time_fraction_digits_counts", {int(k): int(v) for k, v in frac.value_counts().sort_index().items()})
    say("start_time_with_offset_or_Z", int(st.str.contains(r"(Z|[+-]\d\d:?\d\d)$", regex=True).sum()))
    say("start_time_distinct_lengths", sorted(int(x) for x in st.str.len().unique()))
    say("start_time_with_T_separator", int(st.str.contains("T").sum()))

    # E1-E4 (registered order), counts only
    n0 = len(tx)
    e1 = tx[["student_id", "question_id", "start_time"]].isna().any(axis=1)
    t1 = tx[~e1].copy()
    sv, sok = as_int(t1["student_id"]); qv, qok = as_int(t1["question_id"])
    e2 = ~(sok & qok)
    t2 = t1[~e2].copy()
    t2["sid"] = sv[~e2].astype("int64"); t2["qid"] = qv[~e2].astype("int64")
    ts_full = pd.to_datetime(t2["start_time"], errors="coerce", utc=True)
    e3 = ts_full.isna()
    t3 = t2[~e3].copy(); t3["ts"] = ts_full[~e3]
    # parse stability: the same call on the whole raw column, and with explicit ISO8601 / mixed formats
    ts_raw = pd.to_datetime(tx["start_time"], errors="coerce", utc=True)
    alt = {"raw_column": ts_raw.loc[t3.index]}
    for fmt in ("ISO8601", "mixed"):
        try:
            alt[fmt] = pd.to_datetime(t2["start_time"], errors="coerce", utc=True, format=fmt).loc[t3.index]
        except Exception as e:                                         # noqa: BLE001
            say(f"parse_{fmt}", f"error {type(e).__name__}")
    for k, v in alt.items():
        say(f"parse_differs_from_registered_{k}", int((v != t3["ts"]).sum()))
    say("parsed_dtype", str(t3["ts"].dtype))
    iv, iok = as_int(t3["id"])
    say("id_missing_or_not_integer_after_E3", int((~iok).sum()))
    t3["tid"] = iv.where(iok, -1).astype("int64")
    dup = t3["tid"].duplicated(keep="first") & iok
    say("E1_rows", int(e1.sum())); say("E2_rows", int(e2.sum())); say("E3_rows", int(e3.sum()))
    say("E4_rows_duplicate_id_dropped", int(dup.sum()))
    say("E4_duplicate_id_groups", int(t3.loc[t3["tid"].duplicated(keep=False) & iok, "tid"].nunique()))
    t4 = t3[~dup].copy()
    say("rows_after_E4", len(t4))

    # split list and E6 / E7 (without E5: E5 can only remove rows)
    split = pd.read_csv(spath)
    say("split_sha256", hashlib.sha256(spath.read_bytes()).hexdigest())
    say("split_columns", list(split.columns)); say("split_rows", len(split))
    say("split_roles", {k: int(v) for k, v in split["role"].value_counts().sort_index().items()})
    say("split_train_folds", {int(k): int(v) for k, v in split[split.role == "train"]["fold"].value_counts().sort_index().items()})
    say("split_test_fold_values", sorted(int(x) for x in split[split.role == "test"]["fold"].unique()))
    say("split_duplicate_ids", int(split["student_id"].duplicated().sum()))
    listed = set(split["student_id"].astype("int64"))
    out = ~t4["sid"].isin(listed)
    say("E6_rows_not_in_list_before_E5", int(out.sum())); say("E6_learners_not_in_list_before_E5", int(t4.loc[out, "sid"].nunique()))
    t6 = t4[~out]
    cnt = t6["sid"].value_counts()
    say("E7_learners_lt3_before_E5", int((cnt < 3).sum())); say("E7_rows_before_E5", int(cnt[cnt < 3].sum()))
    say("learners_kept_before_E5", int((cnt >= 3).sum())); say("rows_kept_before_E5", int(cnt[cnt >= 3].sum()))
    role = split.set_index(split["student_id"].astype("int64"))["role"]
    kept = cnt[cnt >= 3].index
    say("kept_learners_by_role_before_E5", {k: int(v) for k, v in role.loc[kept].value_counts().sort_index().items()})
    # eligible set of dbe_kt22_idsplit.py, replayed with its own reading (default dtypes, the same three columns)
    el = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), usecols=["student_id", "question_id", "start_time"],
                     low_memory=False)
    el = el.dropna(subset=["student_id", "question_id", "start_time"])
    el = el[pd.to_datetime(el["start_time"], errors="coerce", utc=True).notna()]
    ec = el["student_id"].astype("int64").value_counts()
    eligible = set(int(u) for u in ec[ec >= 3].index)
    say("idsplit_eligible_equals_list", eligible == listed)

    # ties the ordering rule must break, and 3.3 groups (counts only)
    t6 = t6[t6["sid"].isin(kept)].copy()
    t6["ns"] = t6["ts"].dt.as_unit("ns").astype("int64")
    t6["ms"] = (t6["ts"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
    g_ns = t6.groupby(["sid", "ns"]).size()
    say("same_learner_same_fulltime_groups", int((g_ns > 1).sum())); say("rows_in_those_groups", int(g_ns[g_ns > 1].sum()))
    g_ms = t6.groupby(["sid", "ms"]).size()
    say("same_learner_same_ms_groups", int((g_ms > 1).sum()))
    g_q = t6.groupby(["sid", "qid", "ns"])["tid"].nunique()
    say("same_learner_question_fulltime_groups_distinct_ids", int((g_q > 1).sum()))
    say("rows_in_those_question_groups", int(t6.set_index(["sid", "qid", "ns"]).index.isin(g_q[g_q > 1].index).sum()))
    o_full = t6.sort_values(["sid", "ns", "tid"], kind="mergesort")["tid"].to_numpy()
    o_ms = t6.sort_values(["sid", "ms", "tid"], kind="mergesort")["tid"].to_numpy()
    say("rows_placed_differently_ms_vs_fulltime_order", int((o_full != o_ms).sum()))
    o_file = t6.sort_values(["sid"], kind="mergesort")["tid"].to_numpy()
    say("rows_placed_differently_file_vs_fulltime_order", int((o_full != o_file).sum()))
    say("ms_min_max_year", [int(t6["ts"].dt.year.min()), int(t6["ts"].dt.year.max())])

    # ---------------------------------------------------------------- KC table (item metadata)
    qkc = pd.read_csv(io.BytesIO(inner.read("Question_KC_Relationships.csv")), dtype=str)
    say("qkc_columns", list(qkc.columns)); say("qkc_rows", len(qkc))
    qcol = "question_id"; kcol = "knowledgecomponent_id"
    say("qkc_has_registered_columns", qcol in qkc.columns and kcol in qkc.columns)
    if qcol in qkc.columns and kcol in qkc.columns:
        qv2, qok2 = as_int(qkc[qcol]); kv2, kok2 = as_int(qkc[kcol])
        say("qkc_rows_missing_or_non_integer", int((~(qok2 & kok2)).sum()))
        pairs = pd.DataFrame({"q": qv2[qok2 & kok2].astype("int64"), "k": kv2[qok2 & kok2].astype("int64")})
        say("qkc_duplicate_pairs", int(pairs.duplicated().sum()))
        per_q = pairs.drop_duplicates().groupby("q")["k"].nunique()
        say("qkc_questions", int(per_q.size)); say("qkc_kcs", int(pairs["k"].nunique()))
        say("qkc_questions_by_number_of_kcs", {int(k): int(v) for k, v in per_q.value_counts().sort_index().items()})
        tq = t6["qid"]
        say("tx_questions_distinct", int(tq.nunique()))
        say("tx_questions_without_kc", int((~pd.Series(tq.unique()).isin(per_q.index)).sum()))
        say("tx_rows_on_questions_without_kc", int((~tq.isin(per_q.index)).sum()))
        multi = per_q[per_q > 1].index
        say("tx_questions_multi_kc", int(pd.Series(tq.unique()).isin(multi).sum()))
        say("tx_rows_on_multi_kc_questions", int(tq.isin(multi).sum()))
        say("qkc_questions_not_in_tx", int((~per_q.index.isin(tq.unique())).sum()))
    print("schema check done (counts only; answer_state never read)", flush=True)


if __name__ == "__main__":
    main()
