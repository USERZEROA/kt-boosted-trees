"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

Public subset. The synthetic SH54 and confidence generators and their CLI branches are omitted.
For checks, specify --kit and --private explicitly. Keep all heldout copies under the private root.

S9-specific checks of the converted DBE-KT22 files (Paper 5 append 3, 6.2-6.4, 17.2). Run after the converter, make_gt
and the converter's 'gt' step, before any S9 fit. Prints PASS / FAIL with counts only (no value, row or per-learner
number; no label share). Detailed results go to a JSON in the private directory. Sets umask 077.

  checks  6.2 items 1-10. The source side is recomputed here from the ADA ZIP, independently of the converter (plain
          Python per row, its own time parser parse_ts for the ADA format, its own KC mapping):
           1 role and fold of every uid equal the split list; learners outside the list: 0
           2 training/validation files hold no test uid; test files only test uids (S and G arms)
           3 every position's question, time, concept (and response) equal its source transaction (via list B); each
             learner has as many positions as retained source rows
           4 times non-decreasing within a learner; order = (full-precision start_time, id)
           5 concept strings = the 3.6 mapping (KC ids ascending by value, "_", "nokc")
           6 responses only 0 / 1; no usetimes column
           7 T recomputed from the training/validation events = gt_info.json
           8 list A and list B agree; every kept transaction exactly once in the official sequence files (window file
             excluded), E8 pieces excepted; list B of the G arm inside list B of the S arm
           9 scored keys (time >= T, position >= 1, selectmask 1, response 0/1), scored learners and n_eff (13); one
             source transaction per key (whether both label classes occur is checked in the scoring run, plan SH86)
          10 private directories 700 and files 600; the shared paths are only symlinks into the private directory
  sh78    6.4 two-pass check on the non-test learners (list folds and numeric T fixed): pass A = the official G arm;
          pass B = the converter run on the raw rows with start_time < T only. Per fold: the pre-T source transactions
          (set and order), row boundaries, responses, raw question ids and the donor counts of the transition keys.
  xlearner    6.8 (plan round 10, AC10 L15) at the probe's scoring entry: test learner A scored alone, after B, and after
          B with B's earlier answers flipped gives identical features; a legitimate extra training donor gives the
          hand-computed rate and count. Run from ours/ with TS_SHIFT=3 NO_IDORDER=1 NO_TS=0.
  heldout     6.9 (plan round 11, SH86) at the production converter: held-out learners' answers flipped -> identical
          training/validation files, encodings and pyKT entry; questions / KCs seen only among held-out learners counted
          (and, if any, the vocabulary change when their attempts fail E5 reported).
  avail       6.11 (plan round 13, 修31 / 修32) label-free availability of every scored key's history: end_time is read
          for the first time here. Times of record use the converter's convention exactly (pd.to_datetime(errors=
          "coerce", utc=True), UTC milliseconds floored: dbe_kt22_preprocess.parse_time / to_ns / floor_ms); parse_ts
          cross-checks every start and end (append 3b). A disagreement, a missing or unparseable value, or an end
          before the start makes the end time "unknown"; any disagreement on a start or an end fails the check (it
          means a parser fault, as in the initial preparation run). A history row h of key r (same test
          row, earlier position) is strictly available iff start_h < start_r and end_h <= start_r; otherwise it is hidden:
          simultaneous (start_h == start_r), open (started earlier, ended after start_r; "submitted after" if also after
          end_r) or unknown end. Training side: G-arm training/validation positions whose end is after T ("late") or
          unknown; T_late = max(T, latest late end). Writes, owner-only: <G>/test_strict_sequences_quelevel.csv with one
          pure-prefix row per scored key (the record-order history of its test row, then the key; selectmask 1 only at
          the key) and one strict row per affected key (strictly available history only, if any), its list B
          (<manifest>/B_strict/) and the key map <G>/test_strict_keys.csv (prefix_version / strict_version flags; a key
          enters the strict version only with a non-empty strict history and start >= T_late). Counts only.
All of these are weight-free and run before the first fit (plan 修27). The checks that need trained weights belong to the
one scoring run (append 3, section 12).
  lock    17.2 data lock record (hashes and counts only).

usage:
  python -I dbe_kt22_check.py checks <zip> <split csv> <S dir> <G dir> <manifest dir> <out json>
                                     --kit KIT --private PRIVATE_ROOT [--split_sha256 H]
  python -I dbe_kt22_check.py sh78   <zip> <split csv> <pykt-toolkit dir> <S dir> <G dir> <manifest dir> <work dir> <out json>
                                     [--split_sha256 H]
  (cd ours; TS_SHIFT=3 NO_IDORDER=1 NO_TS=0 python -I ../p5/s9/dbe_kt22_check.py xlearner ../ours_data dbe_kt22_gt70 <out json>)
  python -I dbe_kt22_check.py avail  <zip> <S dir> <G dir> <manifest dir> <out json>
  python -I dbe_kt22_check.py lock   <S dir> <G dir> <manifest dir> <checks dir> <data_config.json> <out txt>
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import stat
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INNER = "2_DBE_KT22_datafiles_100102_csv.zip"
TV, TVO = "train_valid_sequences_quelevel.csv", "train_valid_quelevel.csv"
TE, TEO, TW = "test_sequences_quelevel.csv", "test_quelevel.csv", "test_window_sequences_quelevel.csv"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
KIT = HERE.parents[1]
PRIVATE = None
SHARED = ("pykt-toolkit/data/dbe_kt22", "pykt-toolkit/data/dbe_kt22_gt70", "ours_data/dbe_kt22", "ours_data/dbe_kt22_gt70")


def say(*a):
    print(*a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def res(ok, **kw):
    return {"result": "PASS" if ok else "FAIL", **kw}


def read(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def toks(s):
    return str(s).split(",")


# ---------------------------------------------------------------------------------------------------- time parser
# append 3b: the ADA file writes every time as 'YYYY-MM-DD HH:MM:SS.fff -HHMM' (29 characters: a space, then a basic-
# format offset). datetime.fromisoformat rejects the space before the offset, so the round-13 check parsed no time at
# all (initial preparation run). parse_ts reads that format and the extended ISO forms; a missing offset is UTC,
# as in the converter's pd.to_datetime(utc=True). Milliseconds are floored, as the converter's floor_ms.
TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:[.,](\d{1,9}))?"
                   r"\s?(Z|[+-]\d{2}(?::?\d{2})?)?")
NA_TIME = ("", "na", "n/a", "nan", "nat", "null", "none", "<na>", "#n/a")


def parse_ts(v):
    """(aware datetime, "ok") or (None, "missing" | "unparseable") for one time string."""
    v = (v or "").strip()
    if v.lower() in NA_TIME:
        return None, "missing"
    m = TS_RE.fullmatch(v)
    if not m:
        return None, "unparseable"
    Y, M, D, h, mi, sec, frac, tz = m.groups()
    if tz is None or tz == "Z":
        tzi = timezone.utc
    else:
        sign = -1 if tz[0] == "-" else 1
        digits = tz[1:].replace(":", "")
        hh, mm = int(digits[:2]), int(digits[2:4] or 0)
        if hh > 23 or mm > 59:
            return None, "unparseable"
        off = timedelta(hours=hh, minutes=mm)
        tzi = timezone(sign * off)
    try:
        dt = datetime(int(Y), int(M), int(D), int(h), int(mi), int(sec), int((frac or "0")[:6].ljust(6, "0")), tzinfo=tzi)
    except ValueError:
        return None, "unparseable"
    return dt, "ok"


def ts_ms(dt):
    return (dt - EPOCH) // timedelta(milliseconds=1)


# ---------------------------------------------------------------------------------------------------- source side
def source(zip_path, split):
    """Independent recomputation of the retained transactions: tid -> (sid, qid, dt, ms, resp)."""
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read(INNER)))
    rows = csv.DictReader(io.StringIO(inner.read("Transaction.csv").decode("utf-8-sig"), newline=""))
    listed = set(split)
    seen, out = set(), []
    missing = ("", "na", "n/a", "nan", "null", "none", "<na>", "#n/a")
    for x in rows:
        sid, qid, st, tid = ((x.get(k) or "").strip() for k in ("student_id", "question_id", "start_time", "id"))
        if sid.lower() in missing or qid.lower() in missing or st.lower() in missing:
            continue                                                   # E1
        if not (sid.lstrip("+-").isdigit() and qid.lstrip("+-").isdigit()):
            continue                                                   # E2
        dt, _ = parse_ts(st)                                           # E3
        if dt is None:
            continue
        if tid in seen:                                                # E4
            continue
        seen.add(tid)
        a = (x.get("answer_state") or "").strip().lower()
        if a not in ("true", "false", "1", "0", "t", "f"):            # E5
            continue
        if int(sid) not in listed:                                     # E6
            continue
        out.append((int(tid), int(sid), int(qid), dt, ts_ms(dt), int(a in ("true", "1", "t"))))
    n = Counter(r[1] for r in out)
    out = [r for r in out if n[r[1]] >= 3]                             # E7
    out.sort(key=lambda r: (r[1], r[3], r[0]))
    kc = defaultdict(set)
    for x in csv.DictReader(io.StringIO(inner.read("Question_KC_Relationships.csv").decode("utf-8-sig"), newline="")):
        kc[int(x["question_id"])].add(int(x["knowledgecomponent_id"]))
    cstr = {q: "_".join(str(k) for k in sorted(v)) for q, v in kc.items()}
    return out, cstr


def kmaps(k2i):
    return ({v: int(k) for k, v in k2i["uid"].items()}, {v: int(k) for k, v in k2i["questions"].items()},
            {v: k for k, v in k2i["concepts"].items()})


def raw_concept(cidx, i2c):
    return "_".join(i2c[int(c)] for c in cidx.split("_"))


# ---------------------------------------------------------------------------------------------------- 6.2 checks
def run_checks(zip_path, split_path, s_dir, g_dir, man, kit=KIT, private=PRIVATE, split_sha=None):
    s_dir, g_dir, man = Path(s_dir), Path(g_dir), Path(man)
    split = pd.read_csv(split_path)
    if split_sha and sha256(split_path) != split_sha:
        raise SystemExit("split list hash differs")
    role = dict(zip(split.student_id.astype(int), split.role)); fold = dict(zip(split.student_id.astype(int), split.fold.astype(int)))
    src, cstr = source(zip_path, role)
    by_tid = {r[0]: r for r in src}
    k2i = json.loads((s_dir / "keyid2idx.json").read_text())
    i2s, i2q, i2c = kmaps(k2i)
    files = {("S", f): s_dir / f for f in (TVO, TV, TEO, TE, TW)}
    files[("G", TV)] = g_dir / TV
    bfiles = {("S", f): man / "B_S" / f for f in (TVO, TV, TEO, TE, TW)}
    bfiles[("G", TV)] = man / "B_G" / TV
    D = {k: read(p) for k, p in files.items()}
    B = {k: read(p) for k, p in bfiles.items()}
    out = {}
    # 1 role / fold per uid
    bad1, outside = 0, 0
    for (arm, f), df in D.items():
        for u, fo in zip(df["uid"], df["fold"]):
            s = i2s.get(int(u))
            if s is None or s not in role:
                outside += 1; continue
            exp_f = -1 if role[s] == "test" else fold[s]
            bad1 += int(fo) != exp_f
    out["1_role_fold"] = res(bad1 == 0 and outside == 0, rows_with_other_fold=bad1, rows_outside_list=outside)
    # 2 file membership
    bad2 = 0
    for (arm, f), df in D.items():
        want = "train" if f in (TV, TVO) else "test"
        bad2 += sum(1 for u in df["uid"] if role.get(i2s.get(int(u))) != want)
    out["2_uid_disjoint"] = res(bad2 == 0, rows_in_wrong_file=bad2)
    # 3 / 5 / 6 positions against the source
    mq = mt = mc = mr = unk = 0; badr = 0; use = 0
    for k, df in D.items():
        b = B[k]
        use += "usetimes" in df.columns
        if not (len(df) == len(b) and (df["uid"] == b["uid"]).all()):
            unk += 1; continue
        for qs, ts, cs, rs, bs in zip(df["questions"], df["timestamps"], df["concepts"], df["responses"], b["timestamps"]):
            for q, t, c, r, tid in zip(toks(qs), toks(ts), toks(cs), toks(rs), toks(bs)):
                if q == "-1":
                    badr += r != "-1"
                    continue
                badr += r not in ("0", "1")
                x = by_tid.get(int(tid))
                if x is None:
                    unk += 1; continue
                mq += i2q[int(q)] != x[2]; mt += int(t) != x[4]; mr += int(r) != x[5]
                mc += raw_concept(c, i2c) != cstr.get(x[2], "nokc")
    per_l = Counter(r[1] for r in src)
    got_l = Counter()
    for f in (TVO, TEO):
        for u, qs in zip(D[("S", f)]["uid"], D[("S", f)]["questions"]):
            got_l[i2s[int(u)]] += sum(1 for q in toks(qs) if q != "-1")
    out["3_positions_vs_source"] = res(mq == 0 and mt == 0 and mr == 0 and unk == 0 and got_l == per_l,
                                       question_mismatch=mq, time_mismatch=mt, response_mismatch=mr,
                                       unknown_transactions=unk, learners=len(per_l),
                                       learners_with_other_count=sum(1 for u in set(per_l) | set(got_l) if per_l[u] != got_l[u]))
    out["5_concepts"] = res(mc == 0 and unk == 0, concept_mismatch=mc)
    out["6_responses_no_usetimes"] = res(badr == 0 and use == 0, bad_response_values=badr, files_with_usetimes=use)
    # 4 order
    exp_order = defaultdict(list)
    for r in src:
        exp_order[r[1]].append(r[0])
    bad4, dec = 0, 0
    for f in (TVO, TEO):
        df, b = D[("S", f)], B[("S", f)]
        for u, ts, bs in zip(df["uid"], df["timestamps"], b["timestamps"]):
            t = [int(v) for v in toks(ts) if v != "-1"]; ids = [int(v) for v in toks(bs) if v != "-1"]
            dec += sum(1 for i in range(1, len(t)) if t[i] < t[i - 1])
            bad4 += ids != exp_order[i2s[int(u)]]
    out["4_order"] = res(bad4 == 0 and dec == 0, learners_other_order=bad4, decreasing_steps=dec)
    # 7 T
    info = json.loads((g_dir / "gt_info.json").read_text())
    ev = []
    for qs, rs, ts in zip(D[("S", TV)]["questions"], D[("S", TV)]["responses"], D[("S", TV)]["timestamps"]):
        for q, r, t in zip(toks(qs), toks(rs), toks(ts)):
            if float(q) >= 0 and float(r) >= 0 and float(t) >= 0:
                ev.append(float(t))
    tv_src = [float(r[4]) for r in src if role[r[1]] == "train"]
    T_rec = float(np.quantile(np.array(ev), info["quantile"]))
    out["7_T"] = res(T_rec == float(info["T"]), recorded=float(info["T"]), recomputed=T_rec,
                     T_utc=datetime.fromtimestamp(T_rec / 1000, timezone.utc).isoformat(),
                     events=len(ev), training_source_events=len(tv_src))
    # 8 list A / list B
    la = pd.read_csv(man / "listA_order.csv")
    lA = {int(u): [int(t) for t in str(s).split()] for u, s in zip(la["student_id"], la["tids"])}
    lB = {}
    for f in (TVO, TEO):
        for u, bs in zip(B[("S", f)]["uid"], B[("S", f)]["timestamps"]):
            lB[i2s[int(u)]] = [int(v) for v in toks(bs) if v != "-1"]
    cnt = Counter()
    for f in (TV, TE):
        for bs in B[("S", f)]["timestamps"]:
            cnt.update(int(v) for v in toks(bs) if v != "-1")
    e8 = 0
    for u, ids in exp_order.items():
        n = len(ids); rest = n - 200 * (n // 200)
        e8 += rest if rest < 3 else 0
    s_tids = set(cnt)
    g_tids = [int(v) for bs in B[("G", TV)]["timestamps"] for v in toks(bs) if v != "-1"]
    ok8 = lA == lB == dict(exp_order) and set(cnt.values()) <= {1} and len(cnt) == len(src) - e8 and set(g_tids) <= s_tids \
        and len(g_tids) == len(set(g_tids))
    out["8_lists"] = res(ok8, listA_equals_listB=lA == lB, listA_equals_source=lA == dict(exp_order),
                         seq_transactions=len(cnt), seq_repeats=sum(1 for v in cnt.values() if v != 1),
                         e8_positions=e8, g_arm_outside_s=len(set(g_tids) - s_tids))
    # 9 scored keys, n_eff (the two-label-class check of the held-out events belongs to the scoring run: plan SH86)
    T = float(info["T"]); m_l = Counter(); keys = 0; key_tids = Counter()
    te, bte = D[("S", TE)], B[("S", TE)]
    for u, qs, ts, rs, ss, bs in zip(te["uid"], te["questions"], te["timestamps"], te["responses"], te["selectmasks"],
                                     bte["timestamps"]):
        for j, (q, t, r, sm, tid) in enumerate(zip(toks(qs), toks(ts), toks(rs), toks(ss), toks(bs))):
            if j >= 1 and q != "-1" and sm == "1" and r in ("0", "1") and float(t) >= T:
                keys += 1; m_l[u] += 1; key_tids[tid] += 1
    m = np.array(list(m_l.values()), float)
    neff = float(m.sum() ** 2 / (m ** 2).sum()) if len(m) else 0.0
    out["9_scored"] = res(keys > 0 and max(key_tids.values(), default=1) == 1,
                          scored_keys=keys, scored_learners=len(m_l), n_eff=round(neff, 2),
                          test_learners=int(te["uid"].nunique()),
                          keys_sharing_a_transaction=sum(v - 1 for v in key_tids.values() if v > 1))
    # 10 permissions and shared links
    out["10_permissions"] = perms(kit, private)
    out["all_pass"] = all(v["result"] == "PASS" for k, v in out.items() if isinstance(v, dict) and "result" in v)
    return out


def perms(kit, private):
    kit, private = Path(kit), Path(private).resolve()
    bad_dir, bad_file, links_out, n = 0, 0, 0, 0
    for root in [private] + [p for p in private.parents if p.name == "data_private"]:
        bad_dir += stat.S_IMODE(root.stat().st_mode) != 0o700
    for p in private.rglob("*"):
        n += 1
        if p.is_symlink():
            links_out += not str(p.resolve()).startswith(str(private) + os.sep)
        elif p.is_dir():
            bad_dir += stat.S_IMODE(p.stat().st_mode) != 0o700
        else:
            bad_file += stat.S_IMODE(p.stat().st_mode) != 0o600
    not_link, link_out = 0, 0
    for rel in SHARED:
        p = kit / rel
        if not p.is_symlink():
            not_link += 1
        elif not str(p.resolve()).startswith(str(private) + os.sep):
            link_out += 1
    stray = 0
    for d in (kit / "pykt-toolkit" / "data", kit / "ours_data"):
        if d.exists():
            stray += sum(1 for p in d.iterdir() if p.name.startswith("dbe_kt22") and not p.is_symlink())
    ok = bad_dir == 0 and bad_file == 0 and links_out == 0 and not_link == 0 and link_out == 0 and stray == 0
    return res(ok, entries=n, dirs_not_700=bad_dir, files_not_600=bad_file, private_links_leaving=links_out,
               shared_not_symlink=not_link, shared_links_outside_private=link_out, shared_dbe_entries_not_links=stray)


# ---------------------------------------------------------------------------------------------------- 6.4 SH78
def donor_counts(rows, first_kc):
    """transition-key donor counts by raw question id: lag 1-3, the lag-1/lag-2 pair and the first-KC lag-1 key."""
    c = Counter()
    for qs, rs in rows:
        for t in range(1, len(qs)):
            for lag in (1, 2, 3):
                if t - lag >= 0:
                    c[(f"lag{lag}", qs[t - lag], rs[t - lag], qs[t])] += 1
            if t >= 2:
                c[("pair", qs[t - 1], rs[t - 1], qs[t - 2], rs[t - 2], qs[t])] += 1
            c[("kc1", first_kc[qs[t - 1]], rs[t - 1], qs[t])] += 1
    return c


def arm_rows(tv, btv, k2i):
    i2s, i2q, i2c = kmaps(k2i)
    out = defaultdict(list)
    for fo, u, qs, rs, cs, bs in zip(tv["fold"], tv["uid"], tv["questions"], tv["responses"], tv["concepts"], btv["timestamps"]):
        v = [j for j, q in enumerate(toks(qs)) if q != "-1"]
        q_raw = [i2q[int(toks(qs)[j])] for j in v]
        fkc = {i2q[int(toks(qs)[j])]: i2c[int(toks(cs)[j].split("_")[0])] for j in v}
        out[int(fo)].append({"uid": i2s[int(u)], "tids": [int(toks(bs)[j]) for j in v], "q": q_raw,
                             "r": [int(toks(rs)[j]) for j in v], "fkc": fkc})
    return out


def sh78(zip_path, split_path, pykt, s_dir, g_dir, man, work, split_sha=None, converter=None):
    """converter: the module to run pass B with (default: dbe_kt22_preprocess); tests pass a deliberately broken copy."""
    sys.path.insert(0, str(HERE))
    P = converter
    if P is None:
        import dbe_kt22_preprocess as P
    s_dir, g_dir, man, work = Path(s_dir), Path(g_dir), Path(man), Path(work)
    T = float(json.loads((g_dir / "gt_info.json").read_text())["T"])
    kA = json.loads((s_dir / "keyid2idx.json").read_text())
    A = arm_rows(read(g_dir / TV), read(man / "B_G" / TV), kA)
    wb = work / "passB"
    P.convert(zip_path, split_path, pykt, wb / "S", wb / "man", pre_t=T, train_only=True,
              split_sha=split_sha if split_sha is not None else P.SPLIT_SHA256)
    kB = json.loads((wb / "S" / "keyid2idx.json").read_text())
    Bp = arm_rows(read(wb / "S" / TV), read(wb / "man" / "B_S" / TV), kB)
    out = {"T": T, "folds": {}}
    ident = True
    for f in range(5):
        a, b = A.get(f, []), Bp.get(f, [])
        fk = {}
        for r in a + b:
            fk.update(r["fkc"])
        da = donor_counts([(r["q"], r["r"]) for r in a], fk)
        db = donor_counts([(r["q"], r["r"]) for r in b], fk)
        keys_diff = sum(1 for k in set(da) | set(db) if da[k] != db[k])
        same_tids = [r["tids"] for r in a] == [r["tids"] for r in b]
        same_r = [r["r"] for r in a] == [r["r"] for r in b]
        same_q = [r["q"] for r in a] == [r["q"] for r in b]
        ra_ = {(r["uid"], tuple(r["tids"]), tuple(r["r"])) for r in a}
        rb_ = {(r["uid"], tuple(r["tids"]), tuple(r["r"])) for r in b}
        aff = sorted({x[0] for x in ra_ ^ rb_})
        out["folds"][f] = {"rows_A": len(a), "rows_B": len(b), "positions_A": sum(len(r["tids"]) for r in a),
                           "positions_B": sum(len(r["tids"]) for r in b), "transactions_rows_order_equal": same_tids,
                           "responses_equal": same_r, "raw_questions_equal": same_q, "donor_keys_differing": keys_diff,
                           "donor_total_A": int(sum(da.values())), "learners_affected": len(aff)}
        out.setdefault("_private_affected_learners", {})[f] = aff
        ident &= same_tids and same_r and same_q and keys_diff == 0
    out["identical"] = bool(ident)
    out["result"] = "PASS" if ident else "FAIL"
    return out


# ---------------------------------------------------------------------------------------------------- SH86 held-out labels
def _rewrite_zip(src_zip, out_zip, edit):
    """copy of the ADA ZIP with only Transaction.csv rewritten row by row (other members byte-identical)."""
    outer = zipfile.ZipFile(src_zip)
    inner = zipfile.ZipFile(io.BytesIO(outer.read(INNER)))
    text = inner.read("Transaction.csv").decode("utf-8-sig")
    rd = csv.DictReader(io.StringIO(text, newline=""))
    rows = [edit(dict(r)) for r in rd]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rd.fieldnames, quoting=csv.QUOTE_NONNUMERIC)
    w.writeheader(); w.writerows(rows)
    ib = io.BytesIO()
    with zipfile.ZipFile(ib, "w") as z:
        for n in inner.namelist():
            z.writestr(n, buf.getvalue() if n == "Transaction.csv" else inner.read(n))
    with zipfile.ZipFile(out_zip, "w") as z:
        for n in outer.namelist():
            z.writestr(n, ib.getvalue() if n == INNER else outer.read(n))
    return Path(out_zip)


def heldout(zip_path, split_path, pykt, s_dir, work, split_sha=None, converter=None):
    """plan SH86 at the production converter. (1) Every held-out (test) learner's boolean answer_state is flipped
    (invalid values stay invalid, so E5 decides as before) and the converter runs again: the training/validation files,
    keyid2idx.json and the pyKT entry (num_q, num_c, max_concepts, ...) must be identical -- the fitting inputs, model
    dimensions, encodings, unknown-item fallback and early-stopping data cannot depend on held-out answers. (2) Questions
    and KCs seen only among held-out learners are counted: they enter the given (label-free) vocabulary; when there are
    any, a second variant makes their attempts fail E5 and reports whether num_q / num_c change (interpretation by the
    given vocabulary). Counts only."""
    sys.path.insert(0, str(HERE))
    P = converter
    if P is None:
        import dbe_kt22_preprocess as P
    s_dir, work = Path(s_dir), Path(work); work.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(split_path)
    test_ids = set(str(int(u)) for u in split.loc[split.role == "test", "student_id"])
    flip = {"true": "False", "1": "0", "t": "f", "false": "True", "0": "1", "f": "t"}

    def edit(r):
        if (r.get("student_id") or "").strip() in test_ids:
            a = (r.get("answer_state") or "").strip().lower()
            if a in flip:
                r["answer_state"] = flip[a]
        return r
    zf = _rewrite_zip(zip_path, work / "heldout_flipped.zip", edit)
    sha = split_sha if split_sha is not None else P.SPLIT_SHA256
    P.convert(zf, split_path, pykt, work / "flip" / "S", work / "flip" / "man", split_sha=sha)
    same = {}
    for f in (TVO, TV, "keyid2idx.json"):
        same[f] = (s_dir / f).read_bytes() == (work / "flip" / "S" / f).read_bytes()
    e0 = json.loads((s_dir / "data_config_dbe_kt22.json").read_text())["dbe_kt22"]
    e1 = json.loads((work / "flip" / "S" / "data_config_dbe_kt22.json").read_text())["dbe_kt22"]
    same["pykt_entry_without_dpath"] = {k: v for k, v in e0.items() if k != "dpath"} == \
                                       {k: v for k, v in e1.items() if k != "dpath"}
    k2i = json.loads((s_dir / "keyid2idx.json").read_text())
    _, i2q, i2c = kmaps(k2i)

    def vocab(f):
        df = read(s_dir / f); qs, cs = set(), set()
        for qrow, crow in zip(df["questions"], df["concepts"]):
            for q, c in zip(toks(qrow), toks(crow)):
                if q != "-1":
                    qs.add(i2q[int(q)]); cs.update(i2c[int(x)] for x in c.split("_"))
        return qs, cs
    qtr, ctr = vocab(TVO); qte, cte = vocab(TEO)
    only_q, only_c = qte - qtr, cte - ctr
    out = {"flipped_heldout_answers_identical": same, "heldout_only_questions": len(only_q),
           "heldout_only_kcs": len(only_c)}
    if only_q:                                     # vocabulary through held-out answer validity (reported)
        qset = set(str(q) for q in only_q)

        def edit2(r):
            if (r.get("student_id") or "").strip() in test_ids and (r.get("question_id") or "").strip() in qset:
                r["answer_state"] = "invalid"
            return r
        z2 = _rewrite_zip(zip_path, work / "heldout_only_invalid.zip", edit2)
        P.convert(z2, split_path, pykt, work / "e5" / "S", work / "e5" / "man", split_sha=sha)
        e2 = json.loads((work / "e5" / "S" / "data_config_dbe_kt22.json").read_text())["dbe_kt22"]
        out["vocabulary_changes_when_heldout_only_attempts_fail_E5"] = {
            "num_q": [e0["num_q"], e2["num_q"]], "num_c": [e0["num_c"], e2["num_c"]],
            "training_files_identical": (s_dir / TV).read_bytes() == (work / "e5" / "S" / TV).read_bytes()}
    out["result"] = "PASS" if all(same.values()) else "FAIL"
    out["all_pass"] = out["result"] == "PASS"
    return out


# ---------------------------------------------------------------------------------------------------- AC10 L15 cross-learner
def xlearner(data_dir, ds, n_pairs=200, seed=0, faulty=False):
    """At the probe's scoring entry (the functions kt14_pairs2 / kt9_rich2 use when they score test rows, with the
    training tables of fold k fixed), learner A's features must not depend on another test learner B: A scored alone,
    after B, and after B with B's earlier answers flipped give bit-identical features (lookup counts and rates, A's own
    history, everything the booster reads; equal features give the booster's equal score). A legitimate extra training
    donor for one of A's lag-1 keys must move that rate to the hand-computed (s + 1 + 20 prior') / (n + 1 + 20) and the
    count to log1p(n + 1). faulty=True (tests only) simulates a scorer that adds B to the tables before scoring A.
    Run from ours/ with the probe's environment (TS_SHIFT=3 NO_IDORDER=1 NO_TS=0). Prints counts only."""
    env = {k: os.environ.get(k) for k in ("TS_SHIFT", "NO_IDORDER", "NO_TS")}
    if env != {"TS_SHIFT": "3", "NO_IDORDER": "1", "NO_TS": "0"}:
        raise SystemExit(f"xlearner needs the probe environment TS_SHIFT=3 NO_IDORDER=1 NO_TS=0, got {env}")
    sys.path.insert(0, str(KIT / "ours"))
    import kt1_gbdt as K
    import kt8_rich as K8
    import kt9_rich2 as K9
    import kt14_pairs2 as K14
    argv = sys.argv; sys.argv = [argv[0], str(data_dir), ds]
    import kt12b_generic as Gk
    sys.argv = argv
    d = Path(data_dir) / ds
    tv, te = pd.read_csv(d / TV), pd.read_csv(d / TE)
    tv_rows, te_rows = K.parse(tv, "question"), K.parse(te, "question")
    tv_ts, te_ts = K8.parse_ts(tv), K8.parse_ts(te)
    allr = tv_rows + te_rows
    ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    Gk.set_gq(nq)
    E, S = K8.sim_from("kc_q", nq); Ec = E - E.mean(0)
    Pm = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
    S2 = K8.sim_from("kc_q", nq)[1]; CS = K8.sim_from("kc_c", ncon)[1]
    uid = te["uid"].to_numpy()

    def feats(rows, tss, tabs, ptabs):
        X, y, ro, po = K9.build4(rows, tss, tabs, ncon, nq, S, Pm, S2, CS)
        Kk, yk, qt = K14.keys(rows, S, nq)
        F = K14.lookup(ptabs, Kk, tabs[1][qt])
        return np.nan_to_num(np.hstack([X, F]), nan=-999.0), ro, po, Kk, qt

    def flip(r_):
        c, q, kc, nkc, r, sm, f = r_
        r2 = r.copy(); m = r >= 0; r2[m] = 1 - r[m]
        return (c, q, kc, nkc, r2, sm, f)

    def tables_of(rows):
        Kk, yk, _ = K14.keys(rows, S, nq)
        return K.te_tables(rows, ncon, nq), K14.tables(Kk, yk)
    rng = np.random.default_rng(seed)
    cand = [i for i, r_ in enumerate(te_rows) if int(((r_[0] >= 0) & (r_[4] >= 0)).sum()) >= 3]
    out = {"folds": {}}
    ok_all = True
    for k in range(5):
        tr = [r_ for r_ in tv_rows if r_[6] != k]
        tabs, ptabs = tables_of(tr)
        diff_pos = cmp_pos = pairs = 0
        for _ in range(n_pairs):
            a, b = (int(x) for x in rng.choice(cand, 2, replace=False))
            if uid[a] == uid[b]:
                continue
            pairs += 1
            XA, roA, poA, _, _ = feats([te_rows[a]], [te_ts[a]], tabs, ptabs)
            res_ab = []
            for B in (te_rows[b], flip(te_rows[b])):
                t_, p_ = (tables_of(tr + [B]) if faulty else (tabs, ptabs))
                X2, ro2, po2, _, _ = feats([B, te_rows[a]], [te_ts[b], te_ts[a]], t_, p_)
                m = ro2 == 1
                res_ab.append((X2[m], po2[m]))
            cmp_pos += len(poA)
            for X2, po2 in res_ab:
                if X2.shape != XA.shape or not np.array_equal(po2, poA):
                    diff_pos += len(poA)
                else:
                    diff_pos += int((X2 != XA).any(axis=1).sum())
        # legitimate extra training donor for a lag-1 key of one test learner: hand-computed rate and count
        donor_ok, donor_n = True, 0
        for a in cand[:20]:
            Xa, ro, po, Kk, qt = feats([te_rows[a]], [te_ts[a]], tabs, ptabs)
            j = np.flatnonzero(Kk[:, 0] >= 0)
            if not len(j):
                continue
            j = int(j[0]); key = int(Kk[j, 0]); p = int(po[j])
            c, q, kc, nkc, r, sm, f = te_rows[a]
            u, s_, n_ = ptabs[0]
            hit = np.searchsorted(u, key); found = hit < len(u) and u[hit] == key
            s0, n0 = (float(s_[hit]), float(n_[hit])) if found else (0.0, 0.0)
            donor = (c[p - 1:p + 1].copy(), q[p - 1:p + 1].copy(), kc[p - 1:p + 1].copy(), nkc[p - 1:p + 1].copy(),
                     np.array([r[p - 1], 1], np.int64), np.ones(2, np.int64), (k + 1) % 5)
            tabs2, ptabs2 = tables_of(tr + [donor])
            F2 = K14.lookup(ptabs2, Kk, tabs2[1][qt])
            prior2 = tabs2[1][qt[j:j + 1]]                       # the dtype lookup computes with
            want = ((np.array([s0 + 1.0]) + 20 * prior2) / (np.array([n0 + 1.0]) + 20)).astype(np.float32)[0]
            donor_ok &= bool(F2[j, 0] == want and F2[j, 1] == np.float32(np.log1p(n0 + 1)))
            donor_n += 1
            break
        out["folds"][k] = {"pairs": pairs, "positions_compared": cmp_pos, "positions_differing": diff_pos,
                           "donor_checks": donor_n, "donor_rate_hand_computed": donor_ok}
        ok_all &= diff_pos == 0 and donor_n == 1 and donor_ok
    out["result"] = "PASS" if ok_all else "FAIL"
    out["all_pass"] = ok_all
    return out


# ---------------------------------------------------------------------------------------------------- 6.11 availability
STRICT = "test_strict_sequences_quelevel.csv"
STRICT_KEYS = "test_strict_keys.csv"
LATE_BUCKETS = (("le_1min", 60_000), ("le_1h", 3_600_000), ("le_1day", 86_400_000), ("gt_1day", float("inf")))


def _bucket(ms):
    for name, lim in LATE_BUCKETS:
        if ms <= lim:
            return name


def converter_ms(series):
    """the converter's own convention (dbe_kt22_preprocess.parse_time, to_ns, floor_ms): (int64 ms, parsed mask)."""
    sys.path.insert(0, str(HERE))
    import dbe_kt22_preprocess as P
    t = P.parse_time(series)
    ok = t.notna().to_numpy()
    out = np.zeros(len(series), np.int64)
    if ok.any():
        out[ok] = P.floor_ms(P.to_ns(t[ok]))
    return out, ok


def transaction_times(zip_path):
    """tid -> (start ms, end ms or None, end status) for the first row of every integer transaction id (E4 keeps the
    first), and agreement counts. Reads only the id, start_time and end_time columns. Values of record: the
    converter's convention (converter_ms). Every value is cross-checked with parse_ts. End status: ok, missing,
    unparseable, before_start, or parser_disagreement (the two disagree on the value or on its validity)."""
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read(INNER)))
    df = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), usecols=["id", "start_time", "end_time"], dtype=str,
                     keep_default_na=False, encoding="utf-8-sig")
    ids = df["id"].str.strip()
    ok = ids.str.fullmatch(r"[+-]?\d+")
    df = df[ok].assign(tid=ids[ok].astype(np.int64)).drop_duplicates("tid", keep="first").reset_index(drop=True)
    s_c, s_ok = converter_ms(df["start_time"])
    e_c, e_ok = converter_ms(df["end_time"])
    tx, agree = {}, Counter()
    for i, (tid, st, en) in enumerate(zip(df["tid"], df["start_time"], df["end_time"])):
        sd, _ = parse_ts(st)
        ed, stat_ = parse_ts(en)
        s_own = ts_ms(sd) if sd is not None else None
        s = int(s_c[i]) if s_ok[i] else None
        agree["start_disagreement"] += (s_own is None) != (s is None) or (s is not None and s_own != s)
        e_own = ts_ms(ed) if ed is not None else None
        e = int(e_c[i]) if e_ok[i] else None
        if (e_own is None) != (e is None) or (e is not None and e_own != e):
            stat_, e = "parser_disagreement", None
            agree["end_disagreement"] += 1
        elif e is None:
            stat_ = stat_ if stat_ != "ok" else "unparseable"
        if stat_ == "ok" and s is not None and e < s:
            stat_, e = "before_start", None
        tx[int(tid)] = (s, e if stat_ == "ok" else None, stat_)
    agree["rows"] = len(df)
    return tx, dict(agree)


def availability(zip_path, s_dir, g_dir, man):
    """plan 修31 / 修32 (append 3, 6.11): label-free. See the module docstring (avail)."""
    s_dir, g_dir, man = Path(s_dir), Path(g_dir), Path(man)
    tx, agree = transaction_times(zip_path)
    T = float(json.loads((g_dir / "gt_info.json").read_text())["T"])
    unknown_tx = (None, None, "unknown_transaction")
    # training side: every G-arm training / validation position (fitting, early stopping, donor and peer tables)
    gtv, bgtv = read(g_dir / TV), read(man / "B_G" / TV)
    tr = Counter(); late_b = Counter(); t_late = T
    for qs, ts, bs in zip(gtv["questions"], gtv["timestamps"], bgtv["timestamps"]):
        for q, t, b in zip(toks(qs), toks(ts), toks(bs)):
            if q == "-1":
                continue
            tr["positions"] += 1
            tr["start_at_or_after_T"] += float(t) >= T
            s, e, st = tx.get(int(b), unknown_tx)
            if st != "ok":
                tr["unknown_end"] += 1; tr[f"unknown_{st}"] += 1
            elif e > T:
                tr["late"] += 1; late_b[_bucket(e - T)] += 1; t_late = max(t_late, e)
    # test side
    te, bte = read(s_dir / TE), read(man / "B_S" / TE)
    if not (len(te) == len(bte) and (te["uid"] == bte["uid"]).all()):
        raise SystemExit("list B of the test file does not match the test file")
    cols = list(te.columns); per_pos = [c for c in cols if c not in ("fold", "uid")]
    rows, brows, kmap = [], [], []
    n = Counter(); hidden = Counter(); end_st = Counter(); learners, learners_aff = set(), set()

    def add(i, tk, tids, Lr, pos_list, info):
        row = {"fold": te["fold"][i], "uid": te["uid"][i]}
        for c in per_pos:
            v = ["-1"] * (len(pos_list) - 1) + ["1"] if c == "selectmasks" else [tk[c][j] for j in pos_list]
            row[c] = ",".join(v + ["-1"] * (Lr - len(pos_list)))
        brow = dict(row); brow["timestamps"] = ",".join([str(tids[j]) for j in pos_list] + ["-1"] * (Lr - len(pos_list)))
        kmap.append(dict(info, strict_row=len(rows), positions=" ".join(map(str, pos_list))))
        rows.append(row); brows.append(brow)

    for i in range(len(te)):
        tk = {c: toks(te[c][i]) for c in per_pos}
        tids = [int(v) for v in toks(bte["timestamps"][i])]
        q, ts, rs, sm = tk["questions"], tk["timestamps"], tk["responses"], tk["selectmasks"]
        Lr = len(q)
        for j in range(Lr):
            if q[j] == "-1":
                continue
            x = tx.get(tids[j], unknown_tx)
            n["start_mismatch"] += x[0] != int(ts[j])
            end_st[x[2]] += 1
        for p in range(1, Lr):
            if not (q[p] != "-1" and sm[p] == "1" and rs[p] in ("0", "1") and float(ts[p]) >= T):
                continue
            s_r = int(ts[p]); _, e_r, _ = tx.get(tids[p], unknown_tx)
            hist, avail, cat = [], [], Counter()
            for h in range(p):
                if q[h] == "-1":
                    continue
                hist.append(h)
                s_h = int(ts[h]); _, e_h, st_h = tx.get(tids[h], unknown_tx)
                if st_h == "ok" and e_r is not None and e_h > e_r:
                    cat["submitted_after"] += 1
                if s_h > s_r:
                    cat["order_violation"] += 1
                elif s_h == s_r:
                    cat["simultaneous"] += 1
                elif st_h != "ok":
                    cat["unknown_end"] += 1
                elif e_h > s_r:
                    cat["open"] += 1
                else:
                    avail.append(h); n["boundary_end_equals_start"] += e_h == s_r
            aff = len(avail) < len(hist)
            in_t = s_r >= t_late
            n["scored_keys"] += 1; learners.add(te["uid"][i])
            n["keys_before_T_late"] += not in_t
            for k_, v_ in cat.items():
                hidden[k_] += v_; n[f"keys_with_{k_}"] += 1
            info = {"main_row": i, "main_pos": p, "n_hist": len(hist), "n_avail": len(avail),
                    **{f"n_{k_}": cat[k_] for k_ in ("simultaneous", "open", "submitted_after", "unknown_end")}}
            add(i, tk, tids, Lr, hist + [p], dict(info, kind="P", prefix_version=1, strict_version=int(not aff and in_t)))
            if aff:
                n["affected_keys"] += 1; learners_aff.add(te["uid"][i])
                if avail:
                    add(i, tk, tids, Lr, avail + [p], dict(info, kind="S", prefix_version=0, strict_version=int(in_t)))
                else:
                    n["keys_empty_strict_history"] += 1
    (man / "B_strict").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(g_dir / STRICT, index=False)
    pd.DataFrame(brows, columns=cols).to_csv(man / "B_strict" / STRICT, index=False)
    kcols = ["strict_row", "kind", "main_row", "main_pos", "prefix_version", "strict_version", "n_hist", "n_avail",
             "n_simultaneous", "n_open", "n_submitted_after", "n_unknown_end", "positions"]
    km = pd.DataFrame(kmap, columns=kcols); km.to_csv(g_dir / STRICT_KEYS, index=False)
    # read the written files back: every row reproduces its main tokens at the listed positions
    st_df, sb_df = read(g_dir / STRICT), read(man / "B_strict" / STRICT)
    bad_rows = 0
    for k_, (pos, mr) in enumerate(zip(km["positions"], km["main_row"])):
        pl = [int(v) for v in str(pos).split()]
        main_tok = {c: toks(te[c][mr]) for c in per_pos}
        for c in per_pos:
            got = toks(st_df[c][k_])
            want = ["-1"] * (len(pl) - 1) + ["1"] if c == "selectmasks" else [main_tok[c][j] for j in pl]
            bad_rows += got != want + ["-1"] * (len(main_tok[c]) - len(pl))
        bad_rows += toks(sb_df["timestamps"][k_])[:len(pl)] != [toks(bte["timestamps"][mr])[j] for j in pl]
        bad_rows += st_df["uid"][k_] != te["uid"][mr]
    one_p = int((km.kind == "P").sum()) == n["scored_keys"] and not km[km.kind == "P"].duplicated(["main_row", "main_pos"]).any()
    one_s = int((km.kind == "S").sum()) == n["affected_keys"] - n["keys_empty_strict_history"]
    ok = (n["start_mismatch"] == 0 and hidden["order_violation"] == 0 and tr["start_at_or_after_T"] == 0
          and bad_rows == 0 and one_p and one_s and n["scored_keys"] > 0
          and agree.get("start_disagreement", 0) == 0 and agree.get("end_disagreement", 0) == 0)
    nk = max(n["scored_keys"], 1)
    out = {"scored_keys": n["scored_keys"], "affected_keys": n["affected_keys"],
           "affected_share": round(n["affected_keys"] / nk, 6),
           "keys_with": {k_: n[f"keys_with_{k_}"] for k_ in ("simultaneous", "open", "submitted_after", "unknown_end")},
           "hidden_history_rows": {k_: hidden[k_] for k_ in ("simultaneous", "open", "submitted_after", "unknown_end")},
           "history_end_equals_key_start": n["boundary_end_equals_start"],
           "scored_learners": len(learners), "learners_with_affected_keys": len(learners_aff),
           "keys_empty_strict_history": n["keys_empty_strict_history"],
           "training": {"positions": tr["positions"], "late_end_after_T": tr["late"], "unknown_end": tr["unknown_end"],
                        "unknown_share": round(tr["unknown_end"] / max(tr["positions"], 1), 6),
                        "unknown_by_reason": {k_[8:]: v_ for k_, v_ in tr.items() if k_.startswith("unknown_") and k_ != "unknown_end"},
                        "late_by_lateness": dict(late_b), "T_late_minus_T": _bucket(t_late - T) if tr["late"] else "none",
                        "start_at_or_after_T": tr["start_at_or_after_T"]},
           "keys_before_T_late": n["keys_before_T_late"],
           "prefix_version_keys": int(km.prefix_version.sum()), "strict_version_keys": int(km.strict_version.sum()),
           "strict_file_rows": len(km), "test_positions_end_status": dict(end_st),
           "start_time_mismatch": n["start_mismatch"], "order_violations": hidden["order_violation"],
           "parser_agreement": {"rows": agree.get("rows", 0), "start_disagreement": agree.get("start_disagreement", 0),
                                "end_disagreement": agree.get("end_disagreement", 0)},
           "rows_not_reproducing_main_tokens": bad_rows,
           "sha256": {"strict_file": sha256(g_dir / STRICT), "strict_list_B": sha256(man / "B_strict" / STRICT),
                      "key_map": sha256(g_dir / STRICT_KEYS)}}
    return {"avail": res(ok, **out), "all_pass": ok}


# ---------------------------------------------------------------------------------------------------- 17.2 lock
def lock(s_dir, g_dir, man, checks_dir, cfg, out_txt):
    s_dir, g_dir, man, checks_dir = Path(s_dir), Path(g_dir), Path(man), Path(checks_dir)
    L = ["# Paper 5 S9 data lock record (append 3, 17.2): hashes and counts only", f"written {datetime.now().astimezone().isoformat()}"]
    for f in ("data.txt", TVO, TV, TEO, TE, TW, "keyid2idx.json", "prepare_log.json", "data_config_dbe_kt22.json"):
        L.append(f"{sha256(s_dir / f)}  S/{f}")
    for f in (TV, "gt_info.json", STRICT, STRICT_KEYS):
        L.append(f"{sha256(g_dir / f)}  G/{f}")
    for p in sorted(man.rglob("*")):
        if p.is_file():
            L.append(f"{sha256(p)}  manifest/{p.relative_to(man)}")
    for p in sorted(list(checks_dir.glob("*.json")) + list(checks_dir.glob("*.txt"))):
        L.append(f"{sha256(p)}  checks/{p.name}")
    bak = Path(str(cfg) + ".bak_before_dbe")
    if bak.exists():
        L.append(f"{sha256(bak)}  pykt-toolkit/configs/data_config.json before the two S9 entries (its backup)")
    L.append(f"{sha256(cfg)}  pykt-toolkit/configs/data_config.json (after the two S9 entries)")
    gi = json.loads((g_dir / "gt_info.json").read_text())
    L.append(f"T = {gi['T']} ms = {datetime.fromtimestamp(gi['T'] / 1000, timezone.utc).isoformat()}")
    L.append("prepare_log.json (counts only):")
    L.append(json.dumps(json.loads((s_dir / "prepare_log.json").read_text()), indent=1, sort_keys=True))
    Path(out_txt).write_text("\n".join(L) + "\n")
    say("\n".join(L[:30])); say(f"... written {out_txt} sha256 {sha256(out_txt)}")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checks")
    for x in ("zip", "split", "s_dir", "g_dir", "manifest", "out"):
        c.add_argument(x)
    c.add_argument("--kit", required=True); c.add_argument("--private", required=True)
    c.add_argument("--split_sha256", default="fdff128c5b2bc82e2d43fbae49a5f72ab4f3e8d05ca74d901794367096c33280")
    s = sub.add_parser("sh78")
    for x in ("zip", "split", "pykt", "s_dir", "g_dir", "manifest", "work", "out"):
        s.add_argument(x)
    s.add_argument("--split_sha256", default="fdff128c5b2bc82e2d43fbae49a5f72ab4f3e8d05ca74d901794367096c33280")
    ho = sub.add_parser("heldout")
    for x in ("zip", "split", "pykt", "s_dir", "work", "out"):
        ho.add_argument(x)
    ho.add_argument("--split_sha256", default="fdff128c5b2bc82e2d43fbae49a5f72ab4f3e8d05ca74d901794367096c33280")
    xl = sub.add_parser("xlearner")
    for x in ("data_dir", "dataset", "out"):
        xl.add_argument(x)
    xl.add_argument("--pairs", type=int, default=200)
    av = sub.add_parser("avail")
    for x in ("zip", "s_dir", "g_dir", "manifest", "out"):
        av.add_argument(x)
    k = sub.add_parser("lock")
    for x in ("s_dir", "g_dir", "manifest", "checks_dir", "cfg", "out"):
        k.add_argument(x)
    a = ap.parse_args()
    say(f"dbe_kt22_check.py sha256 {sha256(__file__)}")
    if a.cmd == "lock":
        lock(a.s_dir, a.g_dir, a.manifest, a.checks_dir, a.cfg, a.out); return
    if a.cmd == "checks":
        r = run_checks(a.zip, a.split, a.s_dir, a.g_dir, a.manifest, a.kit, a.private, a.split_sha256)
    elif a.cmd == "sh78":
        r = sh78(a.zip, a.split, a.pykt, a.s_dir, a.g_dir, a.manifest, a.work, a.split_sha256)
    elif a.cmd == "xlearner":
        r = xlearner(a.data_dir, a.dataset, a.pairs)
        r = {"xlearner": r, "all_pass": r["all_pass"]}
    elif a.cmd == "avail":
        r = availability(a.zip, a.s_dir, a.g_dir, a.manifest)
    elif a.cmd == "heldout":
        r = heldout(a.zip, a.split, a.pykt, a.s_dir, a.work, a.split_sha256)
        r = {"heldout": r, "all_pass": r["all_pass"]}
    out = getattr(a, "out", None) or str(Path(a.work) / f"{a.cmd}.json")
    Path(out).write_text(json.dumps(r, indent=1, default=str))
    for k_, v in r.items():
        if isinstance(v, dict) and "result" in v:
            say(f"{v['result']}  {k_}  " + json.dumps({x: y for x, y in v.items() if x != "result"}))
    if a.cmd == "sh78":
        say(json.dumps({"identical": r["identical"], "folds": r["folds"]}))
    ok = r.get("all_pass", r.get("identical"))
    say(f"{'ALL PASS' if ok else 'NOT ALL PASS'}; details in {out} (sha256 {sha256(out)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
