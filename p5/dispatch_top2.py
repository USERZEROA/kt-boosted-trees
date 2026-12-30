"""Nomination reads default test rankings from a private main analysis. Validation selection is a separate stage.

Paper 5 append 4, section 2.12a (fix 2, strict tuning): which (benchmark, model) pairs need real tuning.

Run once, after step 5 (decide) of append 4 section 1.3. Reads only the fields "strongest" and "second" of every
benchmark in the versions all_cells (A) and deep_only (B) of p5_main.json. p5_compare.py set them from the unrounded
seed-0 five-fold means over the complete opponents, ties in the registered order of section 3.2 (sorted() and max() keep
the opponent order). No AUC or other number is read or printed. A model is listed when it is among the two strongest of
a benchmark in A or B and is not AKT, simpleKT or Best-LR+ (these have their own tuned versions, S3).
Output (--out, JSON): the pairs in benchmark order, each with the versions in which it is a finalist; the input file
(size, mtime, SHA-256) and this script's SHA-256. With --log, one credential line is appended to that file (append 4,
section 1.4): time, script SHA-256, Slurm job and host, input SHA-256 and mtime, output SHA-256, number of pairs.
python -I dispatch_top2.py <p5_main.json> --out <json> [--log <kit>/p5/analysis_log.txt]
"""
import argparse
import datetime
import hashlib
import json
import os
import socket
from pathlib import Path

DS8 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
OPP = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "bestlrplus", "iekt"]
EXEMPT = {"akt", "simplekt", "bestlrplus"}
VERSIONS = ("all_cells", "deep_only")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("main_json"); ap.add_argument("--out", required=True); ap.add_argument("--log", default="")
    a = ap.parse_args()
    src = Path(a.main_json); js = json.load(open(src))
    found = {}
    for ver in VERSIONS:
        bm = js[ver]["benchmarks"]
        for ds in DS8:
            if ds not in bm:
                continue
            for m in (bm[ds].get("strongest"), bm[ds].get("second")):
                if m is None:
                    continue
                if m not in OPP:
                    raise SystemExit(f"unknown model name {m!r} in {ver}/{ds}")
                if m not in EXEMPT:
                    found.setdefault((ds, m), []).append(ver)
    pairs = [{"benchmark": ds, "model": m, "versions": found[(ds, m)]}
             for ds in DS8 for m in OPP if (ds, m) in found]
    st = src.stat()
    out = {"script": "p5/dispatch_top2.py", "script_sha256": sha(__file__),
           "input": {"file": str(src.resolve()), "size": st.st_size, "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(), "sha256": sha(src)},
           "exempt": sorted(EXEMPT), "pairs": pairs, "n_pairs": len(pairs)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for p in pairs:
        print(f"tune: {p['benchmark']} {p['model']} ({'+'.join(p['versions'])})")
    print(f"{len(pairs)} (benchmark, model) pairs need real tuning; list in {a.out}")
    if a.log:
        line = (f"{datetime.datetime.now().isoformat(timespec='seconds')} dispatch_top2.py sha256={out['script_sha256']} "
                f"job={os.environ.get('SLURM_JOB_ID', '-')} host={socket.gethostname()} input={src.resolve()} "
                f"input_sha256={out['input']['sha256']} input_mtime={out['input']['mtime']} output={Path(a.out).resolve()} "
                f"output_sha256={sha(a.out)} pairs={len(pairs)}\n")
        with open(a.log, "a") as fh:
            fh.write(line)


if __name__ == "__main__":
    main()
