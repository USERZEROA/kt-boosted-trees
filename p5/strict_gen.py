"""Strict retuning, read-only selection and specification stages of the study.
No queue construction, submission or live accounting. Use a separate private study-only kit.
select <kit> --dispatch <file> --c0 <file> --c0-sha256 <digest> --out <selection>
spec <kit> --selection <selection> --spec <file> --extra <file>
The caller supplies the recorded C0 digest. Missing or mismatched credentials stop selection.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Original SH117 SHA-256 0fee5fa8c67a7a1b136266fc92beb82c30d4e488c59ad07293dcab4fe95dddb1
SH117_SHA256 = "9a9bc50c74dcdbb50a3f08d6d47bb9e91c28549d98fbff29743925b23c3ac504"
if hashlib.sha256((HERE / "sh117_trace.py").read_bytes()).hexdigest() != SH117_SHA256:
    raise SystemExit("p5/sh117_trace.py does not match the de-identified companion; nothing is done")
import sh117_trace as T  # noqa: E402

LR_GRID = [1e-4, 3e-4, 1e-3]
DO_GRID = ["def", "0.25", "0.4"]
DEFAULT_LR = {"dkt": 1e-3, "sakt": 1e-3, "dtransformer": 1e-3, "qdktb": 1e-3, "cokt": 1e-3, "iekt": 1e-3, "sparsekt": 1e-4,
              "qdkt": 1e-3}

def fmt(x):
    """Learning rate as written in S3 file names (0.0001, 0.0003, 0.001)."""
    return ("%.10f" % x).rstrip("0").rstrip(".")


def do_grid(model):
    return ["def"] if model == "qdkt" else list(DO_GRID)


def lr_grid(model):
    g = list(LR_GRID); d = DEFAULT_LR[model]
    if all(abs(math.log10(d) - math.log10(x)) > 1e-9 for x in g):
        i = min(range(len(g)), key=lambda j: abs(math.log10(g[j]) - math.log10(d)))
        g[i] = d
    return sorted(g)


def pairs_of(dispatch):
    return [(p["benchmark"], p["model"]) for p in json.load(open(dispatch))["pairs"]]


def strict_path(kit, ds, model, lr, do, split, fold):
    prior = "none"
    stem = f"{ds}_gt70_cokt_none" if model == "cokt" else f"{ds}_gt70_{model}_{prior}"
    return Path(kit).resolve() / "ours_results" / "p5" / "strict_tune" / "plugin_pred" / \
        f"{stem}_p5strict_lr{fmt(lr)}_do{do}_{split}_fold{fold}.npy"


def c0_gate(c0, c0_sha):
    """Per-benchmark C0 qualification; raises (nothing read) when the credential does not hold."""
    p = Path(c0) if c0 else None
    if p is None or not p.is_file():
        raise SystemExit("C0 credential missing (c0_all.json): no validation input is read")
    if hashlib.sha256(p.read_bytes()).hexdigest() != c0_sha:
        raise SystemExit("C0 credential does not match the recorded SHA-256: no validation input is read")
    js = json.loads(p.read_text()); ok = {}
    for c in js.get("cells", []):
        ks = c.get("kinds", {}).values()
        value_only = bool(ks) and all("missing" not in r and r.get("keys_labels_equal") for r in ks) and c.get("on_reference_node")
        ok.setdefault(c["benchmark"], []).append(bool(c.get("pass")) or bool(value_only))
    return {ds: len(v) == 5 and all(v) for ds, v in ok.items()}


READS = []


def load(path):
    import numpy as np
    READS.append(str(path))
    return np.load(path)


def rank_auc(p, y):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = float((y > 0.5).sum()); n0 = float(len(y) - n1)
    return (r[y > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 > 0 and n0 > 0 else float("nan")


def run_select(kit, pairs, c0, c0_sha):
    import numpy as np
    qual = c0_gate(c0, c0_sha); out = {}
    fail_idx = T.producers(kit, "")                        # queue task files only (no sacct needed)
    for ds, model in pairs:
        rec = {"c0_qualifies": bool(qual.get(ds, False))}
        if not rec["c0_qualifies"]:
            rec["selected"] = None; rec["why"] = "no qualifying C0 for this benchmark"
            out[f"{ds}|{model}"] = rec; continue
        cands = [(lr, do) for lr in lr_grid(model) for do in do_grid(model)]
        paths = [strict_path(kit, ds, model, lr, do, "valid", 0) for lr, do in cands]
        recs = {str(p): fail_idx.get(p.resolve().as_posix(), []) for p in paths}
        failed = [k for k, rs in recs.items() if any(r["state"] == "failed" for r in rs)
                  and not any(r["state"] == "ok" for r in rs)]
        if failed:                                         # any finally failed candidate: the cell is not selected
            rec["selected"] = None; rec["why"] = f"{len(failed)} fold-0 candidate run(s) finally failed"
            out[f"{ds}|{model}"] = rec; continue
        if not all(p.is_file() for p in paths):
            rec["selected"] = None; rec["why"] = f"{sum(not p.is_file() for p in paths)} of {len(paths)} fold-0 validation files missing"
            out[f"{ds}|{model}"] = rec; continue
        arrs = [load(p) for p in paths]
        a0 = arrs[0]
        same = all(a.shape == a0.shape and np.array_equal(a[0], a0[0]) and np.array_equal(a[1], a0[1])
                   and np.array_equal(a[3], a0[3]) for a in arrs)
        if not same:
            rec["selected"] = None; rec["why"] = "candidates differ in keys or labels"; out[f"{ds}|{model}"] = rec; continue
        aucs = [rank_auc(a[2], a[3]) for a in arrs]
        key = lambda i: (-aucs[i], cands[i][0], cands[i][1] != "def", 0.0 if cands[i][1] == "def" else float(cands[i][1]))
        n = len(cands); order = sorted(range(n), key=key); w = order[0]
        rec.update(selected=[fmt(cands[w][0]), cands[w][1]], n_candidates=n,
                   exact_tie_at_top=sum(1 for i in range(n) if aucs[i] == aucs[w]) > 1,
                   valid_files_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
        out[f"{ds}|{model}"] = rec
    probe_reads = [r for r in READS if "_question_" in Path(r).name]
    return {"pairs": out, "n_validation_files_read": len(READS), "n_probe_inputs_read": len(probe_reads)}


def run_spec(kit, sel):
    spec, extra = [], []
    for key, rec in sel["pairs"].items():
        if not rec.get("selected"):
            continue
        ds, model = key.split("|"); lr, do = float(rec["selected"][0]), rec["selected"][1]
        v0, t0 = strict_path(kit, ds, model, lr, do, "valid", 0), strict_path(kit, ds, model, lr, do, "test", 0)
        spec.append({"ds": ds, "model": model, "setting": rec["selected"], "valid_fold0": str(v0), "test_fold0": str(t0),
                     "analysis_test_fold0": str(t0)})
        for k in range(5):
            p = strict_path(kit, ds, model, lr, do, "test", k)
            if p.is_file():
                extra.append({"id": f"{model}:strict", "ds": ds, "fold": k, "path": str(p.relative_to(Path(kit).resolve())),
                              "kind": "pred"})
    return spec, extra


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "spec"]); ap.add_argument("kit")
    ap.add_argument("--dispatch"); ap.add_argument("--c0")
    ap.add_argument("--c0-sha256", dest="c0_sha"); ap.add_argument("--selection"); ap.add_argument("--out")
    ap.add_argument("--spec"); ap.add_argument("--extra")
    a = ap.parse_args(argv)
    meta = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "time": datetime.datetime.now().isoformat(timespec="seconds")}
    if a.cmd == "select":
        res = run_select(a.kit, pairs_of(a.dispatch), a.c0, a.c0_sha); res["_meta"] = meta
        json.dump(res, open(a.out, "w"), indent=1)
        n = sum(1 for v in res["pairs"].values() if v.get("selected"))
        print(f"{n}/{len(res['pairs'])} pairs selected; {res['n_validation_files_read']} validation files read")
    else:
        spec, extra = run_spec(a.kit, json.load(open(a.selection)))
        json.dump(spec, open(a.spec, "w"), indent=1); json.dump(extra, open(a.extra, "w"), indent=1)
        print(f"spec: {len(spec)} pairs; manifest extra: {len(extra)} files")


if __name__ == "__main__":
    main()
