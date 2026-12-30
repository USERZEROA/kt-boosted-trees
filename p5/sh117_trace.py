"""Offline provenance review. Use only a separate kit containing this study's authorised task metadata.
The copies check uses the original hashes and records. Edited source copies cannot establish that timing.

Append 5d (Paper 5): SH117, r16 and SH98 - trace every retuned fold-0 test export to the fit that won the
fold-0 validation selection, and the verifiable strict count Sv (append 5c section 2.2 A and B).

Only configuration and metadata are read: the "setting" field of tune_selection.json (its validation AUCs are parsed with
the file but never used or printed), file names, sizes, modification times and SHA-256 of the retuned prediction files,
work-queue task files (NAME / CMD lines) and Slurm accounting (job name, state, start, end, submit line). No prediction
array is parsed (prediction files are read as bytes for SHA-256 only). Work-queue files are read only if their name is a
task-file name (four digits and an underscore) and they are smaller than 64 KiB. The subcommand sv reads
p5x_x_strict.json after x_strict has run, checks that p5_ext.family reproduces x_strict's own robust list on the unchanged
items, and stops otherwise.

Checks per (benchmark, model), tree = probe, AKT, simpleKT (S3) and strict nominees (spec file from the fix-2 selector):
  c1 the configuration that the analysis reads (S3: the one with fold 1-4 files, as p5_ext.derive_selection) equals the
     validation winner recorded by the selector (tune_selection.json "setting"; strict: the spec);
  c2 the fold-0 validation and test files of that configuration exist;
  c3 the test file was written 0 .. MAX_GAP seconds after the validation file (one run writes both from the same retained
     state);
  c4 exactly one non-failed producer (work-queue task or Slurm job) wrote these two files; failed producers are listed and
     must not span the file times;
  c5 both modification times lie inside the producer's window (worker job for a queue task, the job for a CPU job) when known;
  c6 both are not later than the cut-off 2026-12-12 15:29:00 EST (S3 only; strict files are later by design);
  c7 with a manifest: the entry (id, benchmark, fold 0) of the manifest the analysis reads exists, points at this test
     file and has the same SHA-256 (ids "<model>:tuned" and "<model>:strict"; entries whose fold is not an integer are
     skipped); the map records manifest_bound, and sv refuses a map without it.
Untraceable S3 cells go into an SH107 eligibility table (id "<model>:tuned", fold 0); x_main's verifiable A3 uses it.

  python -I sh117_trace.py map  <kit> --selection <tune_selection.json> [--manifest m.json] [--strict-spec s.json]
                                --sacct-file f [--datasets a,b] --out <json> [--eligibility <json>]
  python -I sh117_trace.py copies <kit> --first-read "YYYY-MM-DD HH:MM:SS" --out <json>
  python -I sh117_trace.py sv --x-strict <p5x_x_strict.json> --map <map json> [--copies <copies json>] --out <json>
"""
import argparse
import datetime
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

DS8 = ["algebra2005", "assist2009", "assist2012", "assist2017", "bridge2algebra2006", "ednet", "nips_task34", "xes3g5m"]
BB = ["akt", "simplekt"]
MAX_GAP = 120
SLACK = 60
CUTOFF = "2026-12-12 15:29:00"
BOOL_FLAGS = {"--save_pred", "--audit", "--no_test", "--oof", "--fixture"}
QUEUE_STATES = ("done", "failed", "running", "todo", "submitted", "grace", "editing")
COPIES = {"p5/kt17_more_tune.py": "242f0b041e19f4f6ebbd5e5de11071a383c8ff231d0e4463f228938613538247",
          "p5/kt17_backoff_tune.py": "c55a2ba2da64757c2326badc00889e470bbfc1ec98379c74ee38a646bb2115f8",
          "p5/kt17_cokt_tune.py": "724e1a3a355f15d585cbf49944138517125a3b0f33bfb0a19215eec718c5e5ba",
          "p5/kt17_iekt_tune.py": "ddb140861d51788b64adcf48fff240304ffbd0e49310ca3379d1e642ea6b3f8b"}
COPY_OF = {"dkt": "p5/kt17_more_tune.py", "sakt": "p5/kt17_more_tune.py", "dtransformer": "p5/kt17_more_tune.py",
           "qdktb": "p5/kt17_backoff_tune.py", "cokt": "p5/kt17_cokt_tune.py", "iekt": "p5/kt17_iekt_tune.py"}


def ts(s):
    """Local (cluster, EST) wall time -> epoch seconds."""
    return datetime.datetime.strptime(s.replace("T", " "), "%Y-%m-%d %H:%M:%S").timestamp()


def meta(p):
    p = Path(p)
    if not p.exists():
        return None
    st = p.stat()
    return {"path": str(p), "size": st.st_size, "mtime": st.st_mtime, "ctime": st.st_ctime,
            "mtime_local": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- producers: queue tasks and Slurm jobs
def parse_opts(tokens):
    pos, opt, i = [], {}, 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--"):
            if "=" in t:
                k, v = t.split("=", 1); opt[k] = v
            elif t in BOOL_FLAGS or i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                opt[t] = True
            else:
                opt[t] = tokens[i + 1]; i += 1
        else:
            pos.append(t)
        i += 1
    return pos, opt


def kt17_outputs(cmd, ours):
    """Files a kt17_* harness run writes with --save_pred (kt17_tune.py L380-L383 and the same layout in its copies)."""
    tok = shlex.split(cmd)
    script = Path(tok[0]).name
    pos, opt = parse_opts(tok[1:])
    if not script.startswith("kt17_") or "--save_pred" not in opt:
        return []
    if script.startswith("kt17_cokt"):
        ds, fold, model, prior = pos[1], pos[2], "cokt", "none"
    else:
        ds, model, fold, prior = pos[1], pos[2], pos[3], opt.get("--prior", "ig")
    out = Path(opt.get("--out", "kt_results"))
    out = out if out.is_absolute() else (ours / out)
    stem = f"{ds}_{model}_{prior}{opt.get('--tag', '')}"
    return [str((out / "plugin_pred" / f"{stem}_{s}_fold{fold}.npy").resolve()) for s in ("valid", "test")]


def kt12b_outputs(submit, ours):
    """Files of a probe job submitted as `sbatch ... --export=...,FOLDS=k ours_cpu.sbatch kt12b_generic.py <data> <ds> --out
    <out> --tag <tag> ...` (the tree writes <out>/<ds>_question_<tag>_{valid,test}_fold<k>.npy)."""
    tok = shlex.split(submit)
    if "ours_cpu.sbatch" not in tok:
        return []
    exp = next((t.split("=", 1)[1] for t in tok if t.startswith("--export=")), "")
    folds = next((x.split("=", 1)[1] for x in exp.split(",") if x.startswith("FOLDS=")), None)
    rest = tok[tok.index("ours_cpu.sbatch") + 1:]
    if len(rest) == 1:
        rest = shlex.split(rest[0])
    if not rest or Path(rest[0]).name != "kt12b_generic.py" or folds is None:
        return []
    pos, opt = parse_opts(rest[1:])
    out = Path(opt.get("--out", "."))
    out = out if out.is_absolute() else (ours / out)
    tag = opt.get("--tag", "")
    return [str((out / f"{pos[1]}_question_{tag}_{s}_fold{k}.npy").resolve()) for k in folds.split(",") for s in ("valid", "test")]


def sacct_rows(text):
    rows = []
    for line in text.splitlines():
        f = line.split("|")
        if len(f) >= 5 and f[0].strip().isdigit():
            rows.append({"jobid": f[0].strip(), "name": f[1], "state": f[2].split()[0] if f[2] else "", "start": f[3],
                         "end": f[4], "submit": "|".join(f[5:]) if len(f) > 5 else ""})
    return rows


def window(row):
    try:
        return ts(row["start"]), ts(row["end"])
    except (ValueError, KeyError):
        return None


def producers(kit, sacct_text):
    """path -> list of producer records."""
    kit = Path(kit); ours = kit / "ours"; idx = {}
    rows = sacct_rows(sacct_text); byid = {r["jobid"]: r for r in rows}
    for st in QUEUE_STATES:
        d = kit / "wq" / st
        if not d.exists():
            continue
        for f in sorted(p for p in d.rglob("*") if p.is_file() and re.match(r"^\d{4}_", p.name) and p.stat().st_size < 65536):
            kv = dict(l.split("=", 1) for l in f.read_text(errors="replace").splitlines() if "=" in l)
            if "CMD" not in kv:
                continue
            outs = kt17_outputs(kv["CMD"], ours)
            if not outs:
                continue
            wid = f.name.rsplit("__", 1)[1] if "__" in f.name else None
            rec = {"source": f"wq:{f.relative_to(kit)}", "state": "failed" if st == "failed" else ("ok" if st == "done" else "pending"),
                   "window": window(byid[wid]) if wid in byid else None, "outputs": outs}
            for o in outs:
                idx.setdefault(o, []).append(rec)
    for r in rows:
        outs = kt12b_outputs(r["submit"], ours)
        if not outs:
            continue
        stt = "ok" if r["state"] == "COMPLETED" else ("pending" if r["state"] in ("PENDING", "RUNNING") else "failed")
        rec = {"source": f"slurm:{r['jobid']}:{r['name']}", "state": stt, "window": window(r), "outputs": outs}
        for o in outs:
            idx.setdefault(o, []).append(rec)
    return idx


# ---------------------------------------------------------------- the checks
def trace(valid, test, idx, analysis_test=None, manifest=None, mkey=None, kit=None, cutoff=True):
    """manifest: None (no manifest given) or {(id, ds, fold): entry}; with a manifest the entry mkey must exist and point at
    this test file with the same SHA-256 (c7)."""
    v, t = meta(valid), meta(test)
    c = {"c2_files_exist": v is not None and t is not None}
    if c["c2_files_exist"]:
        gap = t["mtime"] - v["mtime"]
        c["c3_gap_s"] = round(gap, 3); c["c3_gap_ok"] = 0 <= gap <= MAX_GAP
        pv = [p for p in idx.get(str(Path(valid).resolve()), [])]
        pt = [p for p in idx.get(str(Path(test).resolve()), [])]
        good = [p for p in pv if p["state"] != "failed" and p in pt]
        others = [p for p in pv + pt if p["state"] != "failed" and p not in good]
        failed = [p for p in pv + pt if p["state"] == "failed"]
        c["c4_producers"] = [p["source"] for p in good]
        c["c4_failed_listed"] = sorted({p["source"] for p in failed})
        span = lambda p: p["window"] and p["window"][0] - SLACK <= v["mtime"] and t["mtime"] <= p["window"][1] + SLACK
        c["c4_unique"] = len(good) == 1 and all(p["state"] == "ok" for p in good) and not others \
            and not any(span(p) for p in failed)
        if len(good) == 1 and good[0]["window"]:
            c["c5_in_window"] = bool(span(good[0]))
        else:
            c["c5_in_window"] = None if len(good) == 1 else False
        if cutoff:
            c["c6_before_cutoff"] = t["mtime"] <= ts(CUTOFF) and v["mtime"] <= ts(CUTOFF)
        if analysis_test is not None:
            c["c7_analysis_reads_this_file"] = Path(analysis_test).resolve() == Path(test).resolve()
        if manifest is not None:
            e = manifest.get(mkey)
            c["c7_manifest_entry"] = (e is not None and e.get("path") is not None
                                      and (Path(kit) / e["path"]).resolve() == Path(test).resolve()
                                      and e.get("sha256") == t["sha256"])
    ok = c["c2_files_exist"] and all(c.get(k) is not False for k in
                                     ("c3_gap_ok", "c4_unique", "c5_in_window", "c6_before_cutoff",
                                      "c7_analysis_reads_this_file", "c7_manifest_entry"))
    return ok, c, {"valid": v, "test": t}


def s3_paths(kit, ds, model, setting, fold):
    R = Path(kit) / "ours_results" / "p5"; d = f"{ds}_gt70"
    if model == "probe":
        D, C = setting
        return [str(R / "probe_tune" / f"{d}_question_p5tune_d{D}_c{C}_{s}_fold{fold}.npy") for s in ("valid", "test")]
    lr, do = setting
    return [str(R / "tune" / "plugin_pred" / f"{d}_{model}_none_p5tune_lr{lr}_do{do}_{s}_fold{fold}.npy") for s in ("valid", "test")]


def derived_setting(kit, ds, model):
    """As p5_ext.derive_selection: the configuration with test files for folds 1-4 (file names only)."""
    R = Path(kit) / "ours_results" / "p5"; d = f"{ds}_gt70"; cfg = set()
    if model == "probe":
        for p in sorted((R / "probe_tune").glob(f"{d}_question_p5tune_d*_c*_test_fold1.npy")):
            m = re.match(rf"{re.escape(d)}_question_p5tune_d(\d+)_c([0-9.]+)_test_fold1\.npy$", p.name)
            if m and all((R / "probe_tune" / f"{d}_question_p5tune_d{m[1]}_c{m[2]}_test_fold{k}.npy").exists() for k in (2, 3, 4)):
                cfg.add((m[1], m[2]))
    else:
        for p in sorted((R / "tune" / "plugin_pred").glob(f"{d}_{model}_none_p5tune_lr*_do*_test_fold1.npy")):
            m = re.match(rf"{re.escape(d)}_{model}_none_p5tune_lr([0-9.e-]+)_do(def|[0-9.]+)_test_fold1\.npy$", p.name)
            if m and all((R / "tune" / "plugin_pred" / f"{d}_{model}_none_p5tune_lr{m[1]}_do{m[2]}_test_fold{k}.npy").exists()
                         for k in (2, 3, 4)):
                cfg.add((m[1], m[2]))
    return sorted(cfg)


def run_map(kit, selection, manifest, strict_spec, sacct_text, datasets):
    sel_raw = json.load(open(selection))
    sel = {k: tuple(str(x) for x in v["setting"]) for k, v in sel_raw.items()}      # only the setting field is kept
    del sel_raw
    man = None
    if manifest:
        man = {}
        for e in json.load(open(manifest)).get("entries", []):
            f = e.get("fold")
            if isinstance(f, bool) or not isinstance(f, int):    # fold null or not an integer (aux entries): skipped
                continue
            man[(e.get("id"), e.get("ds"), f)] = e
    kit = str(Path(kit).resolve())
    idx = producers(kit, sacct_text)
    res, elig = {}, []
    for ds in datasets:
        for model in ["probe"] + BB:
            key = f"{ds}_gt70|{model}"
            rec = {"selected_setting": list(sel[key]) if key in sel else None, "derived_setting": derived_setting(kit, ds, model)}
            c1 = key in sel and rec["derived_setting"] == [sel[key]]
            if c1:
                v, t = s3_paths(kit, ds, model, sel[key], 0)
                mid = f"{model}:tuned"
                ok, checks, files = trace(v, t, idx, manifest=man, mkey=(mid, ds, 0), kit=kit)
            else:
                ok, checks, files = False, {}, {}
            checks = {"c1_selection_matches_analysis": c1, **checks}
            rec.update(traceable=bool(ok), checks=checks, files=files)
            res[f"{ds}|{model}"] = rec
            if not ok:
                elig.append({"id": f"{model}:tuned", "ds": ds, "fold": 0, "eligible": False,
                             "reason": "SH117: fold-0 test export not traced to the validation-selected fit: "
                                       + ",".join(k for k, x in checks.items() if x is False)})
    for s in (json.load(open(strict_spec)) if strict_spec else []):
        v, t = s["valid_fold0"], s["test_fold0"]
        ok, checks, files = trace(v, t, idx, analysis_test=s.get("analysis_test_fold0"), manifest=man,
                                  mkey=(f"{s['model']}:strict", s["ds"], 0), kit=kit, cutoff=False)
        c1 = Path(t).name == Path(v).name.replace("_valid_fold0", "_test_fold0")
        checks = {"c1_pair_of_selected_fit": c1, **checks}
        res[f"{s['ds']}|{s['model']}:strict"] = {"selected_setting": s.get("setting"), "traceable": bool(ok and c1),
                                                  "checks": checks, "files": files}
    body = {"version": None, "cells": elig}
    body["version"] = hashlib.sha256(json.dumps(elig, sort_keys=True).encode()).hexdigest()
    return {"cells": res, "eligibility": body, "max_gap_s": MAX_GAP, "cutoff": CUTOFF, "manifest_bound": man is not None,
            "manifest": str(manifest) if manifest else None,
            "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None}


# ---------------------------------------------------------------- SH98
def run_copies(kit, first_read, expected=None):
    kit = Path(kit); out = {"copies": {}, "first_read": first_read}
    for rel, want in (expected or COPIES).items():
        m = meta(kit / rel)
        out["copies"][rel] = {"sha256": m["sha256"] if m else None, "matches_5c": bool(m and m["sha256"] == want)}
    stamps = sorted((kit / "p5" / "prereg").glob("prereg_paper5_append5c_*.md"))
    st = min((p.stat().st_mtime for p in stamps), default=None)
    out["stamp"] = [str(p.relative_to(kit)) for p in stamps]
    out["stamped_before_first_read"] = st is not None and st < ts(first_read)
    on_time = out["stamped_before_first_read"] and all(c["matches_5c"] for c in out["copies"].values())
    out["late_models"] = [] if on_time else sorted(COPY_OF)        # SH98: a late or altered copy affects every nominee
    return out


# ---------------------------------------------------------------- Sv
def run_sv(xs, mp, cp, family):
    """Verifiable strict count: affected benchmarks are missing (p = 1, lead 0); Holm and median recomputed by p5_ext.family."""
    if not mp.get("manifest_bound"):
        raise SystemExit("sv needs a map run with the manifest the analysis read (--manifest); nothing computed")
    cells = mp["cells"]; late = set(cp["late_models"]) if cp else set()
    out = {}
    for lab, blk in xs["strict"].items():
        signed = blk.get("family", {}).get("robust_fixed")
        own = family({ds: dict(r["item"]) for ds, r in blk["benchmarks"].items()}, n_total=8, label=f"check {lab}")["robust_fixed"]
        if signed is None or sorted(own) != sorted(signed):
            raise SystemExit(f"sv self-check failed for {lab}: recomputed {sorted(own)} != x_strict {signed}; nothing computed")
        items, leads, affected = {}, [], {}
        for ds, r in blk["benchmarks"].items():
            why = []
            if not cells.get(f"{ds}|probe", {}).get("traceable", False):
                why.append("probe:tuned")
            for f in r.get("finalists", []):
                if f in BB:
                    if not cells.get(f"{ds}|{f}", {}).get("traceable", False):
                        why.append(f"{f}:tuned")
                elif f != "bestlrplus":
                    if not cells.get(f"{ds}|{f}:strict", {}).get("traceable", False):
                        why.append(f"{f}:strict")
                    if f in late:
                        why.append(f"{f}: copy stamped late (SH98)")
            it = dict(r["item"])
            if why:
                it["complete"] = False; affected[ds] = why
            items[ds] = it
            leads.append(r["lead"] if it["complete"] and r.get("complete", True) and r.get("lead") is not None else 0.0)
        fam = family(items, n_total=8, label=f"Sv {lab}")
        leads.sort(); n = len(leads)
        med = (leads[n // 2] if n % 2 else 0.5 * (leads[n // 2 - 1] + leads[n // 2])) if n else None
        out[lab] = {"robust_fixed": fam["robust_fixed"], "n_robust_fixed": fam["n_robust_fixed"], "median_lead": med,
                    "affected": affected, "family": fam}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["map", "copies", "sv"])
    ap.add_argument("kit", nargs="?")
    ap.add_argument("--selection"); ap.add_argument("--manifest"); ap.add_argument("--strict-spec", dest="strict_spec")
    ap.add_argument("--sacct-file", dest="sacct_file"); ap.add_argument("--datasets")
    ap.add_argument("--first-read", dest="first_read"); ap.add_argument("--x-strict", dest="x_strict")
    ap.add_argument("--map", dest="map_json"); ap.add_argument("--copies", dest="copies_json")
    ap.add_argument("--out", required=True); ap.add_argument("--eligibility")
    a = ap.parse_args(argv)
    meta_ = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "time": datetime.datetime.now().isoformat(timespec="seconds")}
    if a.cmd == "map":
        if a.sacct_file:
            text = Path(a.sacct_file).read_text()
        else:
            ap.error("map requires --sacct-file with archived metadata")
        ds = a.datasets.split(",") if a.datasets else DS8
        res = run_map(a.kit, a.selection, a.manifest, a.strict_spec, text, ds)
        res["_meta"] = meta_
        json.dump(res, open(a.out, "w"), indent=1)
        if a.eligibility:
            json.dump(res["eligibility"], open(a.eligibility, "w"), indent=1)
        n = len(res["cells"]); k = sum(1 for r in res["cells"].values() if r["traceable"])
        print(f"{k}/{n} cells traceable; {len(res['eligibility']['cells'])} eligibility entries")
    elif a.cmd == "copies":
        res = run_copies(a.kit, a.first_read); res["_meta"] = meta_
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"copies on time: {not res['late_models']}")
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import p5_ext  # noqa: E402  the registered Holm family of append 5 (p5_ext.py d63768af...)
        res = run_sv(json.load(open(a.x_strict)), json.load(open(a.map_json)),
                     json.load(open(a.copies_json)) if a.copies_json else None, p5_ext.family)
        res["_meta"] = meta_
        json.dump(p5_ext.clean(res), open(a.out, "w"), indent=1)
        print("Sv: " + ", ".join(f"{k} {v['n_robust_fixed']}" for k, v in res.items() if not k.startswith("_")))


if __name__ == "__main__":
    main()
