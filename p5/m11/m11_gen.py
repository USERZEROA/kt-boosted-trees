#!/usr/bin/env python3
"""M11 seed supplement | read this first. For reading only.

The one-time statistic has already been computed. No scheduler, training,
analysis or replay entry point is provided here. Retain the original S4
and SH29 families alongside the supplement. The eligibility rule preceded
nomination. The coverage audit following the original read is post hoc.
The same test learners determined the nominations and enter the comparisons.

Follow the sources in order
  1. p5/dispatch_top2.py selects two opponents per dataset in all_cells (A)
     and deep_only (B). Review projected_cells below for the union trigger.
     Existing CoKT seed files refer to the original G-arm prediction names.
     CoKT used ours/kt17_cokt.py with causal peers. IEKT used p5/kt17_iekt.py
     with prior none, 200 epochs and test prediction export. Both used the
     same gt70 folds, seed tags _p5_s1 and _p5_s2, and separate output roots.
     Historical training required external pyKT and authorized benchmark
     data. No training commands or task files are generated here.
  2. supp_extra.py checks the archived binding and enumerates CoKT paths.
     bind.py shows the post hoc join against unchanged default-path inputs.
     Do not supply those extra paths to the original cutoff checker.
  3. Trace the completed calculation in p5/p5_ext.py, function an_x_seeds,
     and p5/p5_compare.py, function an_s4. Only A defines this comparison.
     The archived job used the joined manifest, q=70 and B=2000, after
     signature and exclusive-entry checks. The original analysis must never
     be rerun. The two-level SH66 entries are placeholders.
  4. render.py and layout.py describe table reconstruction from authorized
     historical summaries, read inventories and input metadata. That stage
     is separate from the one-time calculation.

This excerpt projects the expected cell identities from the bound dispatch
bytes, original seed-zero manifest and archived list of G-arm file names.
It never reads predictions or emits tasks. The projection cannot replace
a signed historical task or certify eligibility by itself.
"""
import hashlib
import json
from fnmatch import fnmatchcase

DISPATCH_SHA = "34ac9075d96f2d9d80d09fa055255c68bcd9539efc8d3c065518327d70a47a60"

def projected_cells(dispatch_bytes, man, g_arm_names):
    if hashlib.sha256(dispatch_bytes).hexdigest() != DISPATCH_SHA:
        raise ValueError("dispatcher record changed")
    disp = json.loads(dispatch_bytes)
    seed0 = {(e["id"], e["ds"], e["fold"]): e for e in man["entries"]}
    pairs = [p for p in disp["pairs"] if p["model"] in ("iekt", "cokt")]
    names = tuple(g_arm_names)
    for p in pairs:
        ds, model = p["benchmark"], p["model"]
        if model == "cokt":
            pattern = f"{ds}_gt70_cokt_none_s[12]_test_fold*.npy"
            if any(fnmatchcase(n, pattern) for n in names):
                continue
        for k in range(5):
            s0 = seed0[(model, ds, k)]
            for s in (1, 2):
                if model == "iekt":
                    outp = f"ours_results/p5/iekt_seeds/plugin_pred/{ds}_gt70_iekt_none_p5_s{s}_test_fold{k}.npy"
                else:
                    outp = f"ours_results/p5/cokt_seeds/plugin_pred/{ds}_gt70_cokt_none_p5_s{s}_test_fold{k}.npy"
                yield {"model": model, "benchmark": ds, "fold": k, "seed": s,
                       "panels": p["versions"], "dispatch_sha256": DISPATCH_SHA,
                       "seed0_path": s0["path"], "seed0_sha256": s0["sha256"],
                       "expected_output": outp}
