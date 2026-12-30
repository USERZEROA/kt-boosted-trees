#!/usr/bin/env python3
"""Post hoc illustration, single opponent only. Supply a private JSON object mapping each benchmark name
to its three rounded numbers [lead, lower, upper] and pass each reference effect as a separate number
in AUC points. The three source summaries and these numeric inputs are not bundled.

Paper 5, exploratory post hoc explanation (2026-12-15): collects, from registered outputs that were already read for the
manuscript, the per-benchmark fields used by the explanation section: the KC-restricted tree's lead over its strongest
opponent and its pass flag (p5x_x_kc.json), full minus KC-restricted (fixed-fit), the strict-tuning lead on each benchmark
(p5x_x_strict.json), and the incomplete list of the registered seed analysis (p5_s4.json). Leads and differences only;
no AUC level is copied. Also derives, for DBE-KT22 and the eight benchmarks, the standard error implied by the fixed-fit
simultaneous band (two-sided Bonferroni over 11 opponents, z = Phi^-1(1 - 0.05/22)) and the smallest lead that the
one-sided 0.05 test against one opponent would detect with 80% power (normal approximation). Pure arithmetic on
reported numbers.
Usage: python -I p5/explain/p5_explain_extract.py <private kit root> <out.json> <bands.json> <effect> [<effect> ...]
"""
import hashlib, json, sys
from pathlib import Path
from statistics import NormalDist

K = Path(sys.argv[1]); OUT = Path(sys.argv[2]); R = K / "ours_results" / "p5"
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


ins = {"x_kc": R / "analysis_ext/p5x_x_kc.json", "x_strict": R / "analysis_ext/p5x_x_strict.json",
       "s4": R / "analysis/p5_s4.json"}
J = {k: json.load(open(v)) for k, v in ins.items()}
out = {"script": "p5/explain/p5_explain_extract.py", "script_sha256": sha(__file__), "status": "exploratory, post hoc",
       "inputs_sha256": {k: sha(v) for k, v in ins.items()}, "kc": {}, "strict": {}, "s4_incomplete": None, "precision": {}}
fam = J["x_kc"]["kc_iut"]["family"]["versions"]
for ds in DS:
    b = J["x_kc"]["kc_iut"]["benchmarks"][ds]; f = J["x_kc"]["full_minus_kc"]["benchmarks"][ds]["fixed"]
    out["kc"][ds] = {"strongest": b["strongest"], "lead": b["lead"],
                     "band": [b["lead_band_simultaneous"]["lower"]["unfav"], b["lead_band_simultaneous"]["upper"]["unfav"]],
                     "pass_fixed_drop": ds in fam["fixed_drop"]["pass"], "pass_fixed_unfav": ds in fam["fixed_unfav"]["pass"],
                     "p_holm_fixed_unfav": fam["fixed_unfav"]["p_holm"][ds],
                     "full_minus_kc_D": f["D"], "full_minus_kc_ci": f["ci"]}
st = J["x_strict"]["strict"]["all_cells"]
for ds in DS:
    b = st.get("benchmarks", {}).get(ds, {})
    out["strict"][ds] = {"strongest": b.get("strongest"), "lead": b.get("lead")}
s4 = J["s4"].get("all_cells", {}).get("family", {})
out["s4_incomplete"] = s4.get("incomplete"); out["s4_n_wins"] = s4.get("n_wins")
# precision from simultaneous bands (fixed-fit, two-sided Bonferroni over 11 opponents; manuscript tab:peropp-band and S9)
z_band = NormalDist().inv_cdf(1 - 0.05 / 22); z_a = NormalDist().inv_cdf(0.95); z_b = NormalDist().inv_cdf(0.80)
with Path(sys.argv[3]).open(encoding="utf-8") as stream:
    bands = json.load(stream)
effects = [float(value) for value in sys.argv[4:]]
if not effects or not bands:
    raise SystemExit("Supply the private rounded bands and reference effects")
out["inputs_sha256"]["rounded_bands"] = sha(sys.argv[3])
out["reference_effects"] = effects
for name, (lead, lo, hi) in bands.items():
    se = (hi - lo) / (2 * z_band)
    out["precision"][name] = {"lead": lead, "band": [lo, hi], "band_width": hi - lo, "se_implied": se,
                              "mde80_one_sided_0.05": (z_a + z_b) * se,
                              **{f"power_at_lead_{effect}": 1 - NormalDist().cdf(z_a - effect / se)
                                 for effect in effects}}
out["precision_note"] = ("se_implied = band width / (2 z), z = Phi^-1(1 - 0.05/22) = %.3f; band = the manuscript's rounded values; "
                         "normal approximation, single opponent (the IUT also needs the other ten)" % z_band)
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
print("written", OUT, sha(OUT))
