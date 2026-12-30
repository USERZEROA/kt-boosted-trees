"""Offline CPU test. From the source root run python -I -B p5/tests_5c/test_claims_5c.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic fixtures for p5/claims_5c.py (append 5c). No real data, no model output.
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ != "__main__" or len(sys.argv) != 1:
    raise SystemExit("Run the offline test as a script without arguments")
_test_space = TemporaryDirectory(prefix="kt-check-")
W = Path(_test_space.name).resolve()
sys.dont_write_bytecode = True
os.environ.update(NUMBA_CACHE_DIR=str(W / "cache"), CUDA_VISIBLE_DEVICES="", XGB_DEVICE="cpu",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
for _option in ("FREEZE_BEFORE", "KT_KINDS", "DROP", "KEEP_ONLY", "TS_SHIFT", "NO_IDORDER", "NO_TS", "TCUT",
                "ASOF_BLOCKS", "ASOF_MODE", "ASOF_SEED", "INSAMPLE", "LEARNER", "FOLDS", "QM_TRAIN_ONLY",
                "QTE_KC_BACKOFF", "P5_KC_FIRST", "P5_KC_UNKNOWN", "P5_MERGE_R", "P5_CONST", "P5_NEUTRAL7"):
    os.environ.pop(_option, None)

import json
import subprocess
from itertools import product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import claims_5c as C  # noqa: E402

R = []


def check(name, cond, info=""):
    R.append((name, bool(cond), info)); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))


def raises(f, *a):
    try:
        f(*a)
    except (ValueError, SystemExit):
        return True
    return False


B8 = [f"b{i}" for i in range(1, 9)]
# 1-7: title branches (r16)
t = C.select_title("A", 5, 4, 5, 0, False, False)
check("T1 A D5 U5 J0 -> separate", t["mode"] == "separate" and "in Default and in Retuned Comparisons" in t["title"]
      and t["passes_sentence"] is None, t["title"])
t = C.select_title("A", 5, 4, 0, 0, False, False)
check("T2 A D5 U0 J0 -> evaluation title, abstract names the default comparison",
      t["mode"] == "neutral" and "Outperform" not in t["title"] and "Retuned" not in t["title"]
      and t["passes_sentence"].startswith("The default comparison reached") and "did not (0 of 8" in t["passes_sentence"], t["title"])
t = C.select_title("A", 0, 0, 5, 0, False, True)
check("T3 A D0 U5 J0 -> evaluation title, names the fixed panel, no S9 suffix",
      t["mode"] == "neutral" and t["passes_sentence"].startswith("The fixed-panel comparison") and "External" not in t["title"])
t = C.select_title("A", 4, 4, 4, 0, False, False)
check("T4 A D4 U4 -> evaluation title, neither", t["mode"] == "neutral" and t["passes_sentence"].startswith("Neither"))
t = C.select_title("B", 2, 4, 0, 0, False, False)
check("T5 B DB4 U0 -> B evaluation title", t["title_key"].startswith("B.neutral") and "Ten Deep" in t["title"]
      and "against the ten deep models" in t["passes_sentence"])
t = C.select_title("A", 5, 4, 5, 5, False, False)
check("T6 A J5 -> joint, Five of Eight", t["mode"] == "joint" and "on Five of Eight Benchmarks" in t["title"])
check("T7 J >= 5 with D < 5 stops", raises(C.select_title, "A", 4, 4, 5, 5, False, False))
t = C.select_title("A", 8, 8, 8, 8, False, True)
check("T8 J8 with S9 confirmed -> All Eight + default-configuration replication suffix",
      "on All Eight Benchmarks" in t["title"] and t["title"].endswith(C.H_S9) and "Held-Out" not in t["title"])
t = C.select_title("A", 5, 4, 5, 0, False, True)
check("T9 separate with S9 -> suffix", t["title"].endswith(C.H_S9))
check("T10 tier C -> no title", C.select_title("C", 0, 0, 0, 0, True, True)["title"] is None)
check("T11 no title says 'Published' or 'Held-Out'", all("Published" not in v and "Held-Out" not in v for v in C.TITLES.values()))

# 12-14: feature-led title (r16; registration 5.3)
claims = {"tier": "A", "s9": "untested", "slots": {
    "D": {"value": 5, "benchmarks": B8[:5]}, "DB": {"value": 5, "benchmarks": B8[:5]},
    "U": {"value": 5, "benchmarks": B8[:5]}, "J": {"value": 5, "benchmarks": B8[:5]},
    "A2": {"value": 5}, "A2r": {"value": 4}, "Xn": {"value": 3}, "Xk": {"value": None}}}


def xn1(signed, fixed):
    return {"sec53_title_rule": {"plug_in_title_allowed": signed >= 4 and fixed >= 4, "signed_branch_wins": signed,
                                 "fixed_version_passes": fixed},
            "sec53_branch_combined": {"family": {"n_robust_fixed": fixed}},
            "sec53_signed_branch": {"akt": signed, "simplekt": signed - 1}}


r1 = C.build(claims, xn1(4, 3)); r2 = C.build(claims, xn1(4, 4))  # claims S9 untested, no flag file
check("F1 signed 4, fixed 3 -> tree-led", r1["lead"] == "tree" and "opening" not in r1)
check("F2 signed 4, fixed 4 -> feature-led title and opening", r2["lead"] == "feature"
      and r2["title"].startswith("Population Transition Statistics as Features") and "opening" in r2)
same = all(r1[k] == r2[k] for k in ("joint_sentence", "mechanism_sentence", "parity_sentence", "mode"))
check("F3 feature-led keeps the tree counts and sentences; same joint count in the title", same
      and "on Five of Eight Benchmarks" in r2["title"])
op = r2["opening"]
plug = op.split(". ")[2]
check("F4 opening: no 'seven', the plug-in sentence claims nothing about eleven opponents",
      "seven" not in op.lower() and "eleven" not in plug and "against the tree on 4 of 8" in op, plug)
cB = dict(claims, tier="B")
check("F5 tier B ignores the gate", C.build(cB, xn1(4, 4))["lead"] == "tree")

# 15-16: joint sentence (r15 SH123)
s = C.joint_sentence("A", B8[:5], B8[3:], 0)
check("J1 lists 1-5 and 4-8, joint 0 -> joint conclusion + intersection b4, b5",
      s.startswith("No benchmark passed the joint test") and "2 benchmarks (b4, b5) passed each comparison separately" in s, s)
check("J2 joint > 0 keeps the signed sentence", C.joint_sentence("A", B8, B8, 3).startswith("On 3 of 8 benchmarks it passed both"))
check("J3 disjoint lists, joint 0", C.joint_sentence("B", B8[:4], B8[4:], 0).endswith("against the deep models."))

# 17-19: tier-B mechanism sentence (r14 SH116)
m = C.mechanism_sentence("B", 5, 3)
check("M1 B, registered 3, fixed 5 -> 'on 3 of 8 ... fewer than four (5 of 8 fixed)'",
      "on 3 of 8 benchmarks under the registered test, fewer than the pre-specified four (5 of 8" in m, m)
check("M2 B, registered 5, fixed 3 -> no failure sentence", "fewer" not in C.mechanism_sentence("B", 3, 5))
check("M3 tier A never writes the failure sentence", "fewer" not in C.mechanism_sentence("A", 5, 3))

# 20: knowledge-component sentence (r12 fix 30)
p = C.parity_sentence(3, None)
check("K1 no parity claim; untested shown", "as the opponents do" not in p and p.endswith("this was not tested.") and "it did so on 3 of 8" in p, p)

# 21-27: S9 sentences (fix 34, fix 37, check 2, SH119, fix 30, check 1)
base = {"timing_evidenced": True, "isolation_proven": True, "panel_complete": True, "behind_robust": True, "kc": "passes",
        "reason": "threshold"}
s = C.s9_sentences(dict(base, outcome="preresponse"))
check("S1 confirmation: local refit and default configurations stated, 95% interval label",
      "refitted in their default configurations" in s[0] and "95% simultaneous interval {CI9}" in s[1]
      and "start time and transaction ID" in s[1])
s = C.s9_sentences(dict(base, outcome="not_confirmed", isolation_proven=False, reason="eligibility"))
check("S2 no isolation evidence -> batch cohort, descriptive range, reason eligibility", "descriptive resampling range {CI9}"
      in s[1] and "95%" not in s[1] and "conditions for an independent confirmation" in s[1])
check("S2b reason threshold with isolation not proven stops",
      raises(C.s9_sentences, dict(base, outcome="not_confirmed", isolation_proven=False, reason="threshold")))
check("S2c reason threshold without timing evidence stops",
      raises(C.s9_sentences, dict(base, outcome="not_confirmed", timing_evidenced=False, reason="threshold")))
check("S3 confirmation without isolation evidence stops", raises(C.s9_sentences, dict(base, outcome="recordorder",
                                                                                      isolation_proven=False)))
s = C.s9_sentences(dict(base, outcome="not_confirmed", panel_complete=False))
check("S4 fewer than eleven estimable -> no all-opponent interval", "interval not reported" in s[1] and "{CI9}" not in s[1])
s = C.s9_sentences(dict(base, outcome="behind", behind_robust=False))
check("S5 behind only when undefined resamples are discarded -> divergence wording",
      "discards undefined resamples, but not when they are counted as unfavourable" in s[1])
s = C.s9_sentences(dict(base, outcome="not_confirmed", timing_evidenced=False, reason="eligibility"))
check("S6 no timing evidence -> external evaluation, no 'locked', not confirmed for eligibility",
      s[0].startswith("In an external evaluation") and "locked" not in s[0]
      and "conditions for an independent confirmation" in s[1])
check("S6b record-order confirmation without timing evidence stops (fix 19)",
      raises(C.s9_sentences, dict(base, outcome="recordorder", timing_evidenced=False)))
s = C.s9_sentences(dict(base, outcome="recordorder", kc="not_shown"))
check("S6c kc not shown", "the lead was not shown" in s[1])
s = C.s9_sentences(dict(base, outcome="not_confirmed"))
check("S6d not confirmed for the threshold", s[1].endswith("did not meet the pre-specified threshold."))
check("S7 kc phrases never claim the opponents' input", all("as its opponents" not in v and "same knowledge" not in v
                                                            for v in C.KC9.values()))

# 28-30: isolation evidence (fix 34) and the example
y = [1, 0]
check("I1 0.500003/0.499997 swap passes a 1e-5 tolerance but fails rank equivalence",
      max(abs(a - b) for a, b in zip([0.500003, 0.499997], [0.499997, 0.500003])) < 1e-5
      and not C.rank_equivalent([0.500003, 0.499997], [0.499997, 0.500003], y))
check("I2 identical order with ties kept passes", C.rank_equivalent([0.7, 0.5, 0.5], [0.71, 0.52, 0.52], [1, 0, 1]))
# four learners, one positive and one negative each; the scorer ranks correctly only when learner 0 is in the batch
draws = list(product(range(4), repeat=4))
miss = [d for d in draws if 0 not in d]
batched = [0.9, 0.1] * 4; alone = [0.1, 0.9] * 4; labels = [1, 0] * 4  # scored without learner 0 in the batch: reversed


def wauc(sc, w):
    """Learner-weighted AUC; event k belongs to learner k // 2."""
    num = den = 0.0
    for i in range(8):
        for j in range(8):
            if labels[i] == 1 and labels[j] == 0:
                ww = w[i // 2] * w[j // 2]; den += ww
                num += ww * (1.0 if sc[i] > sc[j] else 0.5 if sc[i] == sc[j] else 0.0)
    return num / den


gaps_fixed = [100 * (wauc(batched, [d.count(l) for l in range(4)]) - 0.5) for d in draws]
gaps_rescored = [100 * (wauc(batched if 0 in d else alone, [d.count(l) for l in range(4)]) - 0.5) for d in draws]
fixed_gap = min(gaps_fixed)
check("I3 256 ordered resamples, 81 omit the marked learner; stored-score reweighting +50 on every draw, re-scoring -50 "
      "on those 81", len(draws) == 256 and len(miss) == 81 and min(gaps_fixed) == max(gaps_fixed) == 50.0
      and sum(1 for g in gaps_rescored if g == -50.0) == 81)
check("I4 the batch-dependent scorer is not rank equivalent -> descriptive label",
      not C.rank_equivalent(batched, alone, labels)
      and "descriptive" in C.ci_phrase(C.rank_equivalent(batched, alone, labels), True), f"fixed-score gap +{fixed_gap}, "
      f"re-scored cohorts without learner 0: -50 on {len(miss)} of 256")
check("I5 a learner-local positive control keeps the 95% label",
      C.rank_equivalent(batched, batched, labels) and C.ci_phrase(True, True).startswith("95%"))

# opponents sentence (SH122) and the checks of F1/F2
check("O1 tier A names eleven opponents, no 'pyKT configurations'", "eleven opponents" in C.opponents_sentence("A")
      and "configurations" not in C.opponents_sentence("A") and "reimplementations of CoKT and Best-LR+" in C.opponents_sentence("A"))
check("O2 tier B names ten deep models and Best-LR+ apart", "ten deep knowledge-tracing models" in C.opponents_sentence("B")
      and "reimplementation of Best-LR+" in C.opponents_sentence("B") and "configurations" not in C.opponents_sentence("B")
      and "qdktb (a knowledge-component back-off variant of qDKT)" in C.opponents_sentence("B"))
check("O3 feature-led opening: per-backbone counts, reused learners, opened plug-in arrays noted",
      "per backbone: 4 for AKT, 3 for simpleKT" in r2["opening"] and "On reused test learners" in r2["opening"]
      and "opened once" in r2["opening"] and r2["opponents_sentence"] is None and r1["opponents_sentence"] == C.opponents_sentence("A"))
check("G1 tier A without x_n1 stops", raises(C.build, claims, None))
check("G2 claims S9 confirmed without a flag file stops", raises(C.build, dict(claims, s9="confirmed"), xn1(4, 4)))
check("G3 claims not_confirmed vs flags behind stops", raises(C.build, dict(claims, s9="not_confirmed"), xn1(4, 4),
                                                              dict(base, outcome="behind")))
check("G4 claims untested vs flags not_confirmed stops", raises(C.build, dict(claims, s9="untested"), xn1(4, 4),
                                                                dict(base, outcome="not_confirmed")))
check("G5 matching statuses pass", C.build(dict(claims, s9="behind"), xn1(4, 4), dict(base, outcome="behind"))["s9_sentences"])

# 31-33: command line and gate on a synthetic kit
kit = W / "kit"; (kit / "p5" / "prereg").mkdir(parents=True)
(kit / "SYNTHETIC_KIT").write_text("synthetic\n")
cj = W / "p5x_claims.json"; cj.write_text(json.dumps(dict(claims, s9="confirmed")))
nj = W / "p5x_x_n1.json"; nj.write_text(json.dumps(xn1(4, 4)))
fj = W / "s9_flags.json"; fj.write_text(json.dumps(dict(base, outcome="preresponse")))
log = W / "analysis_log.txt"
cmd = [sys.executable, "-I", "-B", str(HERE.parent / "claims_5c.py"), str(kit), "--claims", str(cj), "--x-n1", str(nj),
       "--s9-flags", str(fj), "--out", str(W / "out"), "--log", str(log)]
r = subprocess.run(cmd + ["--fixture"], capture_output=True, text=True)
res = json.loads((W / "out" / "p5x_claims_5c.json").read_text()) if r.returncode == 0 else {}
check("C1 CLI on synthetic kit writes the output and one log line", r.returncode == 0 and res.get("lead") == "feature"
      and res["title"].endswith(C.H_S9) and len(log.read_text().splitlines()) == 1, r.stderr[-300:])
r2 = subprocess.run(cmd, capture_output=True, text=True)
check("C2 gate refuses without the stamped appends", r2.returncode != 0 and "gate (append 5c)" in (r2.stderr + r2.stdout))
for n in ("prereg_paper5_append3_x.md", "prereg_paper5_append5_x.md", "prereg_paper5_append5c_x.md"):
    (kit / "p5" / "prereg" / n).write_text("stub\n")
r3 = subprocess.run(cmd, capture_output=True, text=True)
check("C3 gate passes when the three stamped files exist", r3.returncode == 0)
bad = W / "s9_bad.json"; bad.write_text(json.dumps(dict(base, outcome="not_confirmed")))  # claims say confirmed
r4 = subprocess.run(cmd[:-6] + ["--s9-flags", str(bad), "--out", str(W / "out2"), "--fixture"], capture_output=True, text=True)
check("C4 S9 status disagreement between claims and flags stops", r4.returncode != 0)

n_pass = sum(1 for _, ok, _ in R if ok)
print(f"{n_pass}/{len(R)} PASS")
json.dump({"n": len(R), "pass": n_pass, "results": R, "claims_5c_sha256": C.sha256(HERE.parent / "claims_5c.py")},
          open(W / "result.json", "w"), indent=1)
sys.exit(0 if n_pass == len(R) else 1)
