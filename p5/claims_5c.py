"""Historical decision rules only. Requires the original appendices in the private kit. Fixture mode is reserved for tests.

Append 5c (Paper 5): title, abstract-opening and sentence selection on top of p5_ext.py claims.

Pure functions plus a small command line. Reads only p5_ext outputs (p5x_claims.json, p5x_x_n1.json) and an optional
S9 flag file written by s9_extra.py; never reads model outputs. Rules (append 5c sections 1.3, 1.4, 2.x):
  * title: joint only when the joint list J reaches the tier threshold (A 5, B 4); "in Default and in Retuned
    Comparisons" only when the default column and the fixed-upgrade column each reach it; otherwise an evaluation
    title, and the abstract says which comparison passed (r16; registration 5.1, append 5 4.2 rule 4);
  * tier A uses the feature-led title and opening when x_n1 sec53_title_rule.plug_in_title_allowed is true
    (registration 5.3; r16); tier B never;
  * opponents are named as "Eleven Knowledge-Tracing Models" / "Ten Deep Knowledge-Tracing Models" (r15 SH122);
  * S9 enters the title only when confirmed, only on joint and separate titles, as a default-configuration external
    replication after local fitting (r16, r15 SH122);
  * joint sentence for J = 0 with the separate intersection (r15 SH123); tier-B mechanism sentence from the
    registered A2 count (r14 SH116); knowledge-component sentence without a parity claim (r12 fix 30);
  * S9 sentences: original-log numbers, interval label from the isolation evidence (r14 fix 34, r16),
    no all-opponent interval when fewer than eleven are estimable (r15 fix 37), SH119 divergence wording; no
    confirmation without timing evidence (fix 19); the S9 status of p5x_claims.json must equal the flag file;
  * tier A needs p5x_x_n1.json; the model-and-opponents sentence names the registered opponents (r15 SH122).

  python -I claims_5c.py <kit> --claims <p5x_claims.json> --x-n1 <p5x_x_n1.json> [--s9-flags <json>]
                          --out <dir> [--log p5/analysis_log.txt] [--fixture]
"""
import argparse
import datetime
import hashlib
import json
import socket
from pathlib import Path

GATE = ("p5/prereg/prereg_paper5_append3*.md", "p5/prereg/prereg_paper5_append5_*.md",
        "p5/prereg/prereg_paper5_append5c_*.md")
WORDS = {4: "Four of Eight", 5: "Five of Eight", 6: "Six of Eight", 7: "Seven of Eight", 8: "All Eight"}
THR = {"A": 5, "B": 4}
THR_WORD = {"A": "five", "B": "four"}
H_S9 = ", With a Default-Configuration External Replication After Local Fitting"

TITLES = {
    ("A", "tree", "joint"): "Boosted Trees on Population Transition Statistics Outperform Eleven Knowledge-Tracing Models "
                            "on {N} Benchmarks Under a Global Time Split{H}",
    ("A", "tree", "separate"): "Boosted Trees on Population Transition Statistics Outperform Eleven Knowledge-Tracing "
                               "Models in Default and in Retuned Comparisons Under a Global Time Split{H}",
    ("A", "tree", "neutral"): "Evaluating Boosted Trees on Population Transition Statistics Against Eleven "
                              "Knowledge-Tracing Models Under a Global Time Split",
    ("A", "feature", "joint"): "Population Transition Statistics as Features for Knowledge Tracing: Boosted Trees Using "
                               "Them Outperform Eleven Knowledge-Tracing Models on {N} Benchmarks Under a Global Time Split{H}",
    ("A", "feature", "separate"): "Population Transition Statistics as Features for Knowledge Tracing: Boosted Trees Using "
                                  "Them Outperform Eleven Knowledge-Tracing Models in Default and in Retuned Comparisons "
                                  "Under a Global Time Split{H}",
    ("A", "feature", "neutral"): "Population Transition Statistics as Features for Knowledge Tracing: Evaluating Boosted "
                                 "Trees Using Them Against Eleven Knowledge-Tracing Models Under a Global Time Split",
    ("B", "tree", "joint"): "Under a Global Time Split, a Feature-Based Model Outperforms Ten Deep Knowledge-Tracing "
                            "Models on {N} Benchmarks{H}",
    ("B", "tree", "separate"): "Under a Global Time Split, a Feature-Based Model Outperforms Ten Deep Knowledge-Tracing "
                               "Models in Default and in Retuned Comparisons{H}",
    ("B", "tree", "neutral"): "Evaluating a Feature-Based Model Against Ten Deep Knowledge-Tracing Models Under a Global "
                              "Time Split",
}


def _n(x):
    """Count from a slot value (int) or a list of benchmarks; None stays None."""
    if x is None:
        return None
    return len(x) if isinstance(x, (list, tuple)) else int(x)


def select_title(tier, D, DB, U, J, feature_gate, s9_confirmed):
    """Title key, title and (for the evaluation title) the sentence naming the comparison that passed.
    tier: registered tier "A", "B" or "C"; D, DB, U, J: fixed-version robust counts (U and J of the tier's panel)."""
    if tier not in ("A", "B"):
        return {"title_key": "C", "title": None, "passes_sentence": None}
    thr = THR[tier]
    dcol = D if tier == "A" else DB
    if None in (dcol, U, J):
        raise ValueError("title needs the default, fixed-upgrade and joint counts")
    if J >= thr and (dcol < thr or U < thr):
        raise ValueError(f"joint count {J} >= {thr} but default {dcol} or upgrade {U} below it: stop and record a deviation")
    mode = "joint" if J >= thr else ("separate" if dcol >= thr and U >= thr else "neutral")
    lead = "feature" if (tier == "A" and feature_gate) else "tree"
    h = H_S9 if (s9_confirmed and mode in ("joint", "separate")) else ""
    title = TITLES[(tier, lead, mode)].format(N=WORDS.get(J, ""), H=h)
    passes = None
    if mode == "neutral":
        deep = " against the ten deep models" if tier == "B" else ""
        if dcol >= thr:
            passes = (f"The default comparison{deep} reached the pre-specified threshold on {dcol} of 8 benchmarks; the "
                      f"fixed-panel comparison with retuned models did not ({U} of 8; the threshold is {THR_WORD[tier]}).")
        elif U >= thr:
            passes = (f"The fixed-panel comparison with retuned models{deep} reached the pre-specified threshold on {U} of 8 "
                      f"benchmarks; the default comparison did not ({dcol} of 8; the threshold is {THR_WORD[tier]}).")
        else:
            passes = (f"Neither the default comparison ({dcol} of 8) nor the fixed-panel comparison with retuned models "
                      f"({U} of 8){deep} reached {THR_WORD[tier]} benchmarks in the fixed-fit version.")
    return {"title_key": f"{tier}.{mode}.{lead}" + (".s9" if h else ""), "title": title, "passes_sentence": passes,
            "mode": mode, "lead": lead}


OPP_A = ("We compare it with eleven opponents: eight published models in their pyKT implementations (AKT, simpleKT, sparseKT, "
         "qDKT, DKT, SAKT, DTransformer and IEKT), qdktb (a knowledge-component back-off variant of qDKT), and our "
         "reimplementations of CoKT and Best-LR+.")
OPP_B = ("We compare it with ten deep knowledge-tracing models (eight published models in their pyKT implementations, qdktb "
         "(a knowledge-component back-off variant of qDKT), and our reimplementation of CoKT) and with our reimplementation of "
         "Best-LR+, a logistic model on engineered features.")


def opponents_sentence(tier):
    """r15 SH122: the model-and-opponents sentence of append 5 L535 (tier A) and L555 (tier B), opponent names from the
    registered list (registration L55-L69); the tree is the subject."""
    lead = ("A gradient-boosted tree uses population transition statistics (how often other learners answered the current "
            "item correctly after the same previous item and outcome) together with the learner's own history. ")
    return lead + (OPP_A if tier == "A" else OPP_B)


def feature_opening(p53, p53_akt, p53_simplekt):
    """Registration 5.3 opening; replaces the model-and-opponents sentence of append 5 L535 (tier A only). The 5.3 branch is
    the registered S1 comparison plug-in minus probe (p5_compare plug_minus_probe_G, Holm); the S1 test arrays were opened
    once on 2026-12-12 at 14:10 EST for a bitwise reproduction check (append 5 section 1.6)."""
    return ("We study population transition statistics (how often other learners answered the current item correctly after "
            "the same previous item and outcome) as features in two model families. A gradient-boosted tree uses them "
            "together with the learner's own history; AKT and simpleKT use them through a small head trained jointly with "
            "the backbone from the same seed. "
            f"On reused test learners, with this head at least one of the two backbones reached the pre-specified paired "
            f"threshold against the tree on {p53} of 8 benchmarks (registered two-level bootstrap, per backbone: "
            f"{p53_akt} for AKT, {p53_simplekt} for simpleKT); the plug-in test predictions had been opened once, for a "
            "bitwise reproduction check, before this comparison was run. "
            "We compare the tree with eleven opponents: eight published models in their pyKT implementations (AKT, simpleKT, "
            "sparseKT, qDKT, DKT, SAKT, DTransformer and IEKT), qdktb (a knowledge-component back-off variant of qDKT), and "
            "our reimplementations of CoKT and Best-LR+.")


def joint_sentence(tier, d_list, u_list, J):
    """r15 SH123: with J = 0 only the joint conclusion, the separate intersection listed apart."""
    deep = " against the deep models" if tier == "B" else ""
    if J > 0:
        return f"On {J} of 8 benchmarks it passed both the default and the fixed-panel comparison{deep}."
    inter = [b for b in (d_list or []) if b in set(u_list or [])]
    s = f"No benchmark passed the joint test of the default and the fixed-panel comparison{deep}"
    if inter:
        s += (f"; {len(inter)} benchmark{'s' if len(inter) > 1 else ''} ({', '.join(inter)}) passed each comparison "
              "separately.")
    else:
        s += "."
    return s


def mechanism_sentence(tier, a2_fixed, a2_registered):
    """r14 SH116: whether the registered A2 holds is decided by the registered count A2r (>= 4 of 8)."""
    if tier == "B" and a2_registered < 4:
        return (f"Removing the transition statistics lowered the tree's AUC on {a2_registered} of 8 benchmarks under the "
                f"registered test, fewer than the pre-specified four ({a2_fixed} of 8 in the fixed-fit version).")
    return (f"Removing the transition statistics lowered the tree's AUC on {a2_fixed} of 8 benchmarks "
            f"({a2_registered} of 8 signed).")


def parity_sentence(xn, xk):
    """r12 fix 30: no claim that the restricted tree has the opponents' knowledge-component input."""
    f = lambda v: "this was not tested" if v is None else f"it did so on {v} of 8"
    return (f"Without time features {f(xn)}; using only the first knowledge component of each item, with one fixed code "
            f"for items that have none in the training period, {f(xk)}.")


KC9 = {"passes": "; the tree using only the first knowledge component of each item also beat all eleven opponents",
       "not_shown_dependent": "; with only the first knowledge component of each item the tree did not beat all eleven "
                              "opponents, and its lead depended on the richer knowledge-component input",
       "not_shown": "; with only the first knowledge component of each item the lead was not shown",
       "incomplete": "; the check with only the first knowledge component of each item was incomplete"}


def ci_phrase(isolation_proven, panel_complete, name="CI9"):
    """r14 fix 34, r16, r15 fix 37."""
    if not panel_complete:
        return "interval not reported: fewer than eleven opponents were estimable"
    if isolation_proven:
        return "95% simultaneous interval {" + name + "}"
    return "observed on the scored learners as one batch; descriptive resampling range {" + name + "}"


def s9_sentences(fl):
    """fl: outcome in {preresponse, recordorder, not_confirmed, behind, untested}; timing_evidenced, isolation_proven,
    panel_complete, behind_robust (bool); kc in KC9; reason in {threshold, eligibility} (not_confirmed only). A confirmation
    branch needs timing evidence (append 3 section 9.2 item 1, L335), isolation evidence and all eleven opponents.
    Numbers stay as placeholders, filled from the S9 outputs."""
    o = fl["outcome"]
    if o == "untested":
        return ["The external replication on DBE-KT22 has not been scored."]
    if o in ("preresponse", "recordorder") and not (fl["isolation_proven"] and fl["panel_complete"]):
        raise ValueError("a confirmation branch needs isolation evidence for every path and all eleven opponents (fix 34, 37)")
    if o in ("preresponse", "recordorder") and not fl["timing_evidenced"]:
        raise ValueError("no timing evidence: append 3 section 9.2 item 1 and L335 (fix 19) allow only an external evaluation")
    if o == "not_confirmed" and not (fl["timing_evidenced"] and fl["isolation_proven"]) and fl["reason"] != "eligibility":
        raise ValueError("timing or isolation evidence missing: the reason for no confirmation must be eligibility")
    if fl["timing_evidenced"]:
        opener = ("In an external replication on DBE-KT22, the tree and the eleven opponents were refitted in their default "
                  "configurations on that dataset's interactions before its own cut-off; its item, time and "
                  "knowledge-component metadata (but no answers) were used to prepare the data before the analysis was "
                  "locked.")
    else:
        opener = ("In an external evaluation on DBE-KT22, the tree and the eleven opponents were refitted in their default "
                  "configurations on that dataset's interactions before its own cut-off; its item, time and "
                  "knowledge-component metadata (but no answers) were used to prepare the data.")
    ci = ci_phrase(fl["isolation_proven"], fl["panel_complete"])
    if o == "preresponse":
        s = (f"On the recorded log the tree beat all eleven opponents (lead over the strongest {{L9}} points, {ci})"
             f"{KC9[fl['kc']]}; the result also held when every history row submitted after the target item was opened "
             "was hidden, under the registered order of start time and transaction ID.")
    elif o == "recordorder":
        s = (f"On the recorded log the tree beat all eleven opponents (lead over the strongest {{L9}} points, {ci})"
             f"{KC9[fl['kc']]}; this confirms prediction of the next record in recorded order, not prediction before "
             "each response was submitted.")
    elif o == "not_confirmed":
        why = {"threshold": "which did not meet the pre-specified threshold",
               "eligibility": "which did not meet the pre-specified conditions for an independent confirmation"}[fl["reason"]]
        s = f"On the recorded log the tree's lead over the strongest of the eleven opponents was {{L9}} points ({ci}), {why}."
    elif o == "behind":
        cio = ci_phrase(fl["isolation_proven"], True, "CI9o")
        if fl["behind_robust"]:
            s = (f"On the recorded log {{OPP9}} predicted better than the tree by {{L9o}} AUC points ({cio}); the "
                 "advantage reported here does not extend to that dataset.")
        else:
            s = (f"On the recorded log {{OPP9}} predicted better than the tree under the registered test that discards "
                 f"undefined resamples, but not when they are counted as unfavourable ({{L9o}} AUC points, {cio}).")
    else:
        raise ValueError(f"unknown S9 outcome {o}")
    return [opener, s]


def rank_equivalent(batched, alone, labels):
    """r14 fix 34 reference check: every positive-negative pair keeps its order (and ties) when each learner is scored
    alone. A tolerance on the scores is only a numerical diagnostic."""
    pos = [i for i, y in enumerate(labels) if y > 0.5]
    neg = [i for i, y in enumerate(labels) if y <= 0.5]
    sg = lambda x: (x > 0) - (x < 0)
    return all(sg(batched[i] - batched[j]) == sg(alone[i] - alone[j]) for i in pos for j in neg)


def build(claims, xn1, flags=None):
    """Everything from the p5_ext outputs; flags from s9_extra (optional)."""
    tier = claims["tier"]
    sl = claims["slots"]
    v = lambda k: _n(sl.get(k, {}).get("value"))
    bl = lambda k: sl.get(k, {}).get("benchmarks")
    cs9 = claims.get("s9", "untested")
    if flags is None and cs9 != "untested":
        raise ValueError(f"p5x_claims.json has S9 status {cs9}: the S9 flag file (--s9-flags) is required")
    if flags is not None:
        want = {"preresponse": "confirmed", "recordorder": "confirmed", "not_confirmed": "not_confirmed",
                "behind": "behind", "untested": "untested"}[flags["outcome"]]
        if want != cs9:
            raise ValueError(f"S9 status in p5x_claims.json ({cs9}) and in the S9 flags ({flags['outcome']}) differ")
    s9c = cs9 == "confirmed"
    if tier == "A" and xn1 is None:
        raise ValueError("tier A needs p5x_x_n1.json (--x-n1) for the registration 5.3 title rule")
    gate53 = bool(xn1["sec53_title_rule"]["plug_in_title_allowed"]) if xn1 else False
    out = {"tier": tier}
    if tier in ("A", "B"):
        t = select_title(tier, v("D"), v("DB"), v("U"), v("J"), gate53, s9c)
        out.update(t)
        if t["lead"] == "feature":
            out["opening"] = feature_opening(xn1["sec53_branch_combined"]["family"]["n_robust_fixed"],
                                             xn1["sec53_signed_branch"]["akt"], xn1["sec53_signed_branch"]["simplekt"])
        d_key = "D" if tier == "A" else "DB"
        out["joint_sentence"] = joint_sentence(tier, bl(d_key), bl("U"), v("J"))
        if v("A2") is not None and v("A2r") is not None:
            out["mechanism_sentence"] = mechanism_sentence(tier, v("A2"), v("A2r"))
        out["parity_sentence"] = parity_sentence(v("Xn"), v("Xk"))
        out["opponents_sentence"] = None if t["lead"] == "feature" else opponents_sentence(tier)
    else:
        out.update({"title_key": "C", "title": None})
    if flags is not None:
        out["s9_sentences"] = s9_sentences(flags)
    out["rules"] = {"title_thresholds": THR, "feature_gate": gate53, "s9_in_title": bool(s9c)}
    return out


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(kit, fixture):
    kit = Path(kit)
    if fixture:
        if not (kit / "SYNTHETIC_KIT").exists():
            raise SystemExit("--fixture needs a synthetic kit (marker file SYNTHETIC_KIT)")
        return {"fixture": True}
    found = {}
    for pat in GATE:
        hits = sorted(kit.glob(pat))
        if not hits:
            raise SystemExit(f"gate (append 5c): no stamped file {pat}; nothing is read")
        found[pat] = [{"file": str(h.relative_to(kit)), "sha256": sha256(h)} for h in hits]
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kit")
    ap.add_argument("--claims", required=True)
    ap.add_argument("--x-n1", dest="x_n1")
    ap.add_argument("--s9-flags", dest="s9_flags")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log")
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args(argv)
    g = gate(a.kit, a.fixture)
    src = {}
    claims = json.load(open(a.claims)); src["claims"] = {"file": a.claims, "sha256": sha256(a.claims)}
    xn1 = None
    if a.x_n1:
        xn1 = json.load(open(a.x_n1)); src["x_n1"] = {"file": a.x_n1, "sha256": sha256(a.x_n1)}
    flags = None
    if a.s9_flags:
        flags = json.load(open(a.s9_flags)); src["s9_flags"] = {"file": a.s9_flags, "sha256": sha256(a.s9_flags)}
    res = build(claims, xn1, flags)
    res["_meta"] = {"script_sha256": sha256(__file__), "inputs": src, "gate": g, "host": socket.gethostname()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = out / "p5x_claims_5c.json"
    json.dump(res, open(fn, "w"), indent=1)
    if a.log:
        with open(a.log, "a") as fh:
            fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} claims_5c.py sha256={res['_meta']['script_sha256']} "
                     f"inputs={';'.join(x['sha256'][:12] for x in src.values())} output={fn} output_sha256={sha256(fn)}\n")
    print(f"{fn.name} written")


if __name__ == "__main__":
    main()
