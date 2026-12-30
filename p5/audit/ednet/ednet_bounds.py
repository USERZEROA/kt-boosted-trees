"""Post hoc EdNet reference audit for the eight development benchmarks.

Run with --self-test for synthetic checks or --summaries DIR for aggregate
reconciliation. DIR contains the historical default and tuning summaries
named in read_core(), supplied separately. No prediction or learner input.
JSON on stdout. Replacement bounds allow a complete alternative full tree
with unknown one-sided tail and point AUC. They are deterministic envelopes,
not scores, confidence limits or a new decision. No seed supplement is used.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

DS = ("assist2017", "algebra2005", "assist2009", "nips_task34", "ednet",
      "assist2012", "bridge2algebra2006", "xes3g5m")
E = "ednet"
VERS = ("two_drop", "two_unfav", "fixed_drop", "fixed_unfav")
ALPHA = 0.05
B = 2000


def require(test, msg="inconsistent aggregate"):
    if not test:
        raise ValueError(msg)


def same(a, b):
    require((a is None and b is None) or
            (a is not None and b is not None and math.isclose(a, b, rel_tol=0, abs_tol=1e-11)),
            f"aggregate mismatch {a!r} vs {b!r}")


def holm(p):
    """Use all supplied slots. Omit unavailable signed slots before calling."""
    require(p and all(0 <= v <= 1 for v in p.values()), "invalid p vector")
    ans, high = {}, 0.0
    for i, key in enumerate(sorted(p, key=lambda k: (p[k], k))):
        high = min(1.0, max(high, (len(p) - i) * p[key]))
        ans[key] = high
    return ans


def evaluate(p, eligible):
    require(set(p) == set(eligible))
    adjusted = holm(p)
    passed = sorted(k for k in p if eligible[k] and adjusted[k] <= ALPHA)
    return dict(p=p, adjusted=adjusted, passed=passed, count=len(passed))


def envelope(p, eligible, lower, plausible=None):
    """Holm adjusted p is coordinatewise monotone. Re-sort at both endpoints.

    lower gives the smallest admissible raw p for each uncertain slot. A
    missing required comparison at the adverse endpoint has p=1. An unchanged
    component can veto the favorable endpoint. Slots outside lower are fixed.
    """
    plausible = {} if plausible is None else plausible
    require(set(lower) <= set(p))
    hi = dict(p)
    hi.update({k: 1.0 for k in lower})
    lo = dict(p)
    lo.update(lower)
    yes = dict(eligible)
    yes.update({k: plausible.get(k, True) for k in lower})
    no = dict(eligible)
    no.update({k: False for k in lower})
    out = dict(original=evaluate(p, eligible), adverse=evaluate(hi, no),
               favorable=evaluate(lo, yes))
    require(set(out["adverse"]["passed"]) <= set(out["favorable"]["passed"]))
    return out


def md(leads, interval=None):
    require(set(leads) == set(DS))
    original = statistics.median(leads.values())
    if interval is None:
        return [original] * 3
    low, high = interval
    require(low <= leads[E] + 1e-10 and high >= leads[E] - 1e-10)
    return [original] + [statistics.median(dict(leads, ednet=x).values()) for x in (low, high)]


def tail(c, version, direction=None):
    kind, tr = version.split("_")
    z = c[kind]
    probs = {}
    for side in ("pos", "neg"):
        t = z[side]
        n, u, k = t["V"], t["undefined"], t["tail"]
        require(n + u == B and 0 < n <= B and 0 <= k <= n)
        bad = u if tr == "unfav" else 0
        probs[side] = (k + bad + 1) / (n + bad + 1)
        same(probs[side], t["p_" + tr])
    probs["two"] = min(1.0, 2 * min(probs.values()))
    same(probs["two"], z["two"][tr])
    same(probs[c["direction"]], c["p"][version])
    return probs[direction or c["direction"]]


def family(fam, eligible, moving, leads=None, interval=None, floor=None,
           allowed=None, versions=VERS, recomputed=None, multiple=1):
    result = {}
    for v in versions:
        r = fam["versions"][v]
        p = r["p"]
        if recomputed is not None:
            require(set(p) == set(recomputed[v]))
            for k in p:
                same(p[k], recomputed[v][k])
        # Some ancillary summaries give only a pass list. In that case keep
        # known direction failures and allow unknown ones in the upper bound.
        ok = eligible if eligible is not None else {
            k: k in r["pass"] or r["p_holm"][k] > ALPHA for k in p}
        lower = {k: max(multiple / (B + 1), floor[v][k] if floor else 0)
                 for k in moving}
        line = envelope(p, ok, lower, allowed)
        historical = line["original"]
        require(historical["passed"] == sorted(r["pass"]) and historical["count"] == r["n_pass"])
        for k in p:
            same(historical["adjusted"][k], r["p_holm"][k])
        result[v] = line
    if "fixed_drop" in result and "fixed_unfav" in result:
        robust = {}
        for case in ("original", "adverse", "favorable"):
            a, b = (result["fixed_" + tr][case] for tr in ("drop", "unfav"))
            passed = sorted(set(a["passed"]) & set(b["passed"]))
            robust[case] = dict(passed=passed, count=len(passed),
                                adjusted={k: max(a["adjusted"][k], b["adjusted"][k]) for k in a["p"]})
        require(robust["original"]["passed"] == sorted(fam["robust_fixed"]))
        require(robust["original"]["count"] == fam["n_robust_fixed"])
        result["robust"] = robust
    if leads is not None:
        result["median"] = md(leads, interval)
        same(result["median"][0], fam["median_lead"])
    return result


def panel(block, moving):
    rows = block["benchmarks"]
    require(set(rows) == set(DS))
    eligible, leads, raw = {}, {}, {v: {} for v in VERS}
    for d, r in rows.items():
        cells = r["opponents"]
        require(r["complete"] and all(c["complete"] for c in cells.values()))
        star = max(cells, key=lambda k: cells[k]["auc"])
        require(star == r["strongest"])
        leads[d] = r["a_auc"] - cells[star]["auc"]
        same(leads[d], r["lead"])
        for c in cells.values():
            same(c["D"], r["a_auc"] - c["auc"])
        eligible[d] = all(c["D"] > 0 for c in cells.values())
        for v in VERS:
            raw[v][d] = max(tail(c, v, "pos") for c in cells.values())
    other = rows[E]["opponents"][rows[E]["strongest"]]["auc"]
    interval = (-other, 100 - other) if moving else None
    result = family(block["family"], eligible, [E] if moving else [],
                    leads, interval, recomputed=raw)
    result["point"] = rows[E]["lead"]
    result["comparator"] = rows[E]["strongest"]
    return result, eligible, raw


def contrast(block, moving=True):
    rows = block["benchmarks"]
    require(set(rows) == set(DS) and all(r["complete"] for r in rows.values()))
    direction = rows[E]["direction"]
    require(all(r["direction"] == direction for r in rows.values()))
    for r in rows.values():
        same(r["D"], r["a_auc"] - r["b_auc"])
    ok = {d: (direction == "two" or (r["D"] > 0 if direction == "pos" else r["D"] < 0))
          for d, r in rows.items()}
    raw = {v: {d: tail(r, v) for d, r in rows.items()} for v in VERS}
    result = family(block["family"], ok, [E] if moving else [], recomputed=raw,
                    multiple=2 if direction == "two" else 1)
    result["point"] = rows[E]["D"]
    return result, ok, raw


def joint(fam, a, b, fixed_b):
    ok = {d: a[1][d] and b[1][d] for d in DS}
    raw = {v: {d: max(a[2][v][d], b[2][v][d]) for d in DS} for v in VERS}
    return family(fam, ok, [E], floor=b[2] if fixed_b else None,
                  allowed=b[1] if fixed_b else None, recomputed=raw)


def signed_panel(block, moving, mix=None):
    rows, fam = block["benchmarks"], block["family"]
    require(set(rows) == set(DS))
    raw, rev, ok, leads = {}, {}, {}, {}
    for d, r in rows.items():
        full = {k: c for k, c in r["opponents"].items() if c["complete"]}
        require(r["probe"]["complete"] and full)
        star = max(full, key=lambda k: full[k]["auc"])
        require(star == r["strongest"])
        raw[d] = max(c["contrast"]["p_pos"] for c in full.values())
        rev[d] = full[star]["contrast"]["p_neg"]
        same(raw[d], r["p_iut"])
        same(rev[d], r["p_behind"])
        same(r["lead"], r["probe"]["auc"] - full[star]["auc"])
        ok[d] = r["complete"]
        leads[d] = r["lead"] if ok[d] else 0.0
    require(ok[E])
    x = rows[E]["probe"]["auc"] if mix is None else mix
    divisor = 1 if mix is None else 3
    interval = (leads[E] - x / divisor, leads[E] + (100 - x) / divisor) if moving else None
    result = {"point": leads[E], "median": md(leads, interval)}
    same(result["median"][0], fam["median_lead"])
    for key, ps, passed, eligible, field in [
        ("two_drop", raw, fam["wins"], ok, "p_holm"),
        ("reverse", rev, fam["behind"], dict.fromkeys(DS, True), "p_behind_holm")
    ]:
        env = envelope(ps, eligible, {E: 1 / (B + 1)} if moving else {})
        require(env["original"]["passed"] == sorted(passed))
        for d in DS:
            same(rows[d][field], env["original"]["adjusted"][d])
        result[key] = env
    require(fam["n_wins"] == result["two_drop"]["original"]["count"])
    return result


def signed_pair(block):
    rows = block["benchmarks"]
    require(set(rows) == set(DS))
    direction = rows[E]["holm_direction"]
    p = {d: r["contrast"]["p_" + direction] for d, r in rows.items() if r["complete"]}
    require(E in p)
    env = envelope(p, dict.fromkeys(p, True), {E: (2 if direction == "two" else 1) / (B + 1)})
    require(block["n_significant"] == env["original"]["count"])
    for d in p:
        same(rows[d]["p_holm"], env["original"]["adjusted"][d])
        require(rows[d]["significant"] == (d in env["original"]["passed"]))
    return {"two_drop": env, "point": rows[E]["contrast"]["D"]}


def read_core(root):
    names = ["p5_main", "p5_tuned", "p5_s5", "p5_s4", "p5_decide", "p5x_x_main", "p5x_x_strict"]
    inputs = {}
    for n in names:
        p = root / (n + ".json")
        require(not p.is_symlink() and p.is_file(), "missing or linked summary")
        a = json.loads(p.read_text(encoding="utf-8"))
        if n != "p5_decide":
            m = a["_meta"]
            require(str(m["q"]) == "70" and m["B"] == B)
            require(m["analysis"] == n.split("_", 1)[1])
        inputs[n] = a
    return inputs


def reconcile(a):
    main = a["p5x_x_main"]
    strict = a["p5x_x_strict"]["strict"]
    reg = a["p5_main"]
    s5 = a["p5_s5"]
    out, all_panels = {}, {}
    for key, name in [("all_cells", "A1"), ("deep_only", "Deep"), ("unread_cells", "Unread"),
                      ("deep_only_unread", "UnreadDeep")]:
        line = panel(main["main_fixed"][key], True)
        all_panels[name], out[name] = line, line[0]
        out["Signed" + name] = signed_panel(reg[key], True)
        if key not in strict:
            continue
        suffix = "" if key == "all_cells" else "Deep"
        fixed = panel(main["fix16_fixed_panel"][key], False)
        out["Upgrade" + suffix] = fixed[0]
        out["D08" + suffix] = panel(main["a3_fixed"][key], False)[0]
        out["SignedD08" + suffix] = signed_panel(a["p5_tuned"][key], False)
        out["Strict" + suffix] = panel(strict[key], False)[0]
        out["Joint" + suffix] = joint(main["fix16_fixed_panel"]["joint_default_and_fixed_" + key],
                                      line, fixed, True)
    for v in ("mest", "mcnt", "mtrans", "mdif", "mpoptab"):
        name = "A2" if v == "mtrans" else v
        pair = contrast(main["a2_fixed"][v])
        out[name] = pair[0]
        out["Signed" + name] = signed_pair(s5["full_minus_" + v])
        out["Ablated_" + v] = signed_panel(s5["lead_" + v], False)
        if name == "A2":
            out["WinGain"] = joint(main["fix4_win_and_gain"], all_panels["A1"], pair, False)
    x = reg["all_cells"]["benchmarks"][E]["probe"]["auc"]
    out["S4"] = signed_panel(a["p5_s4"]["all_cells"], True, x)
    # The signed and extension aggregators have different rules for missing
    # data. Cross-check the complete panels without conflating the two rules.
    for key in ["A1", "Deep", "Unread", "UnreadDeep", "D08", "D08Deep",
                "A2", "mest", "mcnt", "mdif", "mpoptab"]:
        first, second = out[key], out["Signed" + key]
        same(first["point"], second["point"])
        if "median" in first:
            for h, j in zip(first["median"], second["median"]):
                same(h, j)
        for d in DS:
            for field in ("p", "adjusted"):
                same(first["two_drop"]["original"][field][d], second["two_drop"]["original"][field][d])
    # Eligibility filtered results can coincide with the original summaries
    # even when the planned hardware match has not been established.
    ver = main["verifiable_sh107"]
    require(not ver["ineligible_cells"])
    for key, f in [("A2", ver["a2"]), ("A1", ver["a1"]["all_cells"]),
                   ("Deep", ver["a1"]["deep_only"]), ("D08", ver["a3"]["all_cells"]),
                   ("D08Deep", ver["a3"]["deep_only"])]:
        for v in VERS:
            require(out[key][v]["original"]["adjusted"] == f["versions"][v]["p_holm"])
            require(out[key][v]["original"]["passed"] == sorted(f["versions"][v]["pass"]))
    # Original default and D08 classifications are read-only consistency tests.
    for key, deep, named in [("A1", "Deep", "default"), ("D08", "D08Deep", "tuned")]:
        recorded = a["p5_decide"][named]
        require(out[key]["two_drop"]["original"]["count"] == recorded["wins"])
        require(out[deep]["two_drop"]["original"]["count"] == recorded["deep_wins"])
        same(out[key]["median"][0], recorded["median_lead"])
    require(out["A2"]["two_drop"]["original"]["count"] == a["p5_decide"]["A2_mtrans_significant"])
    return out


def self_test():
    require(holm({"a": .008, "b": .008, "c": .09}) == {"a": .024, "b": .024, "c": .09})
    raw = {"a": .016, "b": .023, "c": .034, "x": .4}
    b = envelope(raw, dict.fromkeys(raw, True), {"x": 1 / (B + 1)})
    require(b["adverse"]["count"] == 0 and b["favorable"]["count"] == 4)
    # Each coordinate is checked, including the three unchanged raw values.
    for i in range(1, B + 2):
        r = holm(dict(raw, x=i / (B + 1)))
        require(all(b["favorable"]["adjusted"][k] <= r[k] <= b["adverse"]["adjusted"][k] for k in r))
    case = envelope(raw, dict.fromkeys(raw, True), {"x": .2}, {"x": False})
    require(case["favorable"]["count"] == 0)
    vals = dict(zip(DS, range(len(DS))))
    require(md(vals, [-100, 100]) == [3.5, 2.5, 4.0])
    # Two missing treatments can differ. A robust pass requires both.
    p = {"a": .01, "b": .04}
    require(evaluate(p, {"a": True, "b": False})["passed"] == ["a"])
    require(holm(dict(p, c=1))["b"] == .08)
    try:
        holm({"bad": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite p accepted")
    print("synthetic checks passed")


def main():
    ag = argparse.ArgumentParser(description=__doc__)
    opt = ag.add_mutually_exclusive_group(required=True)
    opt.add_argument("--self-test", action="store_true")
    opt.add_argument("--summaries", type=Path)
    args = ag.parse_args()
    if args.self_test:
        self_test()
    else:
        print(json.dumps(reconcile(read_core(args.summaries)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
