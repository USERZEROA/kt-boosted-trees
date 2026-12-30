"""Offline audit of the development-panel tables. Python 3.8+, standard library.

    python -I -B test_aggregate.py --self-test
    python -I -B test_aggregate.py "path to/aggregate_macros.tex"
    python -I -B test_aggregate.py "path to/aggregate_macros.tex" --json

No arguments also runs the synthetic checks. Supply the literal macro file,
including the table's check cells. Comments are optional. No TeX is executed.
Output is sent only to standard output. JSON adds all components, unadjusted
and adjusted probabilities, opponents, pass sets, medians and decisions.

The inputs are model-level point estimates and counts from completed paired
evaluations. This is a conditional arithmetic check. It cannot verify the
observations, folds, fitting, selection, draws or origin of those inputs.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

# Model order for rank ties. The two nomination pools are ranked separately.
ORDER = ("Akt", "Simplekt", "Sparsekt", "Qdkt", "Dkt", "Sakt",
         "Dtransformer", "Qdktb", "Cokt", "Bestlrplus", "Iekt")
EXTRA = {"Akt": "AktTuned", "Simplekt": "SimplektTuned",
         "Bestlrplus": "BestlrplusFull"}
MODELS = ("Tree", "TreeTuned", "MinusTrans") + ORDER + tuple(EXTRA.values())
SLOTS = "ABCDEFGH"
RULE = {"Draws": 2000, "Alpha": 0.05, "MinWins": 5, "MinHalf": 4,
        "MinLead": 1.0, "Size": len(SLOTS)}
VERSIONS = ("fixed_drop", "fixed_unfav", "two_drop", "two_unfav")
HISTORY = ("DefaultAll", "DefaultDeep", "TunedAll", "TunedDeep", "Gain")
PANELS = ("DefaultAll", "TunedAll", "UpgradeAll", "JointAll", "Gain",
          "WinGain", "DefaultDeep", "TunedDeep", "UpgradeDeep", "JointDeep")
DEFINITION = re.compile(
    r"\\newcommand\s*\{\s*\\AggregateAudit(Input|Rule|Report)([A-Za-z]+)\s*\}"
    r"\s*\{([A-Za-z0-9.+-]+)\}\s*\Z")
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(text):
    """The companion schema uses one literal definition per line."""
    groups = {"Input": {}, "Rule": {}, "Report": {}}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.partition("%")[0].strip()
        if not re.search(r"\\AggregateAudit(?:Input|Rule|Report)", line):
            continue
        match = DEFINITION.fullmatch(line)
        require(match is not None, "invalid literal definition on line " + str(n))
        kind, key, value = match.groups()
        require(key not in groups[kind], "duplicate " + kind + key)
        groups[kind][key] = value
    return groups


def number(s, key):
    require(len(s) <= 64 and NUMBER.fullmatch(s), "invalid decimal " + key)
    x = float(s)
    require(math.isfinite(x), "nonfinite " + key)
    return x


def integer(s, key):
    require(len(s) <= 10 and COUNT.fullmatch(s), "invalid count " + key)
    return int(s)


def check_cells(actual, expected, label):
    require(set(actual) == set(expected), label + " schema mismatch " +
            str(sorted(set(actual) ^ set(expected))))
    for key, want in expected.items():
        token = actual[key]
        if isinstance(want, str):
            got = token
        elif isinstance(want, int):
            got = integer(token, key)
        else:
            got = number(token, key)
        require(got == want, label + " mismatch at " + key)


def tails(k, u, total):
    require(0 <= u < total and 0 <= k <= total - u, "invalid paired tail")
    return ((k + 1) / (total - u + 1), (k + u + 1) / (total + 1))


def holm(ps):
    require(ps and all(0 <= p <= 1 for p in ps.values()), "invalid family")
    out, ceiling = {}, 0.0
    for i, key in enumerate(sorted(ps, key=lambda k: (ps[k], k))):
        ceiling = max(ceiling, min(1.0, (len(ps) - i) * ps[key]))
        out[key] = ceiling
    return out


def read_inputs(data):
    """Recover differences of fold means and retain the mean fold difference."""
    items = dict(data)

    def take(key, parse):
        require(key in items, "missing input " + key)
        return parse(items.pop(key), key)

    result = {}
    for slot in SLOTS:
        tag = take(slot + "Name", lambda s, k: s)
        require(re.fullmatch(r"[A-Z][A-Z0-9]{0,15}", tag) and tag not in result,
                "invalid or duplicate benchmark " + tag)
        scores = {m: take(slot + "Score" + m, number) for m in MODELS}
        require(all(0 <= z <= 100 for z in scores.values()), "score out of range")
        uf = take(slot + "UndefinedF", integer)
        ut = take(slot + "UndefinedT", integer)
        pairs = {}
        for group, left, rivals in (("Default", "Tree", ORDER),
                                    ("Upgrade", "TreeTuned", ORDER + tuple(EXTRA.values())),
                                    ("Gain", "Tree", ("MinusTrans",))):
            cell = {}
            for other in rivals:
                key = slot + group + other
                f = take(key + "Lead", number)
                t = scores[left] - scores[other]
                # Only a consistency bound for two evaluation orders of a
                # five-fold mean. There is no tolerance in any decision.
                require(-100 <= f <= 100 and abs(f - t) <= 1e-11,
                        "inconsistent mean fold difference " + key)
                kf = take(key + "TailF", integer)
                kt = take(key + "TailT", integer)
                p = tails(kf, uf, RULE["Draws"]) + tails(kt, ut, RULE["Draws"])
                cell[other] = {"fixed": f, "two": t, "tail_fixed": kf,
                               "tail_two": kt, "p": dict(zip(VERSIONS, p))}
            pairs[group] = cell
        result[tag] = {"scores": scores, "undefined_fixed": uf, "undefined_two": ut,
                       "pairs": pairs}
    require(not items, "unexpected inputs " + str(sorted(items)))
    return result


def panel_item(scores, components):
    star = max(components, key=scores.get)
    highest = {}
    p = {}
    for v in VERSIONS:
        p[v] = max(c["p"][v] for c in components.values())
        highest[v] = [m for m, c in components.items() if c["p"][v] == p[v]]
    return {"members": list(components), "strongest": star,
            "lead_fixed": components[star]["fixed"], "lead_two": components[star]["two"],
            "positive": all(c["fixed"] > 0 for c in components.values()),
            "p": p, "max_p_members": highest}


def conjunction(a, b):
    return {"p": {v: max(a["p"][v], b["p"][v]) for v in VERSIONS},
            "positive": a["positive"] and b["positive"]}


def build_panels(row):
    scores, pairs = row["scores"], row["pairs"]
    result = {}
    for pool in ("All", "Deep"):
        names = [m for m in ORDER if pool == "All" or m != "Bestlrplus"]
        top = sorted(names, key=lambda m: -scores[m])[:2]
        active = {m: EXTRA[m] for m in top if m in EXTRA}
        defaults = {m: pairs["Default"][m] for m in names}
        # D08 retains a default when its nominee has no upgrade here.
        chosen = [active.get(m, m) for m in names]
        tuned = {m: pairs["Upgrade"][m] for m in chosen}
        full = names + [x for m, x in EXTRA.items() if m in names]
        upgrade = {m: pairs["Upgrade"][m] for m in full}
        d = result["Default" + pool] = panel_item(scores, defaults)
        t = result["Tuned" + pool] = panel_item(scores, tuned)
        t.update(nominees=top, replaced=active, retained=[m for m in top if m not in active])
        u = result["Upgrade" + pool] = panel_item(scores, upgrade)
        result["Joint" + pool] = conjunction(d, u)
    result["Gain"] = panel_item(scores, pairs["Gain"])
    result["WinGain"] = conjunction(result["DefaultAll"], result["Gain"])
    return result


def family(items, name):
    out = {"items": items, "versions": {}}
    for v in VERSIONS:
        raw = {k: item["p"][v] for k, item in items.items()}
        adj = holm(raw)
        passed = [k for k in items if adj[k] <= RULE["Alpha"] and items[k]["positive"]]
        out["versions"][v] = {"p": raw, "adjusted": adj, "pass": passed,
                              "count": len(passed)}
    robust = [k for k in items if all(k in out["versions"][v]["pass"] for v in VERSIONS[:2])]
    out["robust_fixed"] = {"pass": robust, "count": len(robust)}
    if name in HISTORY:
        # The historical complete-panel code has no extra sign gate.
        adj = out["versions"]["two_drop"]["adjusted"]
        passed = [k for k in items if adj[k] <= RULE["Alpha"]]
        out["historical"] = {"pass": passed, "count": len(passed)}
    if name.startswith(("Default", "Tuned", "Upgrade")):
        for mode in ("two", "fixed"):
            out["median_" + mode] = statistics.median(x["lead_" + mode] for x in items.values())
    return out


def grade(wins, median, deep, gains):
    a1 = wins >= RULE["MinWins"] and median >= RULE["MinLead"]
    a2 = gains >= RULE["MinHalf"]
    b = deep >= RULE["MinHalf"]
    return {"wins": wins, "median_lead": median, "deep_wins": deep,
            "A1": a1, "A2": a2, "B_deep_wins_ge4": b,
            "category": "A" if a1 and a2 else ("B" if b else "C")}


def decision(families, mode):
    view = "historical" if mode == "two" else "robust_fixed"
    gains = families["Gain"][view]["count"]
    answer = {"A2_mtrans_significant": gains}
    for case in ("Default", "Tuned"):
        a = families[case + "All"]
        deep = families[case + "Deep"][view]["count"]
        answer[case.lower()] = grade(a[view]["count"], a["median_" + mode], deep, gains)
    answer["final"] = max(answer[k]["category"] for k in ("default", "tuned"))
    return answer


def calculate(data):
    inputs = read_inputs(data)
    panels = {tag: build_panels(row) for tag, row in inputs.items()}
    families = {name: family({k: panels[k][name] for k in panels}, name)
                for name in PANELS}
    hist = decision(families, "two")
    fixed = decision(families, "fixed")
    both = all(hist[k]["B_deep_wins_ge4"] for k in ("default", "tuned"))
    return {"inputs": inputs, "families": families, "historical": hist,
            "fixed_check": fixed, "both_historical_deep_gates": both,
            "mixed_case_flag": hist["final"] == "B" and not both}


def check_values(result):
    """Derive every check cell independently from the input cells."""
    values = {}
    for name, fam in result["families"].items():
        for v, suffix in zip(VERSIONS, ("Fd", "Fu", "Td", "Tu")):
            values[name + suffix] = fam["versions"][v]["count"]
        values[name + "Robust"] = fam["robust_fixed"]["count"]
        if "historical" in fam:
            values[name + "Hist"] = fam["historical"]["count"]
        if "median_fixed" in fam:
            values[name + "MedianF"] = fam["median_fixed"]
            values[name + "MedianT"] = fam["median_two"]
    for case, key in (("Hist", "historical"), ("Fixed", "fixed_check")):
        for stage in ("default", "tuned"):
            values[case + stage.title()] = result[key][stage]["category"]
        values[case + "Final"] = result[key]["final"]
    return values


def audit(text):
    groups = fields(text)
    check_cells(groups["Rule"], RULE, "rule")
    result = calculate(groups["Input"])
    check_cells(groups["Report"], check_values(result), "reported cell")
    return result


def describe(result):
    print("Development panels | nominal one-sided thresholds | post hoc arithmetic audit")
    print("Panel          Hist  Fdrop Funfav Fboth Tdrop Tunfav   Median F / T")
    for name, fam in result["families"].items():
        counts = [fam["versions"][v]["count"] for v in VERSIONS]
        hist = fam.get("historical", {}).get("count", "-")
        med = (str(fam["median_fixed"]) + " / " + str(fam["median_two"])
               if "median_fixed" in fam else "-")
        print("{:<14} {:>4} {:>6} {:>6} {:>5} {:>5} {:>6}   {}".format(
            name, hist, counts[0], counts[1], fam["robust_fixed"]["count"],
            counts[2], counts[3], med))
    for mode in ("historical", "fixed_check"):
        d = result[mode]
        print(mode, "default", d["default"]["category"], "D08", d["tuned"]["category"],
              "lower", d["final"], "gain count", d["A2_mtrans_significant"])
    print("Both historical deep gates", result["both_historical_deep_gates"])
    print("All supplied check cells agree. Use --json for pair and benchmark details.")


def synthetic():
    """Artificial complete design. No experimental estimates or fixtures."""
    values = {}
    for slot in SLOTS:
        values[slot + "Name"] = "TOY" + slot
        for suffix in ("UndefinedF", "UndefinedT"):
            values[slot + suffix] = "0"
        score = dict.fromkeys(MODELS, 30.0)
        score.update(Tree=64.0, TreeTuned=64.5, MinusTrans=60.0,
                     Bestlrplus=63.0, Iekt=62.0, Akt=61.0, AktTuned=63.75,
                     SimplektTuned=64.75, BestlrplusFull=62.5)
        for name, val in score.items():
            values[slot + "Score" + name] = str(val)
        for group, ref, rivals in (("Default", "Tree", ORDER),
                                   ("Upgrade", "TreeTuned", ORDER + tuple(EXTRA.values())),
                                   ("Gain", "Tree", ("MinusTrans",))):
            for other in rivals:
                key = slot + group + other
                diff = score[ref] - score[other]
                values[key + "Lead"] = str(diff)
                values[key + "TailF"] = str(1700 if diff < 0 else (7 if other == "Sakt" else 0))
                values[key + "TailT"] = str(1600 if diff < 0 else 1)
    return values


def self_test():
    def rejected(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("invalid input accepted")

    def literal(group, data):
        return "".join("\\newcommand{\\AggregateAudit" + group + k + "}{" +
                       str(v) + "}\n" for k, v in data.items())

    require(holm({"a": .01, "b": .011, "c": .9}) == {"a": .03, "b": .03, "c": .9},
            "Holm running maximum")
    require(holm({"a": .025, "b": .025}) == {"a": .05, "b": .05}, "Holm equality")
    require(holm({"a": .8, "b": .9}) == {"a": 1, "b": 1}, "Holm cap")
    left = dict(x=.02, y=1., z=.001)
    right = dict(x=.02, y=.001, z=1.)
    merged = {k: max(left[k], right[k]) for k in left}
    require(holm(left)["x"] <= .05 and holm(right)["x"] <= .05 < holm(merged)["x"],
            "conjunction must precede adjustment")
    require(tails(2, 3, 12) == (.3, 6 / 13), "add-one and undefined draws")
    rejected(lambda: tails(1, 9, 9))
    rejected(lambda: tails(2, 8, 9))
    require(grade(5, 1., 4, 4)["category"] == "A", "inclusive gates")
    require(grade(5, .9999999999999999, 4, 4)["category"] == "B", "unrounded lead")
    require(grade(4, 2., 4, 4)["category"] == "B", "win count")
    require(grade(5, 2., 3, 3)["category"] == "C", "gain and deep counts")
    data = synthetic()
    result = calculate(data)
    fam = result["families"]
    require(result["historical"]["final"] == result["fixed_check"]["final"] == "A",
            "synthetic grade")
    require(fam["DefaultAll"]["median_two"] == 1.0, "pooled median")
    require(fam["UpgradeAll"]["robust_fixed"]["count"] == 0, "negative contrast")
    a = fam["DefaultAll"]["items"]["TOYA"]
    require(a["strongest"] == "Bestlrplus" and a["max_p_members"]["fixed_drop"] == ["Sakt"],
            "strongest and largest probability are distinct")
    require(fam["TunedAll"]["items"]["TOYA"]["replaced"] ==
            {"Bestlrplus": "BestlrplusFull"}, "all nomination")
    require(fam["TunedDeep"]["items"]["TOYA"]["replaced"] ==
            {"Akt": "AktTuned"}, "deep nomination")
    require(fam["TunedAll"]["items"]["TOYA"]["retained"] == ["Iekt"], "retention")
    stress = dict(data, AUndefinedF="130")
    disagree = calculate(stress)["families"]["DefaultAll"]
    require(disagree["versions"]["fixed_drop"]["count"] == len(SLOTS) and
            disagree["robust_fixed"]["count"] == len(SLOTS) - 1, "fixed intersection")
    # Deliberately conflicting point and tail data isolate the two sign rules.
    stress = dict(data, AScoreMinusTrans="64.0", AGainMinusTransLead="0.0")
    zero = calculate(stress)["families"]["Gain"]
    require("TOYA" in zero["historical"]["pass"] and
            "TOYA" not in zero["versions"]["two_drop"]["pass"], "extra sign gate")
    bad = dict(data)
    for slot in SLOTS:
        bad[slot + "UpgradeIektTailT"] = "1400"
    lower = calculate(bad)
    require(lower["historical"]["default"]["category"] == "A" and
            lower["historical"]["final"] == "C" and
            lower["fixed_check"]["final"] == "A", "lower of two grades")
    cells = check_values(result)
    doc = literal("Rule", RULE) + literal("Input", data) + literal("Report", cells)
    require(audit(doc) == audit("% dummy\n" + doc.replace("\n", " % note\n")) == result,
            "optional comments")
    rejected(lambda: audit(doc + doc))
    rejected(lambda: audit(doc + literal("Input", {"Unknown": 0})))
    rejected(lambda: audit(doc.replace("InputAScoreAkt", "Removed")))
    for key, token in (("AScoreAkt", "NaN"), ("AScoreAkt", "101"),
                       ("AScoreAkt", "61.1"), ("AScoreAkt", r"\input{x}"),
                       ("AName", "TOYB"), ("ADefaultAktTailF", "-1"),
                       ("ADefaultAktTailF", "0.5"), ("ADefaultAktTailT", "2001"),
                       ("AUndefinedT", "2000")):
        rejected(lambda: audit(doc.replace(literal("Input", {key: data[key]}),
                                           literal("Input", {key: token}))))
    rejected(lambda: audit(doc.replace(literal("Rule", {"MinWins": RULE["MinWins"]}),
                                       literal("Rule", {"MinWins": 1}))))
    rejected(lambda: audit(doc.replace(literal("Input", {"ADefaultAktTailT": "1"}),
                                       literal("Input", {"ADefaultAktTailT": "1500"}))))
    rejected(lambda: audit(doc.replace(literal("Report", {"HistFinal": "A"}),
                                       literal("Report", {"HistFinal": "B"}))))
    print("Synthetic checks passed. Gates, both resampling schemes, nominations,")
    print("order of operations, missing or malformed inputs and conflicting cells checked.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("macros", type=Path, nargs="?", help="literal companion TeX macro file")
    parser.add_argument("--json", action="store_true", help="full numerical audit on stdout")
    parser.add_argument("--self-test", action="store_true", help="run synthetic checks only")
    args = parser.parse_args()
    if (args.macros and args.self_test) or (not args.macros and args.json):
        parser.error("choose a TeX file with optional --json or the synthetic self-test")
    if args.macros is None:
        self_test()
        return
    try:
        result = audit(args.macros.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        describe(result)


if __name__ == "__main__":
    main()
