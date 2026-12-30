"""Verify a manuscript rule crosswalk as text. Never execute the TeX input."""
import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_hash(value):
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None


def plain(value):
    return re.sub(r"\\([%_{}])", r"\1", value)


def parts(value, size):
    items = value.split("|")
    require(len(items) == size and all(items), "field count")
    return items


def clock(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def load(content):
    rows = {}
    pattern = re.compile(r"\\newcommand\{\\RulesAudit([A-Za-z]+)\}\{(.*)\}")
    for raw in content.decode("utf-8-sig").splitlines():
        if not raw.strip() or raw.startswith("%"):
            continue
        if raw in (r"\ifdefined\RulesAuditGuideScope\else", r"\fi"):
            continue
        match = pattern.fullmatch(raw)
        require(match, "unexpected record")
        name, value = match.groups()
        require(name not in rows and value, "empty or duplicate record")
        rows[name] = value
    return rows


def check(content, originals=None):
    rows = load(content)
    originals = {} if originals is None else originals
    groups = ("Guide", "Source", "Value", "Location", "Text", "Origin",
              "English", "Edge", "Mark", "Case", "Coverage")
    data = {group: {} for group in groups}
    for name, text in rows.items():
        group = next((g for g in groups if name.startswith(g)), None)
        require(group and name != group, "record type")
        data[group][name[len(group):]] = text
    for g in ("Source", "Text", "Value", "Edge", "Mark", "Case"):
        require(data[g], "missing group " + g)
    require(data["Text"].keys() == data["Origin"].keys() == data["English"].keys(),
            "missing source text, location or translation")
    require(data["Value"].keys() == data["Location"].keys(), "missing value or location")
    require(originals.keys() <= data["Source"].keys(), "unknown source")
    sources = {}
    for name, value in data["Source"].items():
        _, h = parts(value, 2)
        require(is_hash(h), "source digest format")
        if name in originals:
            require(digest(originals[name]) == h, "different original")
        sources[name] = h

    def verify(pos, text):
        fields = pos.split(",")
        require(len(fields) == 5 and fields[0] in sources, "unknown source position")
        key, line, start, count, token = fields
        require(all(re.fullmatch("[0-9]+", x) for x in (line, start, count)), "coordinate")
        ln, begin, size = map(int, (line, start, count))
        piece = text.encode("utf-8")
        require(ln > 0 and len(piece) == size and digest(piece) == token, "fragment mismatch")
        if key in originals:
            original = originals[key]
            require(original[begin:begin + size] == piece, "byte interval")
            require(original[:begin].count(b"\n") + 1 == ln, "line number")
        return key

    for name, value in data["Value"].items():
        verify(data["Location"][name], value)
    for name, value in data["Text"].items():
        verify(data["Origin"][name], plain(value))
    parent = {}
    for key, row in data["Edge"].items():
        kind, h, pos = parts(row, 3)
        require(is_hash(h) and kind in ("input", "embedded", "listed"), "edge")
        source = verify(pos, h)
        if kind == "input":
            require(key not in data["Mark"], "input marked as rule")
        else:
            require(sources.get(key) == h and key in data["Mark"], "rule link")
            parent[key] = (kind, source)
    require(parent.keys() == data["Mark"].keys(), "missing registry edge")
    bounds = {}
    for key, value in data["Mark"].items():
        modified, pos, bound, link = parts(value, 4)
        verify(pos, modified)
        verify(link, bound.split(" ")[-1])
        bounds[key] = clock(bound)
        require(clock(modified) <= bounds[key], "witness predates stated modification")
        kind, target = parent[key]
        if kind == "listed":
            require(target not in parent, "expected digest list")
    for name in parent:
        node = name
        seen = set()
        while parent[node][0] == "embedded":
            require(node not in seen, "cyclic witness")
            seen.add(node)
            target = parent[node][1]
            require(target in parent and bounds[target] == bounds[node], "inconsistent witness")
            node = target
    statuses = {"planned", "amended", "retrospective", "scored", "unavailable", "exploratory"}
    cases = {}
    for key, text in data["Case"].items():
        status, words, values, refs, rule, consequence = parts(text, 6)
        require(status in statuses, "unknown status")
        clause_keys, value_keys = words.split(","), values.split(",")
        require(set(clause_keys) <= data["Text"].keys(), "missing clause")
        require(set(value_keys) <= data["Value"].keys(), "missing value")
        for ref in refs.split(","):
            k, sep, num = ref.partition("@")
            require(sep and k in sources and re.fullmatch("[1-9][0-9]*", num), "citation")
            if k in originals:
                require(int(num) <= len(originals[k].splitlines()), "citation range")
        cases[key] = {"status": status, "clauses": clause_keys, "values": value_keys,
                      "pointers": refs.split(","), "condition": plain(rule), "effect": plain(consequence)}
    for k, row in data["Coverage"].items():
        panel, names, folds, base, old, new, peer, key, refs = parts(row, 9)
        require(panel in ("primary", "auxiliary") and key in cases, "coverage link")
        require(base == "base-pass" and old in ("missing", "outside-missing-set"), "prior evidence")
        require(new == ("reported-complete" if panel == "primary" else "not-specified-here"),
                "reported evidence scope")
        require(peer in ("strict-failed", "separate"), "retrieval status")
        require(set(refs.split(",")) <= set(cases[key]["pointers"]), "coverage citation")
        ends = folds.split(",")
        require(len(ends) == 2 and set(ends) <= set(cases[key]["values"]), "fold references")
        require(all(data["Value"][f].isdigit() for f in ends), "fold label")
        low, high = (int(data["Value"][f]) for f in ends)
        require(low <= high, "fold order")
        cases[key].setdefault("coverage", {})[k] = {
            "panel": panel, "models": names.split(","), "fold_interval": [low, high],
            "base": base, "original_isolation": old, "amended_isolation": new,
            "strict_retrieval": peer, "citations": refs.split(",")}
    return data, cases


def show(data, cases, key):
    require(key in cases, "case key")
    result = dict(cases[key])
    sources = {r.split("@")[0] for r in result["pointers"]}
    for field, body, where in (("clauses", "Text", "Origin"), ("values", "Value", "Location")):
        details = {}
        for name in result[field]:
            pos = data[where][name]
            source = pos.split(",")[0]
            sources.add(source)
            details[name] = {"text": plain(data[body][name]), "position": pos}
            if body == "Text":
                details[name]["translation"] = plain(data["English"][name])
        result[field] = details
    links = {}
    pending = list(sources)
    while pending:
        name = pending.pop()
        if name in data["Mark"] and name not in links:
            edge, mark = data["Edge"][name], data["Mark"][name]
            links[name] = {"digest_link": edge, "time_record": mark}
            other = edge.split("|")[-1].split(",")[0]
            sources.add(other)
            pending.append(other)
            sources.update(x.split(",")[0] for x in mark.split("|")[1::2])
    result["sources"] = {k: data["Source"][k] for k in sorted(sources)}
    result["witnesses"] = links
    return result


def self_test():
    # A toy document, another document quoting its hash, and an independent list.
    token, val = "演示 25%", "12"
    t = "2001-01-01 10:20:30"
    original = (token + "\r\n" + val).encode()
    leaf = digest(original)
    register = leaf.encode()
    branch = digest(register)
    witness = branch.encode()
    originals = {"Toy": original, "Index": register, "List": witness, "Date": t.encode()}

    def pos(k, n, offset, s):
        raw = s.encode()
        return f"{k},{n},{offset},{len(raw)},{digest(raw)}"

    record = {"Source" + k: k + "|" + digest(v) for k, v in originals.items()}
    times = "|".join([t, pos("Date", 1, 0, t), t, pos("Date", 1, 11, t[-8:])])
    record.update({"TextToy": token.replace("%", r"\%"), "EnglishToy": "example",
                   "OriginToy": pos("Toy", 1, 0, token), "ValueToy": val,
                   "LocationToy": pos("Toy", 2, len(original)-2, val),
                   "EdgeToy": "embedded|" + leaf + "|" + pos("Index", 1, 0, leaf),
                   "EdgeIndex": "listed|" + branch + "|" + pos("List", 1, 0, branch),
                   "MarkToy": times, "MarkIndex": times,
                   "CaseToy": "planned|Toy|Toy|Toy@2|example condition|example consequence",
                   "CoverageToy": "primary|example|Toy,Toy|base-pass|missing|reported-complete|separate|Toy|Toy@2"})

    def encode(d):
        return "".join("\\newcommand{\\RulesAudit" + k + "}{" + v + "}\n"
                       for k, v in d.items()).encode()

    b = encode(record)
    data, cases = check(b, originals)
    result = show(data, cases, "Toy")
    require(result["coverage"]["Toy"]["fold_interval"] == [12, 12], "fold coverage")
    require(result["clauses"]["Toy"]["text"] == token and len(result["witnesses"]) == 2,
            "positive control")
    bad = [
        (b + b, originals), (b + b"\\input{other}\n", originals),
        (encode(dict(record, TextToy="edited")), originals),
        (encode(dict(record, ValueToy="21")), originals),
        (encode(dict(record, LocationToy=pos("Toy", 2, 0, val))), originals),
        (encode(dict(record, OriginToy=pos("Toy", 2, 0, token))), originals),
        (encode(dict(record, CaseToy="planned|Missing|Toy|Toy@2|a|b")), originals),
        (encode(dict(record, CaseToy="planned|Toy|Toy|Toy@3|a|b")), originals),
        (encode(dict(record, EdgeToy=record["EdgeIndex"])), originals),
        (encode(dict(record, MarkToy=times.replace("2001", "2002"))), originals),
        (encode({k: v for k, v in record.items() if k != "MarkToy"}), originals),
        (b, dict(originals, Toy=original + b" ")),
        (encode(dict(record, CoverageToy=record["CoverageToy"].replace("primary", "auxiliary"))), originals),
        (encode(dict(record, CoverageToy=record["CoverageToy"].replace("Toy,Toy", "Toy,Other"))), originals),
    ]
    for example, supplied in bad:
        try:
            check(example, supplied)
        except ValueError:
            continue
        raise ValueError("negative control accepted")
    print("Synthetic check passed. Rejected controls:", len(bad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--check", type=Path, metavar="TEX")
    parser.add_argument("--case", metavar="KEY")
    parser.add_argument("--source", nargs=2, action="append", metavar=("KEY", "FILE"))
    args = parser.parse_args()
    if args.self_test:
        require(not args.case and not args.source, "self-test takes no files")
        self_test()
        return
    inputs = {}
    for key, path in args.source or []:
        require(key not in inputs, "duplicate source")
        inputs[key] = Path(path).read_bytes()
    data, cases = check(args.check.read_bytes(), inputs)
    if args.case:
        report = show(data, cases, args.case)
    else:
        report = {"counts": {k: len(v) for k, v in data.items()}, "cases": list(cases),
                  "originals_checked": sorted(inputs),
                  "scope": "Text consistency only. Signatures, event history and results are not verified."}
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
