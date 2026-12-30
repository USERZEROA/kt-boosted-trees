#!/usr/bin/env python3
"""M11 path check, for reading only. Start with m11_gen.py.

Read the historical, digest-bound task description in private storage.
CoKT names are returned for the separate SH118 join in bind.py. IEKT names
must already match the default path. Treating these CoKT paths as ordinary
--extra inputs would apply the original cutoff to supplemental fits.
The function opens no predictions and cannot submit work or score models.
"""
import hashlib
import json

BINDING_SHA256 = "1dc2e5d2711d0275c201c586f6e418d13d501873d833e97d9b6838208f4aeb2b"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extra_entries(binding):
    if sha(binding) != BINDING_SHA256:
        raise SystemExit("m11_binding.json differs from the stamped record")
    with open(binding, encoding="utf-8") as f:
        rec = json.load(f)
    extra, n_iekt = [], 0
    for t in rec["tasks"]:
        ds, k, s = t["benchmark"], int(t["fold"]), int(t["seed"])
        if t["model"] == "cokt":
            want = f"ours_results/p5/cokt_seeds/plugin_pred/{ds}_gt70_cokt_none_p5_s{s}_test_fold{k}.npy"
            if t["expected_output"] != want:
                raise SystemExit(f"unexpected CoKT path in the binding: {t['expected_output']}")
            extra.append({"id": f"cokt:s{s}", "ds": ds, "fold": k, "path": want, "kind": "pred"})
        elif t["model"] == "iekt":
            want = f"ours_results/p5/iekt_seeds/plugin_pred/{ds}_gt70_iekt_none_p5_s{s}_test_fold{k}.npy"
            if t["expected_output"] != want:
                raise SystemExit(f"bound IEKT path is not the registered rel_path: {t['expected_output']}")
            n_iekt += 1
        else:
            raise SystemExit(f"unexpected model in the binding: {t['model']}")
    if len(extra) + n_iekt != rec["n_tasks"]:
        raise SystemExit("binding count mismatch")
    return extra
