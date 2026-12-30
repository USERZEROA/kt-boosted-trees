"""Post hoc binding of the two original trees and eleven opponents.

After audit.py and check_v2.py, run inputs.py with no arguments. Supply the
historical kc manifest under K and all default-seed control predictions
listed by expected(). The no-time arm is excluded. Require complete coverage,
exact relative names, byte sizes and SHA-256. Record historical code identities
and the separate set used by this public copy in inputs.json.
See scope.py for the private directory layout and execution order.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import KIT, HERE, SRC, DS, sha, preflight, info, write, json
from protocol import P, OLD, FROZEN, PUBLIC_FROZEN, STUDY, B, PANELS, PAIRS, NAMES


def expected(m, ds, k):
    d, suffix = ds + "_gt70", f"test_fold{k}.npy"
    if m == "probe":
        return f"ours_results/gt/{d}_question_s_full_{suffix}"
    if m == "probe:kc1":
        return f"ours_results/p5/kc_restricted/{d}_question_p5_kc1_{suffix}"
    if m == "bestlrplus":
        return f"ours_results/gt_bestlr/{d}_question_bestlrplus_{suffix}"
    if m == "iekt":
        return f"ours_results/p5/iekt/plugin_pred/{d}_iekt_none_p5_{suffix}"
    assert m in P.SEQ9
    return f"ours_results/gt/plugin_pred/{d}_{m}_none_{suffix}"


def main():
    rel = "p5/manifests/p5x_manifest_kc.json"
    man = json.loads((KIT / rel).read_text())
    assert man["set"] == "kc" and man["q"] == "70" and not man["stop"]
    assert man["script_sha256"] == FROZEN["p5/p5_ext.py"]
    assert man["p5_compare_sha256"] == FROZEN["p5/p5_compare.py"]
    assert all(e["ds"] in DS and e["id"] in OLD + ["probe:nots"] for e in man["entries"])
    index = {(e["ds"],e["id"],e["fold"]):e for e in man["entries"]}
    assert len(index) == len(man["entries"])
    # 不读 NO_TS 文件，不扫描同目录其他实验。控制路径即使在原清单异常时也不能放宽。
    entries, missing = [], []
    for ds in DS:
        preflight(ds)
        for m in OLD:
            for k in range(5):
                e = index.get((ds,m,k))
                path = expected(m, ds, k)
                if e is None or not (KIT / path).is_file():
                    missing.append([ds,m,k,path])
                    continue
                assert e["path"] == path and e["kind"] == "pred" and e["q"] == "70"
                assert (KIT/path).stat().st_size == e["size"] and sha(KIT / path) == e["sha256"]
                entries.append(e)
    out = dict(**info(), label=STUDY, source=rel, original_sha256=sha(KIT / rel), code=FROZEN,
               public_code=PUBLIC_FROZEN, protocol=sha(SRC / "protocol.py"), audit=sha(HERE / "audit.json"), builder=sha(__file__),
               B=B, panels=PANELS, contrasts=PAIRS, functions=sorted(NAMES),
               entries=entries, missing=missing)
    write(HERE / "inputs.json", out)
    if missing:
        raise RuntimeError(f"缺少 {len(missing)} 份对照，详见输入清单")
    assert len(entries) == 520


if __name__ == "__main__":
    main()
