"""Post hoc position-specific lookup for conflicting first components.

Run row_source.py in place of fit.py for the conflict group. In a new private
directory, derive the seven checked modules and a fit driver. Map current and
historical positions to their own singleton vectors. Append missing singletons
in numeric order without adding interactions. Keep question keys for difficulty,
repeats and transitions. Use the same caller with synthetic inputs in check_v2.
Each textual anchor below has an exact expected multiplicity.
See scope.py for the private directory layout and execution order.
"""
import difflib
import os
import runpy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import DS, CODE, SRC, HERE, PUBLIC, info, sha, preflight, write


def sub(s, old, new, count=1):
    if s.count(old) != count:
        raise RuntimeError("源码锚点与预期不同 " + old)
    return s.replace(old, new)


def translate(name, s):
    # 保持原题号、各表的键、题目难度、历史与邻居顺序。只替换题目相似度和 PCA 的行索引。
    uses = {"kt7_semantic.py": (2, 1), "kt8_rich.py": (2, 2),
            "kt9_rich2.py": (1, 1), "kt14_pairs2.py": (1, 1)}
    if name in uses:
        t, j = uses[name]
        s = sub(s, "gq[qt]", "gq[c[t]]", t)
        s = sub(s, "gq[q[j]]", "gq[c[j]]", j)
        assert "gq[q" not in s
    if name == "kt12b_generic.py":
        # 保留原静态表和行序。对于只在同题其他行出现、静态表遗漏的首 KC，
        # 补齐没有对应向量的单元素集合。补行仅供相似度和 PCA，不产生训练事件或真实题号。
        s = sub(s, "qk = {}", "qk = {}\nall_first = set()")
        old = '            if q != "-1" and c != "-1" and int(q) not in qk:'
        s = sub(s, old, '''            if q != "-1" and c != "-1":
                assert "_" not in c
                all_first.add(int(c))
''' + old)
        s = sub(s, "nq_seen = max(qk) + 1", '''extra_first = sorted(all_first - {v[0] for v in qk.values()})
for idx, c0 in enumerate(extra_first, start=max(qk)+1):
    qk[idx] = (c0,)
print("supplementary singleton vectors", len(extra_first), flush=True)
nq_seen = max(qk) + 1''')
        s = sub(s, '    K7.GQ = m', '''    K7.GQ = np.array([sets.get((z,), sets[()]) for z in range(ncon)], np.int64)
    assert all(G[K7.GQ[z], z] == 1 and G[K7.GQ[z]].sum() == 1 for z in all_first)''')
    return s


def derive(work, ds):
    work.mkdir(parents=True, exist_ok=False)
    patch = []
    outputs = {}
    for rel in PUBLIC:
        out = work / rel
        out.parent.mkdir(exist_ok=True)
        orig = (CODE / rel).read_text()
        changed = translate(out.name, orig)
        compile(changed, rel, "exec")
        with out.open("x", encoding="utf-8") as f:
            f.write(changed)
        patch += difflib.unified_diff(orig.splitlines(True), changed.splitlines(True),
                                      fromfile="public/" + rel, tofile="posthoc/" + rel)
        outputs[rel] = sha(out)
    # 使用同一训练入口及核对。改动仅为查表分支断言和导入、执行路径。
    src = (SRC / "fit.py").read_text()
    new = sub(src, 'assert not a["first_conflicts"]', 'assert a["first_conflicts"] > 0')
    new = sub(new, 'CODE / "p5', 'Path(__file__).resolve().parent / "p5', 2)
    # run_path 的本地模块搜索路径保留 scope.py 的根目录。
    new = sub(new, "    sys.argv = argv", '''    assert Path(variant.__file__).resolve() == Path(argv[0])
    assert Path(variant.K14.__file__).resolve().parent == Path(__file__).resolve().parent / "ours"
    sys.argv = argv''')
    new = sub(new, "    # kt12b 按题号缓存该题最早出现的 KC 集。先验证这一缓存与每行首 KC 相同。",
              "    # 同题首 KC 冲突时通过每个位置的 c 数组查表。")
    with (work / "run.py").open("x", encoding="utf-8") as f:
        f.write(new)
    patch += difflib.unified_diff(src.splitlines(True), new.splitlines(True),
                                  fromfile="posthoc/fit.py", tofile="posthoc/run.py")
    with (work / "changes.diff").open("x", encoding="utf-8") as f:
        f.writelines(patch)
    outputs.update({p: sha(work / p) for p in ("changes.diff", "run.py")})
    write(work / "derived.json", dict(**info(), ds=ds, source=sha(__file__),
                                      template=sha(SRC / "fit.py"), output=outputs))


if __name__ == "__main__":
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert 0 <= i < 40
    ds = DS[i // 5]
    assert preflight(ds)["first_conflicts"] > 0
    work = HERE / "derived" / os.environ["SLURM_JOB_ID"]
    derive(work, ds)
    runpy.run_path(str(work / "run.py"), run_name="__main__")
