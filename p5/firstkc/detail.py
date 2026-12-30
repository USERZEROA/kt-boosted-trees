"""Post hoc first-component contrasts and adjusted p-value macros.

Optional companion to render.py after aggregate.py. In a fresh private
CPU job use detail.py A, where A is the aggregate job ID from scope.py.
Check the paired input digest. Write firstkc_detail_macros.tex and its source
fingerprints under details/<job>. A through H follow DS. VsFull means full
minus first. VsRestricted means first minus restricted. Keep both fixed and
two-level intervals where estimable and report only points for small strata.
No inference is run. All values are transcribed from the same private summary.
"""
import sys
import os
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import HERE, DS, SHORT, sha, info, write

job = sys.argv[1]
assert job.isdigit()
root = HERE / "reports" / job
src = root / "firstkc_results.json"
data = json.loads(src.read_text())
assert list(data["datasets"]) == list(DS)
assert sha(root / "firstkc_inputs.json") == data["inputs_sha256"]
out = HERE / "details" / os.environ["SLURM_JOB_ID"]
out.mkdir(parents=True,exist_ok=False)
lines = [f"% M02 post hoc. firstkc_results.json SHA-256 {sha(src)}",
         f"% firstkc_inputs.json SHA-256 {data['inputs_sha256']}",
         f"% detail.py SHA-256 {sha(__file__)}",
         "% No table or text. A--H follow the same dataset order as firstkc_table.tex.",
         "% VsFull: registered full minus first. VsRestricted: first minus registered restricted.",
         "% CI macros use pairwise percentiles. Point-only cells failed the stratum support rule."]
names = []


def macro(n, v):
    assert n.isalpha() and n not in names
    names.append(n)
    lines.append(r"\newcommand{\FirstKCDetail" + n + r"}{\ensuremath{" + v + "}}")


def num(x):
    return f"{x:.2f}" if abs(x) >= 0.005 else "0.00"


for i,(ds,tag) in enumerate(zip(DS,SHORT)):
    key = chr(65+i)
    score = data["datasets"][ds]
    lines.append("% "+key+" = "+tag+"; score.json SHA-256 "+data["score_sources"][ds]["sha256"])
    for s,st in (("overall","Overall"),("seen","Seen"),("unseen","Unseen")):
        row = score["results"][s]
        for which,name in (("full_minus_first","VsFull"),("first_minus_sh","VsRestricted")):
            pair = row["contrasts"][which]["pair"]
            label = key+st+name
            if pair["D"] is None:
                continue
            macro(label,num(pair["D"]))
            if row["estimable"]:
                for ver,v in (("fixed","Fixed"),("two","Two")):
                    lo,hi = pair[ver]["ci"]
                    if lo is not None and hi is not None:
                        macro(label+v+"CI",f"[{num(lo)},{num(hi)}]")
    for p,n in (("all","All"),("deep","Deep"),("direct","Direct"),("lr","LR"),
                ("full_minus_first","VsFull"),("first_minus_sh","VsRestricted")):
        fam = data["families"]["overall"][p]
        for typ,t in (("fixed","Fixed"),("two","Two")):
            macro(key+n+t+"P",f"{fam[typ+'_max_adjusted'][ds]:.4f}")
path = out / "firstkc_detail_macros.tex"
with path.open("x",encoding="utf-8") as f:
    f.write("\n".join(lines)+"\n")
write(out/"detail_sources.json",dict(**info(),src=sha(src),renderer=sha(__file__),macros=sha(path),count=len(names)))
