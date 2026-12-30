"""Post hoc scoring definitions and model groups. Imported by the score chain.

FROZEN identifies the historical analysis in the external kc manifest.
PUBLIC_FROZEN independently pins the shipped comparison, weighted AUC kernel
and extension sources. Only the named definitions are selected from p5_ext.py.
The registered command line and the supplementary seed procedure are excluded.
The copied definitions use SciPy for exact tail intervals. Report the two
resampling schemes and both undefined-draw rules separately.
See scope.py for the private directory layout and execution order.
"""
import ast
import hashlib
import io
import math
import os
import sys
import types
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scope import CODE, DS, sha, json

FROZEN = {
    "p5/p5_compare.py": "b3afb0bdad119d00e752031cdc2d2df19cd7cb5da284a46c8a7303d624220cf8",
    "ours/kt26_significance.py": "50b4255e3b6b6cd26caf02377dcebf94bc4069b2ef0c5e615d1306a8e8203053",
    "p5/p5_ext.py": "d63768af3e2d6724a4aa60b1ac3f2424120064a99a706b6713b93c4de4c74ca1",
}
PUBLIC_FROZEN = {
    "p5/p5_compare.py": "528ee686b2fae042aece22a200586e559c8372b290e148942ec75c8f748e46a6",
    "ours/kt26_significance.py": "499cc53d93533a43baff8604bd865e09beded8a36486a0f0f18cbab582c3b010",
    "p5/p5_ext.py": "09b69b8a57bb29fb63bf52f34d8d567b38db85c60c8c09bbe1654d8a4d5e791b",
}
assert {f: sha(CODE / f) for f in FROZEN} == PUBLIC_FROZEN
os.environ.pop("FREEZE_BEFORE", None)
sys.path.insert(0, str(CODE / "p5"))
import p5_compare as P
from kt26_significance import wauc

# 限定语法树中的定义，其余入口、默认读取列表和写日志代码均不执行。
NAMES = set("""sha256_bytes clean tails cp_interval os_bound summ holm1 comp item_max family
               wording XBench Subset fixed_pair two_pair compare iut_x estimable""".split())
ALPHA = P.ALPHA
VERS = ("fixed_drop", "fixed_unfav", "two_drop", "two_unfav")
src = CODE / "p5/p5_ext.py"
body = [n for n in ast.parse(src.read_text()).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES]
assert {n.name for n in body} == NAMES
ns = dict(globals())
exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)
X = types.SimpleNamespace(**{n:ns[n] for n in NAMES})
assert list(DS) == P.DS8 and len(P.ORDER) == 11 and len(P.OPP) == 11 and len(P.DEEP) == 10
B = 2000
FIRST = "posthoc_firstkc"
DIRECT = ["akt", "simplekt", "sparsekt", "dkt", "sakt", "dtransformer"]
PANELS = {"all": P.OPP, "deep": P.DEEP, "lr": ["bestlrplus"], "direct": DIRECT}
PAIRS = {"full_minus_first": ("probe", FIRST), "first_minus_sh": (FIRST, "probe:kc1")}
OLD = ["probe", "probe:kc1", *P.OPP]
ALL = [FIRST, *OLD]
STUDY = "post hoc，八个开发基准，复用测试学习者，未改变原判定"
