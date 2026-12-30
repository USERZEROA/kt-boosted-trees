"""Exercise a digest-pinned IEKT adapter on invented sequences only.

--self-test checks the independent mask and key oracle with the standard
library. Full mode needs the study dependencies, the companion source
preparer and separately supplied approved code. Run in a fresh process.
The only export sink is a memory buffer. No data argument is accepted.
"""
import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import sys
import tempfile
import traceback

CODE = {'e33d546561586ab14f34a46100e335dd8b126bead11dcba77bbd3a68ea889c77': ('tuned',
                                                                      False,
                                                                      {'K': 'f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea',
                                                                       'K15': '9a603f03a6939e9b9a421bc9e3c5fd9b976b4b8c678b5fc9c88b37d876b803ba'}),
 '524d9b884405ddce899283878a4ee6a578541bc4de58c6ce25bcfe005c12dc70': ('default',
                                                                      False,
                                                                      {'K': '0f5c69b1909bbb7ad6288923003798a922fe2549664e0af2565aa8724b5bbd7a',
                                                                       'K15': '3d2f701215c8c83c5650e8fc53da351e2270e0bf2a113fc0c3586847823327ff'}),
 '04000c51ee842840b84c3b7adbfaeacc744a1658ad848c2ec143bc6c10fa08cc': ('default',
                                                                      False,
                                                                      {'K': 'f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea',
                                                                       'K15': '9a603f03a6939e9b9a421bc9e3c5fd9b976b4b8c678b5fc9c88b37d876b803ba'}),
 '9be58ff86a96a4014bdf8998efa7a4d2f40767f6180415cf307b557529d7c7a4': ('tuned',
                                                                      True,
                                                                      {'K': 'f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea',
                                                                       'K15': '9a603f03a6939e9b9a421bc9e3c5fd9b976b4b8c678b5fc9c88b37d876b803ba'}),
 'd1ef1b2a7081f9a07eac0666c792223883f40ab8505df4a93e1e3c5757b66029': ('default',
                                                                      True,
                                                                      {'K': 'f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea',
                                                                       'K15': '9a603f03a6939e9b9a421bc9e3c5fd9b976b4b8c678b5fc9c88b37d876b803ba'}),
 'ddb140861d51788b64adcf48fff240304ffbd0e49310ca3379d1e642ea6b3f8b': ('tuned',
                                                                      False,
                                                                      {'K': '0f5c69b1909bbb7ad6288923003798a922fe2549664e0af2565aa8724b5bbd7a',
                                                                       'K15': '3d2f701215c8c83c5650e8fc53da351e2270e0bf2a113fc0c3586847823327ff'})}
PREPARER = "26fbef1f858e8c7945000810e7a61a019b38081005640aff27f1378321d98ab7"
# Tuples encode fold, item ids, responses and shifted selection flags.
# Only the first input is context. Zero is included as an item and flag.
TRAIN = [(1, [1,2,3,4], [1,0,1,0], [1,1,1,1]),
         (2, [5,0,4,2,6,1], [0,1,0,1,0,1], [1,1,1,1,1,1])]
VALID = [(0, [6,2,1,5,3], [1,0,1,0,1], [1,1,0,-1,1]),
         (0, [1,4,3], [0,1,0], [1,1,1])]
TEST = [(-1, [2,4,0,6], [0,1,0,1], [1,-1,1,1]),
        (-1, [3,1,4,2,5,6], [1,0,0,1,0,1], [1,1,0,1,1,1])]
ROWS = {"train": TRAIN, "valid": VALID, "test": TEST}
ORACLE = {
    "train": [(0,1,0),(0,2,1),(0,3,0),(1,1,1),(1,2,0),(1,3,1),(1,4,0),(1,5,1)],
    "valid": [(0,1,0),(0,2,1),(0,4,1),(1,1,1),(1,2,0)],
    "test": [(0,2,0),(0,3,1),(1,1,0),(1,2,0),(1,3,1),(1,4,0),(1,5,1)],
}

def ensure(value, message):
    if not value:
        raise ValueError(message)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def validate_keys(split, entries):
    ensure(entries == ORACLE[split], "ordered keys or labels")
    ensure(len(set((r,t) for r,t,_ in entries)) == len(entries), "repeated key")

def selected(rows):
    return [(r,t,y[t]) for r,(_,q,y,s) in enumerate(rows)
            for t in range(1,len(q)) if y[t-1] != -1 and y[t] != -1 and s[t] != -1]

def concept(q):
    return [q % 4, (q + 1) % 4 if q % 2 == 0 else -1]

def pad(xs, value=-1):
    return xs + [value] * (6-len(xs))

def make(root):
    for name, records in (("fit", TRAIN + VALID), ("held", TEST)):
        with (root / (name+".csv")).open("x",newline="",encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["fold","questions","concepts","responses","selectmasks"])
            for fold,q,y,s in records:
                c = ["_".join(str(i) for i in concept(v) if i != -1) for v in q]
                writer.writerow([fold]+[",".join(map(str,pad(xs))) for xs in (q,c,y,s)])
    cfg = {"toy":{"dpath":str(root), "train_valid_file_quelevel":"fit.csv",
                  "test_file_quelevel":"held.csv","test_window_file_quelevel":"unused.csv",
                  "num_c":4,"num_q":7,"max_concepts":2,"input_type":["questions","concepts"]}}
    path = root / "config.json"
    path.write_text(json.dumps(cfg),encoding="utf8")
    return path

def self_test():
    for split, rows in ROWS.items():
        good = selected(rows)
        validate_keys(split,good)
        for bad in (good[:-1],good[::-1],good+[good[0]],[(0,0,0)]+good[1:]):
            try:
                validate_keys(split,bad)
            except ValueError:
                continue
            raise AssertionError("corrupt key sequence accepted")
    ensure([sum(qi != 0 for qi in q[:-1])+1 for _,q,_,_ in TRAIN] == [4,5], "length example")
    ensure([len(q) for _,q,_,_ in TRAIN] == [4,6], "padding example")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make(root)
        for name, want in [("fit",TRAIN+VALID),("held",TEST)]:
            with (root / (name+".csv")).open(encoding="utf8",newline="") as f:
                raw = list(csv.DictReader(f))
            ensure(len(raw)==len(want), "row count")
            for x,(fold,q,y,s) in zip(raw,want):
                ensure(int(x["fold"])==fold, "fold")
                for key,values in (("questions",q),("responses",y),("selectmasks",s)):
                    ensure(list(map(int,x[key].split(",")))==pad(values),key)
                codes = [[int(z) for z in part.split("_")] for part in x["concepts"].split(",")]
                ensure([v+[-1]*(2-len(v)) for v in codes]==pad([concept(k) for k in q],[-1,-1]),"concept")
    print("Synthetic mask, key, padding and rejection checks passed")

def stage(args, work):
    # Do not import from a checkout or copy caches. Only pinned files enter.
    prep = Path(__file__).resolve().with_name("prepare_runtime.py")
    ensure(digest(prep.read_bytes()) == PREPARER, "unrecognized source preparer")
    specs = runpy.run_path(str(prep))["specs"]
    lib = work / "runtime"
    (lib / "examples").mkdir(parents=True)
    for rel, _, want in specs(args.mode):
        src = args.runtime.resolve() / rel
        ensure(src.resolve()==src and src.is_file(), "linked or missing package source")
        content = src.read_bytes()
        ensure(digest(content)==want, "package digest " + rel)
        dest = lib / rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(content)
    ensure(not args.adapter.is_symlink(), "linked adapter")
    buf = args.adapter.read_bytes()
    key = digest(buf)
    ensure(key in CODE, "unrecognized adapter")
    kind, alias, helper_hashes = CODE[key]
    ensure(not args.override or kind=="tuned","override requires tuning entry")
    script = work / "entry.py"
    script.write_bytes(buf)
    names = {alias.asname:alias.name for node in ast.parse(buf).body if isinstance(node,ast.Import)
             for alias in node.names if alias.asname in ("K","K15")}
    ensure(set(names)==set(helper_hashes), "helper list")
    for name, module in names.items():
        ensure(module.isidentifier(), "module name")
        src = args.helpers.resolve() / (module+".py")
        ensure(src.resolve()==src and src.is_file(), "linked or missing helper")
        data = src.read_bytes()
        ensure(digest(data)==helper_hashes[name], "helper digest")
        (work / src.name).write_bytes(data)
    # The original support module also imports a small chain of helpers.
    # Discover its direct imports without importing it. Pin every file.
    nested = {ref.name for node in ast.parse((work/(names["K15"]+".py")).read_bytes()).body
              if isinstance(node,ast.Import) for ref in node.names
              if ref.asname and ref.asname.startswith("K") and ref.name not in names.values()}
    required = {
        "5f9b195642771e1ba46423e7d57ce694e92d7341f96f487e464359f4720b7039",
        "9970de9efb74a9d19be1be826e668284ff8e4668ff530e4018e885c8e0a83792",
        "f03636e5343205b297457b1d718947d4c9db3ca6d70136769e283f16bf9170b0",
        "1040a743f4ba57a12980b9690cc0c4eed31cc1a1110ad8482040684b40864c02",
    }
    seen = set()
    for module in sorted(nested):
        ensure(module.isidentifier(),"indirect import")
        src = args.helpers.resolve() / (module+".py")
        ensure(src.resolve()==src and src.is_file(),"linked or missing dependency")
        data = src.read_bytes()
        ensure(digest(data) in required,"indirect dependency digest")
        seen.add(digest(data))
        (work / src.name).write_bytes(data)
    ensure(not nested or seen==required,"incomplete indirect dependencies")
    return script, lib, kind, alias

def check_batch(d, idx, split):
    used = idx.tolist()
    ensure(sorted(used)==list(range(len(ROWS[split]))), "incomplete batch")
    for i,r in enumerate(used):
        _,q,y,s = ROWS[split][r]
        m = [j+1<len(q) for j in range(5)]
        sm = [v != -1 for v in pad(s)[1:]]
        ensure(d["masks"][i].tolist()==m and d["smasks"][i].tolist()==sm, "loader masks")
        for k,raw in [("qseqs",q),("rseqs",y)]:
            ensure(d[k][i].tolist()==pad(raw[:-1],0)[:5], "context")
            ensure(d["shft_"+k][i].tolist()==pad(raw[1:],0)[:5], "shift")
        c = pad([concept(v) for v in q],[-1,-1])
        ensure(d["cseqs"][i].tolist()==c[:-1] and d["shft_cseqs"][i].tolist()==c[1:], "component alignment")
    return used

def execute(args, work, state):
    os.environ.update(CUDA_VISIBLE_DEVICES="", EVAL_BS="128", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    script, lib, kind, alias = stage(args, work)
    config = make(work)
    import numpy as np
    import torch
    ensure(not torch.cuda.is_available(), "requires a CPU-only execution")
    torch.set_num_threads(1)
    sys.argv = [str(script),str(lib),"toy","iekt","0","--device","cpu","--data_config",str(config),
                "--prior","none","--epochs","1","--patience","5","--kinds","test","--save_pred",
                "--out",str(work/"out"),"--seed","42"]
    if args.override:
        sys.argv += ["--lr","0.0003","--dropout","0.25"]
    state.update(kind=kind, alias=alias, mode=args.mode, override=args.override)
    input_order = []
    exported = {}
    forwards = {}
    evals = {}
    steps = []
    def hash_arrays(arrays):
        dig = hashlib.sha256()
        for a in arrays:
            x = np.ascontiguousarray(a)
            dig.update(str((x.dtype.str,x.shape)).encode())
            dig.update(x.tobytes())
        return dig.hexdigest()
    def weights(opt, grad=False):
        vals = [p.grad if grad else p.detach() for group in opt.param_groups for p in group["params"]]
        arr = [x.detach().cpu().numpy() for x in vals if x is not None]
        ensure(arr and all(np.isfinite(a).all() for a in arr), "non-finite tensors")
        if grad:
            ensure(any(np.any(a) for a in arr),"zero gradients")
        return hash_arrays(arr)
    def profile(frame,event,result):
        name = frame.f_code.co_name
        if name not in ("iekt_batch","train_one_step","step","forward","evaluate"):
            return
        filename = frame.f_code.co_filename
        if name=="step" and filename.endswith("/optim/adam.py"):
            opt = frame.f_locals["self"]
            if event=="call":
                ensure(not steps and "before" not in state,"additional update")
                ensure(opt.param_groups[0]["lr"]==(0.0003 if args.override else 0.001),"learning rate")
                state["before"] = weights(opt)
                state["gradient"] = weights(opt,True)
            if event=="return":
                state["after"] = weights(opt)
                ensure(state["before"] != state["after"],"parameters unchanged")
                ensure(opt.state and all(float(s["step"])==1 for s in opt.state.values()),"optimizer state")
                steps.append(1)
                state["update"] = True
            return
        if event!="return" or result is None:
            return
        if name=="train_one_step" and filename.endswith("/models/iekt.py"):
            local = frame.f_locals
            ensure(local["process"] is False, "adapter processing")
            lengths = local["seq_num"].tolist()
            ensure(lengths == [[4,5][i] for i in input_order], "training lengths")
            ensure(result[0].size(0)==sum(lengths),"loss rows")
            ensure(torch.isfinite(result[1]).item(),"loss")
            state.update(loss=digest(result[1].detach().cpu().numpy().tobytes()),
                         train_lengths=sorted(lengths), train_available=[4,6])
            return
        if filename!=str(script):
            return
        local = frame.f_locals
        if name=="iekt_batch":
            d = local["d"]
            ensure(set(result)==({"cq","cc","cr","q","qseqs"} if alias else {"cq","cc","cr","q"}),"batch interface")
            ensure(torch.equal(result["q"],d["qseqs"]),"q mapping")
            if alias:
                ensure(torch.equal(result["qseqs"],result["q"]),"alias mismatch")
            for key,field in (("cq","qseqs"),("cc","cseqs"),("cr","rseqs")):
                want = torch.cat([d[field][:,:1],d["shft_"+field]],1)
                ensure(torch.equal(result[key],want),"batch mapping")
            ensure(result["cr"].dtype==torch.float32 and result["cc"].dtype==torch.int64,"dtype")
            if not input_order:
                input_order.extend(check_batch(d,frame.f_back.f_locals["idx"],"train"))
                for split in ROWS:
                    ds = frame.f_globals["DS"][split]
                    ensure(len(ds)==len(ROWS[split]),"split count")
                    # Reading fresh synthetic tensors does not iterate a loader or advance its RNG.
                    batched = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
                    check_batch(batched,torch.arange(len(ds)),split)
                    validate_keys(split,[(i,t+1,int(batched["shft_rseqs"][i,t])) for i,t in
                                         (batched["masks"] & batched["smasks"]).nonzero().tolist()])
                state["preprocessing"] = True
        elif name=="forward":
            split = local["split"]
            used = check_batch(local["d"],local["idx"],split)
            z,y,m,_ = result
            ensure(torch.equal(m,local["d"]["masks"] & local["d"]["smasks"]),"adapter mask")
            entries = [(used[i],t+1,int(y[i,t])) for i,t in m.nonzero().tolist()]
            validate_keys(split,entries)
            probs = torch.sigmoid(z)[m].cpu().numpy()
            ensure(np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all(),"range")
            if split in forwards:
                ensure(np.array_equal(probs,forwards[split]),"unstable seeded prediction")
            forwards[split] = probs
        elif name=="evaluate":
            split = local["split"]
            ensure(math.isfinite(result[0]) and 0<=result[0]<=1 and result[2]==len(ORACLE[split]),"validation")
            if split in evals:
                ensure(evals[split]==tuple(result[:3]),"seeded evaluation")
            evals[split] = tuple(result[:3])
            if split=="valid" and not local["keep"]:
                ensure(len(steps)==1,"validation order")
                state["validation"] = True
                state["valid_hash"] = hash_arrays([forwards[split]])
    save = np.save
    def sink(path, array, *rest, **kwargs):
        # Exercise the writer's real array and filename. Serialize in RAM only.
        split = next((s for s in ("valid","test") if Path(path).name==f"toy_iekt_none_{s}_fold0.npy"),None)
        ensure(split is not None and split not in exported,"output name or duplicate")
        ensure(array.shape==(4,len(ORACLE[split])),"export shape")
        validate_keys(split,list(zip(array[0].tolist(),array[1].tolist(),array[3].tolist())))
        ensure(np.array_equal(array[2],forwards[split]),"export probabilities")
        buf = io.BytesIO()
        save(buf,array,*rest,**kwargs)
        buf.seek(0)
        ensure(np.array_equal(np.load(buf,allow_pickle=False),array),"roundtrip")
        exported[split] = digest(buf.getvalue())
    cwd = Path.cwd()
    old_path = sys.path[:]
    np.save = sink
    sys.setprofile(profile)
    try:
        ns = runpy.run_path(str(script),run_name="__main__")
    finally:
        sys.setprofile(None)
        np.save = save
        os.chdir(cwd)
        sys.path[:] = old_path
        state["modules"] = {k:digest(Path(v.__file__).read_bytes()) for k,v in list(sys.modules.items())
                            if k in ("pykt.models.iekt","pykt.models.que_base_model","pykt.datasets.que_data_loader")}
    for module in ("pykt.models.iekt","pykt.models.que_base_model","pykt.datasets.que_data_loader"):
        ensure(Path(sys.modules[module].__file__).resolve().is_relative_to(lib),"import source")
    ensure(len(steps)==1 and state["preprocessing"] and state["validation"], "incomplete run")
    ensure(set(exported)=={"valid","test"} and set(evals)==set(exported),"missing split")
    ensure(ns["res"]["max_epochs"]==ns["res"]["epochs_run"]==1,"budget")
    if kind=="tuned":
        ensure(ns["res"]["tune_dropout"] == (0.25 if args.override else None), "dropout override")
    state.update(export=True, export_hash=exported, valid_keys=len(ORACLE["valid"]), test_keys=len(ORACLE["test"]))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    for field in ("runtime","adapter","helpers"):
        p.add_argument("--"+field,type=Path)
    p.add_argument("--mode",choices=("archive","upstream","tag","tag-cpu"))
    p.add_argument("--workspace",type=Path,help="new private directory to retain synthetic intermediates")
    p.add_argument("--override",action="store_true")
    a = p.parse_args()
    values = (a.runtime,a.adapter,a.helpers,a.mode)
    if a.self_test and not any(values) and not a.override and not a.workspace:
        self_test()
        return
    if a.self_test or not all(values):
        p.error("choose --self-test alone or specify the runtime, mode, adapter and helpers")
    state = dict.fromkeys(("preprocessing","update","validation","export"),False)
    try:
        if a.workspace:
            a.workspace.mkdir(mode=0o700)
        folder = contextlib.nullcontext(a.workspace) if a.workspace else tempfile.TemporaryDirectory()
        with folder as temp, contextlib.redirect_stdout(io.StringIO()):
            execute(a,Path(temp).resolve(),state)
    except Exception as exc:
        trace = traceback.extract_tb(exc.__traceback__)
        state["failure"] = {"type":type(exc).__name__, "message":str(exc).splitlines()[0][:180],
                            "where":[[Path(t.filename).name,t.name,t.lineno] for t in trace[-5:]]}
        print(json.dumps(state,sort_keys=True))
        raise SystemExit(1)
    print(json.dumps(state,sort_keys=True))

if __name__=="__main__":
    main()
