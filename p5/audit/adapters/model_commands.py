"""Print a model-specific command for a separate, authorized reconstruction.

This utility never submits or executes a fit. A prepared archive runtime,
authorized question-level inputs, configuration and the original device
requirements must be satisfied separately. Use fresh private destinations.
All protected launchers and their digest checks remain independent.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex

# (original source digest, public source digest), by role and entry.
PAIRS = {'backbone': ('2ace5719dfa2b5025f3ddc918cc2f0d4d45357bfee08a7131322395c17452f2f',
              'b515e3da1a9f9b24b618849f90f19c488845b84df1a3214cd57cb1d5c56b7474'),
 'backbone_grid': ('b3dd61de41231758997b62a9dedec1ea5ae06da50efb1e6a79aaef9d9c7d3529',
                   'c48eaf417b10a13b05f085c0b654eed4bc584b4e3ae599f1bea7b82a120e773c'),
 'backoff': ('1e6dc21e961d0a511ecfb57f1cdf77343f9b875dbc934d878a764c234cab4100',
             'd4e5c42a23eac19bdad94769165eb634eead3a5f65b9d1115ad653f41136098a'),
 'backoff_grid': ('c55a2ba2da64757c2326badc00889e470bbfc1ec98379c74ee38a646bb2115f8',
                  '0bcdbc5090ed46696671c65eb7a2c698c5259503b26b50b26a70bc22c342da42'),
 'retrieval': ('4c5dbfe7799c968ac8c30966bef0f2b4480aa07aa4bf2f1169bed0c1a73d8428',
               'f478c832eaa35f9a2adac2c92452858ac512183434a8922ff040df185beb3e9c'),
 'retrieval_grid': ('724e1a3a355f15d585cbf49944138517125a3b0f33bfb0a19215eec718c5e5ba',
                    '5173c05e83425e49a884fbb8b5a1a79af65ae4b766ccaa667dc203d26b98fe87'),
 'sampling': ('524d9b884405ddce899283878a4ee6a578541bc4de58c6ce25bcfe005c12dc70',
              '04000c51ee842840b84c3b7adbfaeacc744a1658ad848c2ec143bc6c10fa08cc'),
 'sampling_grid': ('ddb140861d51788b64adcf48fff240304ffbd0e49310ca3379d1e642ea6b3f8b',
                   'e33d546561586ab14f34a46100e335dd8b126bead11dcba77bbd3a68ea889c77'),
 'sequence': ('663c335378034b8d1993e6c7eaa832aa5dde7e5004c740b5fff569feb2261cd9',
              'c3a363ad13f5137aaa35badd60b9a1a0bdf42130b8f9a76526d82c4ea6d187a8'),
 'sequence_grid': ('242f0b041e19f4f6ebbd5e5de11071a383c8ff231d0e4463f228938613538247',
                   'f9b71d8fb117a6a505dce645bcb3003953aa7e8b978871842300819b0d66f285')}
ROUTES = {"akt":"backbone","simplekt":"backbone","sparsekt":"backbone","qdkt":"backbone",
          "dkt":"sequence","sakt":"sequence","dtransformer":"sequence",
          "qdktb":"backoff","cokt":"retrieval","iekt":"sampling"}
RATES = ("0.0001","0.0003","0.001")
DROPS = ("def","0.25","0.4")

def role(model, tuned):
    if model not in ROUTES:
        raise ValueError("unrecognized model")
    return ROUTES[model] + ("_grid" if tuned else "")

def validate(model, tuned, source_hash):
    key = role(model,tuned)
    if PAIRS[key][1] != source_hash:
        raise ValueError("digest of the script does not match the requested role")
    return key

def command(model, fold, entry, runtime, dataset, output, cache=None, rate=None, drop="def", eval_batch=None, network=None):
    tuned = rate is not None
    role(model,tuned)
    if fold not in range(5) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*",dataset):
        raise ValueError("invalid split")
    if (cache is not None) != (model=="cokt"):
        raise ValueError("use a separate cache only for the retrieval model")
    if (network is not None) != (model=="cokt"):
        raise ValueError("give the clone of the official network for the retrieval model only")
    if tuned and rate not in RATES:
        raise ValueError("unknown learning rate")
    if drop not in DROPS or (drop!="def" and (not tuned or model=="qdkt")):
        raise ValueError("inapplicable dropout")
    a = ["python","-I","-B",entry,runtime,dataset]
    if model=="cokt":
        a += [str(fold),"--peer_mode","causal","--cache",cache,"--cokt",network]
    else:
        a += [model,str(fold),"--prior","none"]
    a += ["--epochs","200","--patience","5","--seed","42","--save_pred","--out",output]
    if model=="iekt":
        a += ["--kinds","test"]
    if tuned:
        a += ["--lr",rate]
        if drop!="def":
            a += ["--dropout",drop]
        a += ["--tag","_lr"+rate+"_do"+drop]
    if eval_batch is not None:
        if eval_batch!=32 or model!="qdktb" or tuned:
            raise ValueError("evaluation override applies only to the specified default backoff runs")
        a = ["env", "EVAL_BS=32"] + a
    return a

def self_test():
    assert len(PAIRS)==10
    for model in ROUTES:
        for rate in (None,)+RATES:
            k = role(model,rate is not None)
            x,y = PAIRS[k]
            assert x!=y and all(re.fullmatch("[0-9a-f]{64}",s) for s in (x,y))
            assert validate(model,rate is not None,y)==k
            for bad in (x,"0"*64):
                try:
                    validate(model,rate is not None,bad)
                except ValueError:
                    continue
                raise AssertionError("unexpected digest accepted")
            cmd = command(model,0,"ENTRY","RUNTIME","toy","OUTPUT",
                          "CACHE" if model=="cokt" else None,rate,
                          network="CLONE" if model=="cokt" else None)
            assert cmd[cmd.index("--epochs")+1]=="200"
            assert ("--prior" in cmd)==(model!="cokt")
            assert ("--lr" in cmd)==(rate is not None)
            assert ("--kinds" in cmd)==(model=="iekt")
    assert command("qdktb",0,"ENTRY","RUNTIME","toy","OUTPUT",eval_batch=32)[:2]==["env","EVAL_BS=32"]
    try:
        command("iekt",0,"ENTRY","RUNTIME","toy","OUTPUT",eval_batch=32)
    except ValueError:
        pass
    else:
        raise AssertionError("unrelated override accepted")
    for m,f,r,d in [("unknown",0,None,"def"),("dkt",5,None,"def"),("qdkt",1,RATES[0],"0.25"),
                    ("sakt",1,None,"0.4"),("iekt",0,"0","def")]:
        try:
            command(m,f,"ENTRY","RUNTIME","toy","OUTPUT",None,r,d)
        except ValueError:
            continue
        raise AssertionError("unsupported command accepted")
    print("Synthetic dispatch, budget and rejection checks passed")

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--mapping",action="store_true")
    p.add_argument("--model",choices=sorted(ROUTES))
    p.add_argument("--fold",type=int)
    for name in ["entry","runtime","output","cache","cokt"]:
        p.add_argument("--"+name,type=Path)
    p.add_argument("--dataset")
    p.add_argument("--eval-batch",type=int,choices=[32],help="recorded default backoff override on Algebra, Bridge and ASSISTments 2012")
    p.add_argument("--rate",choices=RATES)
    p.add_argument("--drop",default="def",choices=DROPS)
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.mapping:
        print(json.dumps({"order":["original","public"],"routes":ROUTES,"digests":PAIRS},indent=2))
    else:
        if not all([a.entry,a.runtime,a.output,a.model,a.dataset]) or a.fold is None:
            p.error("supply entry, runtime, output, model, dataset and fold")
        if a.entry.is_symlink() or not a.entry.is_file() or a.entry.suffix!=".py":
            p.error("use an ordinary source file")
        for path in (a.output,a.cache):
            if path and (path.exists() or path.is_symlink()):
                p.error("choose unused private destinations")
        if a.cache and a.cache.resolve()==a.output.resolve():
            p.error("use distinct destinations")
        validate(a.model,a.rate is not None,hashlib.sha256(a.entry.read_bytes()).hexdigest())
        cmd = command(a.model,a.fold,str(a.entry.resolve()),str(a.runtime.resolve()),a.dataset,
                      str(a.output.resolve()),str(a.cache.resolve()) if a.cache else None,a.rate,a.drop,a.eval_batch,
                      str(a.cokt.resolve()) if a.cokt else None)
        print(shlex.join(cmd))
