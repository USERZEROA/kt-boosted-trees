"""Post hoc first-component table and source hashes.

Pass the absolute path K/p5/firstkc/reports/A/firstkc_results.json to
render.py. Keep its firstkc_inputs.json sibling. A is the aggregate job ID.
The three panels show absolute and paired comparisons, contrasts between
trees, and seen versus unseen items. The accompanying note reports both
resampling schemes and undefined-draw rules.

In the same private CPU job T, change directory to K/p5/firstkc/tables/T
and invoke bash with the absolute path to the source file
p5/firstkc/compile.sh and argument firstkc_table. Set TMPDIR and TEXMFVAR to fresh
private scratch paths. Use Bash, pdfLaTeX with article, geometry and graphicx,
Poppler (pdftotext and pdfinfo), grep, cmp and coreutils. Require both
standalone and embedded output to pass before validate.py A T.
See scope.py for the private directory layout and execution order.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import HERE, DS, SHORT, info, sha, json, write

MODELS = {"akt":"AKT","simplekt":"simpleKT","sparsekt":"sparseKT","qdkt":"qDKT",
          "dkt":"DKT","sakt":"SAKT","dtransformer":"DTransformer","qdktb":"qdktb",
          "cokt":"CoKT","iekt":"IEKT","bestlrplus":"Best-LR+"}
PANELS = {"all":"All", "deep":"Deep", "lr":"LR", "direct":"Direct"}
ZH = {"all":"全体对手","deep":"深度对手","lr":"Best-LR+","direct":"直接用首知识点的六模型",
      "full_minus_first":"完整树减首知识点树（双侧）","first_minus_sh":"首知识点树减登记受限树（双侧）"}


def number(x, digits=2, signed=True):
    if x is None:
        return r"\mathrm{NA}"
    if abs(x) < 0.5 * 10**(-digits):
        return f"{0:.{digits}f}"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def interval(x, band):
    return number(x) + (r"\;[" + ",".join(number(z,signed=False) for z in band) + "]" if band else "")


def panel_value(v, label):
    a = v["panels"][label]
    if v["estimable"]:
        if label == "lr":
            band = a["opponents"]["bestlrplus"]["fixed"]["ci"]
        else:
            b = a["lead_band_simultaneous"]
            band = [b[k]["drop"] for k in ("lower","upper")]
    else:
        band = None
    return interval(a["lead"], band)


def mean(values):
    return sum(values) / len(values) if None not in values else None


def make_tex(data, digest, source):
    defs = [f"% M02 post hoc. Values and labels: firstkc_results.json SHA-256 {digest}",
            f"% firstkc_inputs.json SHA-256 {data['inputs_sha256']}",
            f"% render.py SHA-256 {sha(__file__)}",
            "% Standalone or input within a document using graphicx. Every numerical cell is generated.",
            r"\newif\ifFirstKCSolo",
            r"\ifdefined\thetable\else\FirstKCSolotrue\fi",
            r"\ifFirstKCSolo\def\FirstKCStart{\documentclass[11pt]{article}",
            r"\usepackage[margin=1in]{geometry}\usepackage{graphicx}\begin{document}}",
            r"\else\let\FirstKCStart\relax\fi\FirstKCStart"]
    body = []
    used = set()

    def macro(n, val, math=False):
        assert n.isalpha() and n not in used
        used.add(n)
        if math:
            val = r"\ensuremath{" + val + "}"
        defs.append(r"\newcommand{\FirstKC"+n+"}{"+str(val)+"}")
        return r"\FirstKC" + n + "{}"

    for name,value in (("Benchmarks",len(DS)),("Replicates",data["B"]),("Coverage",data["confidence"]),
                       ("Alpha",data["alpha"]),("Scale",100),("NFolds",len(data["datasets"][DS[0]]["facts"]["n_unseen"]))):
        macro(name,value)
    for label,key in PANELS.items():
        a = data["families"]["overall"][label]
        macro(key+"N",len(data["panels"][label]))
        for typ,title in (("fixed","Fixed"),("two","Two")):
            macro(key+title,len(a[typ+"_both"]))
            for rule,t in (("drop","Drop"),("unfav","Unfav")):
                macro(key+title+t,a["versions"][typ+"_"+rule]["n_pass"])
    for label,key in (("full_minus_first","FullDiff"),("first_minus_sh","RestrictedDiff")):
        a = data["families"]["overall"][label]
        for typ,title in (("fixed","Fixed"),("two","Two")):
            macro(key+title,len(a[typ+"_both"]))
    tables = [[],[],[]]
    for i,(ds,short) in enumerate(zip(DS,SHORT)):
        a = data["datasets"][ds]
        defs.append(f"% {ds} score.json SHA-256 {data['score_sources'][ds]['sha256']}")
        v = a["results"]["overall"]
        base = "Row" + chr(65+i)
        def cell(n,value,math=True):
            return macro(base+n,value,math)
        tag = cell("Name",short,False)
        p = data["families"]["overall"]["all"]
        ph = "/".join(number(p[k+"_max_adjusted"][ds],4,False) for k in ("fixed","two"))
        vals = [tag,cell("Auc",number(v["panels"]["all"]["a_auc"],signed=False)),
                cell("Model",MODELS[v["panels"]["deep"]["strongest"]],False),
                cell("Deep",panel_value(v,"deep")),cell("LR",panel_value(v,"lr")),cell("P",ph)]
        tables[0].append(" & ".join(vals)+r" \\")
        def direct(name):
            pair = v["contrasts"][name]["pair"]
            return interval(pair["D"],pair["fixed"]["ci"])
        vals = [tag,cell("Full",number(mean(v["folds"]["probe"]),signed=False)),
                cell("Restricted",number(mean(v["folds"]["probe:kc1"]),signed=False)),
                cell("FullDiff",direct("full_minus_first")),cell("RestrictedDiff",direct("first_minus_sh")),
                cell("Direct",panel_value(v,"direct"))]
        tables[1].append(" & ".join(vals)+r" \\")
        facts = a["facts"]
        vals = [tag,cell("UnseenShare",number(100 * mean(facts["n_unseen"]) / facts["n"],1,False))]
        for label,title in (("deep","Deep"),("lr","LR")):
            for s,code in (("seen","Seen"),("unseen","New")):
                vv = a["results"][s]
                vals.append(cell(title+code,panel_value(vv,label)))
        tables[2].append(" & ".join(vals)+r" \\")
    body.extend([r"\begin{table*}[tbp]\centering\footnotesize",
                 r"\caption{First-component tree on reused test learners (post hoc). Each interaction supplies its own first listed knowledge component, including for previously unseen items. All AUCs and differences are in points.}",
                 r"\label{tab:firstkc-posthoc}",
                 r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.01}"])
    titles = [
        r"A. First-component tree versus the original opponents",
        r"B. Comparisons with the full tree, the restricted tree and the first-component subgroup",
        r"C. First-component tree by item exposure in each training fold"]
    headings = [
        r"Data & First & Best deep & First $-$ best deep & First $-$ Best-LR+ & $p_{\rm all}$ (F/T) \\",
        r"Data & Full & Restr. & Full $-$ first & First $-$ restr. & First $-$ best of \FirstKCDirectN{} \\",
        r"Data & New (\%) & Deep, seen & Deep, new & Best-LR+, seen & Best-LR+, new \\"]
    for i,rows in enumerate(tables):
        body += [r"\par\smallskip\noindent\makebox[\linewidth][l]{\textit{"+titles[i]+r"}}\par\nobreak\smallskip",
                 r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}"+("lrlrrr" if i==0 else "lrrrrr")+r"@{}}\hline",
                 headings[i],r"\hline",*rows,r"\hline\end{tabular}}\par"]
    body.extend([r"\smallskip\begin{minipage}{\linewidth}\raggedright",
                 r"First and Restr.\ denote separate fits. Restr.\ uses a training-period catalogue and a shared unknown component. First retains the full tree's catalogue sources and recomputes similarities and principal components from singletons. Its timing and population features remain in place.",
                 r"\par\smallskip Paired \FirstKCCoverage{}\% intervals use \FirstKCReplicates{} learner resamples with \FirstKCNFolds{} fits fixed. Bands against the best model cover all opponents in that panel by Bonferroni. Other intervals are pairwise percentiles. Panel C shows first minus opponent. New items are absent from the fold's fitting rows. A point alone is descriptive.",
                 r"\par\smallskip F fixes the fits. T resamples learners and folds. Panel A reports the larger Holm-adjusted intersection--union $p$ under the two undefined-draw rules for each version. Across \FirstKCBenchmarks{} benchmarks, counts passing both rules at $\alpha=\FirstKCAlpha{}$ (F, T) were (\FirstKCAllFixed{}, \FirstKCAllTwo{}) against all \FirstKCAllN{}, (\FirstKCDeepFixed{}, \FirstKCDeepTwo{}) against the \FirstKCDeepN{} deep models, (\FirstKCLRFixed{}, \FirstKCLRTwo{}) against Best-LR+, and (\FirstKCDirectFixed{}, \FirstKCDirectTwo{}) against AKT, simpleKT, sparseKT, DKT, SAKT and DTransformer.",
                 r"\par\smallskip Two-sided difference counts (F, T) were (\FirstKCFullDiffFixed{}, \FirstKCFullDiffTwo{}) for full versus first and (\FirstKCRestrictedDiffFixed{}, \FirstKCRestrictedDiffTwo{}) for first versus restricted. Each family uses its own Holm adjustment. These post hoc counts do not enter the registered decision.",
                 r"\end{minipage}\end{table*}",
                 r"\ifFirstKCSolo\def\FirstKCStop{\end{document}}\else\let\FirstKCStop\relax\fi\FirstKCStop"])
    return "\n".join(defs+body)+"\n"


def make_note(data, digest):
    lines = ["# 首知识点树消融（post hoc）","",
             f"来源文件为 `firstkc_results.json`，SHA-256 为 `{digest}`。配套的 `firstkc_inputs.json` SHA-256 为 `{data['inputs_sha256']}`。以下均为原结果已读后在复用测试学习者上追加的探索性分析，原判定、计数和标题规则不变。",
             "", "## 总体配对结果", "",
             "|基准|新树 AUC 点|最强深度对手|新树减最强深度|新树减 Best-LR+|完整减新树|新树减登记受限|全体 Holm 后 p，固定 / 两层|",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    def ci(x):
        return f"{x['D']:+.3f} [{x['fixed']['ci'][0]:.3f}, {x['fixed']['ci'][1]:.3f}]"
    for ds,short in zip(DS,SHORT):
        v = data["datasets"][ds]["results"]["overall"]
        d, l = v["panels"]["deep"], v["panels"]["lr"]
        b = d["lead_band_simultaneous"]
        a = data["families"]["overall"]["all"]
        cells = [short, f"{d['a_auc']:.3f}", MODELS[d["strongest"]],
                 f"{d['lead']:+.3f} [{b['lower']['drop']:.3f}, {b['upper']['drop']:.3f}]",
                 ci(l["opponents"]["bestlrplus"]),ci(v["contrasts"]["full_minus_first"]["pair"]),
                 ci(v["contrasts"]["first_minus_sh"]["pair"]),
                 " / ".join(f"{a[t+'_max_adjusted'][ds]:.5f}" for t in ("fixed","two"))]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["","区间为固定拟合的配对 95% 区间。最强深度对手列使用面板内同时带，其余为未校正百分位区间。全体对手的 p 取同一重抽方式下两种处理各自做 Holm 后的较大值。各家族单独校正，未做跨家族联合校正。",
              "","## 两套抽样、两种未定义处理", "",
              "|比较|固定丢弃 / 不利|固定均过|两层丢弃 / 不利|两层均过|固定与两层分歧|",
              "|---|---|---|---|---|---|"]
    def names(seq):
        return "、".join(data["names"][d] for d in DS if d in seq) or "无"
    for label,zh in ZH.items():
        a = data["families"]["overall"][label]
        row = [zh]
        for t in ("fixed","two"):
            row += [" / ".join(str(a["versions"][t+"_"+k]["n_pass"]) for k in ("drop","unfav")),
                    f"{len(a[t+'_both'])}/{len(DS)}（{names(a[t+'_both'])}）"]
        row += [names(set(a["fixed_both"])^set(a["two_both"]))]
        lines.append("|"+"|".join(row)+"|")
    lines += ["", "前四项为单侧交并检验。末两项为双侧差异计数，方向见上表。各版的原始 p、Holm 后 p 和蒙特卡洛尾数精度警告均保留在 `tests.tsv`。", ""]
    for label,zh in ZH.items():
        a = data["families"]["overall"][label]
        lines.append("- "+zh+"在抽样尾数区间端点可能翻转的基准为 "+ "，".join(
            title+" "+names(a["versions"][ver]["mc_flip_possible"]) for ver,title in
            (("fixed_drop","固定丢弃"),("fixed_unfav","固定不利"),("two_drop","两层丢弃"),("two_unfav","两层不利")))+"。")
    lines += ["","## 同题不同首知识点与未见题","",
              "|基准|计分事件|首项与原题表首项不同|训练期全表未见事件|各折训练未见比例均值|见过题可推断|未见题可推断|",
              "|---|---:|---:|---:|---:|---|---|"]
    for ds,short in zip(DS,SHORT):
        f = data["datasets"][ds]["facts"]
        v = data["datasets"][ds]["results"]
        lines.append("|"+"|".join([short,str(f["n"]),str(f["n_static_disagreement"]),str(f["n_outside_train_valid"]),
                    f"{100*mean(f['n_unseen'])/f['n']:.2f}%"]+["是" if v[k]["estimable"] else "仅描述" for k in ("seen","unseen")])+"|")
    lines += ["","首项冲突按两个原文件中同一题号第一次出现的首项比较。训练期全表含验证折，逐折训练未见按该折训练行定义。两者不可互换。完整树减新树同时受到多知识点、静态映射冲突以及重新计算相似度和主成分的影响。新树减受限树同时改变题表来源、未知回退和部分位置的索引。两项差均不能单独识别某项机制的因果贡献。",
              "","按分层的逐对手差值、区间及两种未定义处理见 `paired.tsv`，逐折绝对值见 `absolute.tsv`，面板同时带和每层支持数见结果 JSON。新树与最强对手的身份按面板、基准和分层分别确定。"]
    return "\n".join(lines)+"\n"


def main():
    src = Path(sys.argv[1]).resolve()
    assert src.parent.parent == HERE / "reports" and src.parent.name.isdigit()
    assert src.name == "firstkc_results.json"
    data = json.loads(src.read_text())
    assert list(data["datasets"]) == list(DS) and sha(src.with_name("firstkc_inputs.json")) == data["inputs_sha256"]
    digest = sha(src)
    out = HERE / "tables" / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True,exist_ok=False)
    for n,content in (("firstkc_table.tex",make_tex(data,digest,src)),
                      ("结果说明.md",make_note(data,digest))):
        with (out/n).open("x",encoding="utf-8") as f:
            f.write(content)
    write(out/"table_sources.json",dict(**info(), results=digest, inputs=data["inputs_sha256"], renderer=sha(__file__),
                                        tex=sha(out/"firstkc_table.tex"), note=sha(out/"结果说明.md")))


if __name__ == "__main__":
    main()
