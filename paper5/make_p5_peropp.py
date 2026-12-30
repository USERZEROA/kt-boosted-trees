"""Per-opponent table and main lead figure for Paper 5, generated from p5_main.json and p5x_x_main.json.

Usage: python3 make_p5_peropp.py <p5_main.json> <out_dir> [<p5x_x_main.json>]
Writes <out_dir>/peropp_table.tex (longtable, appendix app:peropp; with the third argument also the
fixed-fit columns and the simultaneous-band table from main_fixed.all_cells) and
<out_dir>/fig_main_lead.pdf (figure fig:main). Values are rounded once from the
unrounded JSON values: AUC points (leads) to two decimals, p values to three significant digits.
The figure needs pdflatex with newtx.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BENCH = [("AS17", "assist2017"), ("ALG05", "algebra2005"), ("AS09", "assist2009"),
         ("NIPS34", "nips_task34"), ("EdNet", "ednet"), ("AS12", "assist2012"),
         ("BRI06", "bridge2algebra2006"), ("XES", "xes3g5m")]
NAME = {"akt": "AKT", "simplekt": "simpleKT", "sparsekt": "sparseKT", "qdkt": "qDKT",
        "dkt": "DKT", "sakt": "SAKT", "dtransformer": "DTransformer", "qdktb": "qdktb",
        "cokt": "CoKT", "bestlrplus": "Best-LR+", "iekt": "IEKT"}
BLUE, GREY, INK = "#257de0", "#8a8a8a", "#333333"
# Text width of the JEDM page, in inches. LaTeX sets the text, so that the fonts are those of the article.
WIDTH = (21.59 - 5.5) / 2.54
plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                     "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{times}\usepackage{amsmath}\usepackage{newtxmath}"})


def f2(x):
    r = "%.2f" % x
    if r == "-0.00":
        r = "0.00"
    return "$%s$" % r if r.startswith("-") else r


def p3(x):
    return "%#.3g" % x


def fixed_cols(x, ds, name):
    """Fixed-fit interval and the larger of the two one-sided p values (undefined replicates dropped / unfavourable)."""
    if x is None:
        return ""
    f = x[ds]["opponents"][name]["fixed"]
    p = max(f["pos"]["p_drop"], f["pos"]["p_unfav"])
    return r" & [%s, %s] & %s" % (f2(f["ci"][0]), f2(f["ci"][1]), p3(p))


def band_table(m, x):
    out = [r"\begin{table}[h]\centering\small",
           r"\caption{Lead over the strongest opponent $\cstar$ with the fixed-fit 95\% simultaneous band "
           r"(two-sided, Bonferroni over the eleven opponents; the wider of the two treatments of undefined replicates). "
           r"Generated from \texttt{p5x\_x\_main.json} by \texttt{make\_p5\_peropp.py}.}\label{tab:peropp-band}",
           r"\begin{tabular}{llrl}", r"\toprule", r"Benchmark & $\cstar$ & Lead & Simultaneous band \\", r"\midrule"]
    for sh, ds in BENCH:
        b, xb = m["all_cells"]["benchmarks"][ds], x[ds]
        band = xb["lead_band_simultaneous"]
        lo, hi = min(band["lower"].values()), max(band["upper"].values())
        out.append(r"%s & %s & %s & [%s, %s] \\" % (sh, NAME[b["strongest"]], f2(b["lead"]), f2(lo), f2(hi)))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def table(m, x=None):
    allc, unread = m["all_cells"]["benchmarks"], m["unread_cells"]["benchmarks"]
    head = r"Benchmark & Opponent & Lead & 95\% interval & $p$" + (
        r" & Fixed-fit interval & $p_{\text{fixed}}$" if x is not None else "") + r" \\"
    fixcap = (r"Fixed-fit interval and $p_{\text{fixed}}$: the same contrast with the five fits held fixed "
              r"(\texttt{p5x\_x\_main.json}); $p_{\text{fixed}}$ is the larger of the two one-sided $p$ values "
              r"under the two treatments of undefined replicates, before any correction. ") if x is not None else ""
    out = [r"{\small",
           r"\begin{longtable}{llrlr" + ("lr" if x is not None else "") + "}",
           r"\caption{Tree against every opponent (G, $q=0.7$, seed 0; registered two-level bootstrap). "
           r"Lead: tree minus opponent in AUC points with "
           r"95\% percentile interval (pairwise, unadjusted); $p$: one-sided $p$ for a positive lead, before any "
           r"correction. $^{\ast}$strongest opponent $\cstar$; $^{\dagger}$cell not reported in the earlier benchmark study "
           r"(unread-cells version). The deep-only version uses the same contrasts without Best-LR+. "
           + fixcap +
           r"Generated from \texttt{p5\_main.json} by \texttt{make\_p5\_peropp.py}.}\label{tab:peropp}\\",
           r"\toprule", head, r"\midrule",
           r"\endfirsthead",
           r"\toprule", head, r"\midrule",
           r"\endhead"]
    for k, (sh, ds) in enumerate(BENCH):
        b = allc[ds]
        first = True
        opps = sorted(b["opponents"].items(), key=lambda kv: kv[1]["contrast"]["D"])
        for name, o in opps:
            c = o["contrast"]
            mark = ""
            if name == b["strongest"]:
                mark += r"$^{\ast}$"
            if name in unread[ds]["opponents"]:
                mark += r"$^{\dagger}$"
            lab = sh if first else ""
            out.append(r"%s & %s%s & %s & [%s, %s] & %s%s \\" % (
                lab, NAME[name], mark, f2(c["D"]), f2(c["ci"][0]), f2(c["ci"][1]),
                p3(c["p_pos"]), fixed_cols(x, ds, name)))
            first = False
        if k < len(BENCH) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{longtable}}", ""]
    if x is not None:
        out.append(band_table(m, x))
    return "\n".join(out)


def figure(m, path):
    allc = m["all_cells"]["benchmarks"]
    plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * 3.4 / 6.0))
    n = len(BENCH)
    for i, (sh, ds) in enumerate(BENCH):
        y = n - 1 - i
        b = allc[ds]
        others = [o["contrast"]["D"] for k, o in b["opponents"].items() if k != b["strongest"]]
        ax.scatter(others, [y] * len(others), s=16, color=GREY, alpha=0.7, linewidths=0, zorder=2, label="Lead over each other opponent" if i == 0 else None)
        lo, hi = b["lead_ci"]
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=5)
        ax.scatter([b["lead"]], [y], s=40, color=BLUE, edgecolors="white", linewidths=1.0, zorder=6,
                   label=r"Lead over strongest opponent $c^{\ast}$ (95% interval)" if i == 0 else None)
    ax.axvline(0, color="#555555", lw=0.9, zorder=1)
    ax.axvline(1.0, color="#999999", lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(1.0, n - 0.35, " 1.0-point threshold", color=INK, fontsize=10, va="bottom", ha="left")
    ax.set_yticks(range(n))
    ax.set_yticklabels([sh for sh, _ in BENCH][::-1])
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlabel("Tree minus opponent, AUC points")
    ax.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=10,
              handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(path, backend="pgf")


def main():
    m = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    x = None
    if len(sys.argv) > 3:
        x = json.load(open(sys.argv[3]))["main_fixed"]["all_cells"]["benchmarks"]
    (out / "peropp_table.tex").write_text(table(m, x), encoding="utf-8", newline="\n")
    figure(m, out / "fig_main_lead.pdf")


if __name__ == "__main__":
    main()
