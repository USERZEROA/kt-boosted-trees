"""Result figures for Paper 5 (ablations, 2x2 design, plug-in gains, item-frequency strata).

Usage: python3 make_p5_figs.py <kit>/ours_results/p5 <out_dir>
Reads analysis/p5_s5.json, analysis/p5_s2.json, analysis/p5_s1.json and
analysis_ext/p5x_x_strata.json. Every panel shows differences in AUC points with their
intervals; no AUC level is plotted.
Writes fig_ablation.pdf, fig_2x2.pdf, fig_plugin.pdf and fig_strata.pdf. Needs pdflatex with newtx.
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
SERIES = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "D"]                      # secondary encoding for the categorical colours
INK, ZERO = "#333333", "#555555"

# Text width of the JEDM page, in inches. LaTeX sets the text, so that the fonts are those of the article.
WIDTH = (21.59 - 5.5) / 2.54
plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                     "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{times}\usepackage{amsmath}\usepackage{newtxmath}"})
plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def style(ax, xlabel):
    ax.axvline(0, color=ZERO, lw=0.9, zorder=1)
    ax.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(xlabel)


def ylabels(ax):
    n = len(BENCH)
    ax.set_yticks(range(n))
    ax.set_yticklabels([sh for sh, _ in BENCH][::-1])
    ax.set_ylim(-0.6, n - 0.4)


def forest(ax, rows, colour, marker, offset, label):
    """rows: list of (D, lo, hi) in BENCH order."""
    n = len(BENCH)
    for i, (d, lo, hi) in enumerate(rows):
        y = n - 1 - i + offset
        ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([d], [y], s=30, color=colour, marker=marker, edgecolors="white", linewidths=1.0,
                   zorder=4, label=label if i == 0 else None)


def contrast_rows(block):
    out = []
    for _, ds in BENCH:
        c = block["benchmarks"][ds]["contrast"]
        out.append((c["D"], c["ci"][0], c["ci"][1]))
    return out


def fig_ablation(s5, path):
    variants = [("mtrans", r"$-$trans"), ("mest", r"$-$est"), ("mcnt", r"$-$cnt"),
                ("mdif", r"$-$dif"), ("mpoptab", r"$-$poptab")]
    fig, axes = plt.subplots(1, len(variants), figsize=(WIDTH, WIDTH * 2.9 / 6.6), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, variants):
        forest(ax, contrast_rows(s5["full_minus_" + key]), SERIES[0], MARKERS[0], 0.0, None)
        style(ax, "")
        ax.set_title(title, fontsize=10, color=INK)
    ylabels(axes[0])
    fig.supxlabel("Full tree minus ablated tree, AUC points", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, backend="pgf")


def fig_pairs(blocks, labels, path, xlabel):
    fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * 3.2 / 5.4))
    offs = [0.15, -0.15]
    for k, (block, lab) in enumerate(zip(blocks, labels)):
        forest(ax, contrast_rows(block), SERIES[k], MARKERS[k], offs[k], lab)
    ylabels(ax)
    style(ax, xlabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=10,
              handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(path, backend="pgf")


def fig_strata(strata, path):
    layers = [("0", "never seen in training"), ("1-9", "seen 1--9 times"), (">=10", "seen at least 10 times")]
    fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * 3.4 / 5.6))
    offs = [0.22, 0.0, -0.22]
    for k, (key, lab) in enumerate(layers):
        bm = strata[key]["panels"]["all_cells"]["benchmarks"]
        rows = []
        for _, ds in BENCH:
            b = bm[ds]
            band = b["lead_band_simultaneous"]
            rows.append((b["lead"], min(band["lower"].values()), max(band["upper"].values())))
        forest(ax, rows, SERIES[k], MARKERS[k], offs[k], "Items " + lab.replace("--", "–"))
    ylabels(ax)
    style(ax, "Tree minus strongest opponent in the layer, AUC points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=10,
              handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(path, backend="pgf")


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    s5 = json.load(open(root / "analysis" / "p5_s5.json"))
    s2 = json.load(open(root / "analysis" / "p5_s2.json"))
    s1 = json.load(open(root / "analysis" / "p5_s1.json"))
    strata = json.load(open(root / "analysis_ext" / "p5x_x_strata.json"))["m7"]
    fig_ablation(s5, out / "fig_ablation.pdf")
    fig_pairs([s2["pop_gain_lr"], s2["pop_gain_tree"]],
              ["Logistic regression", "Tree"], out / "fig_2x2.pdf",
              "Gain from adding the sixteen transition columns, AUC points")
    fig_pairs([s1["gain_G_akt"], s1["gain_G_simplekt"]],
              ["AKT", "simpleKT"], out / "fig_plugin.pdf",
              "Backbone with head minus backbone alone (G), AUC points")
    fig_strata(strata, out / "fig_strata.pdf")


if __name__ == "__main__":
    main()
