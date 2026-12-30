"""M11 table-only layout helper for render.py. No external TeX input.

The source template contains placeholders only. Rendering substitutes the
audit-derived rows. The last pass changes pair delimiters, labels and
denominators while checking numerical order. No build or job is launched.
Read m11_gen.py for the scope of the original, completed analysis.
"""
import re

TEMPLATE = r"""\begin{table*}[tp]
\centering
\small
\caption{Seed sensitivity on reused test learners. The original analysis and the \MSeedExtension{} supplement use the same test-selected opponents. Counts are out of \MSeedTotal{} benchmarks.}
\label{tab:mseed}
\setlength{\tabcolsep}{\MSeedSep}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}
\hline
& \multicolumn{\MSeedCols}{c}{Original inputs} & \multicolumn{\MSeedCols}{c}{With eligible fits} \\
Comparison & Fixed & Robust & Two-level & Fixed & Robust & Two-level \\
\hline
%%UPPER%%
\hline
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize
Paired counts show passes after dropping undefined draws / counting them against the tree. Robust counts require both fixed-fit treatments to pass. \MSeedMatch{} compares panels at seed \MSeedZero{} and then averages AUC across observed seeds for the tree and its nominees. Each family uses \MSeedDraws{} draws and Holm adjustment across \MSeedTotal{} benchmarks at \(\alpha=\MSeedAlpha{}\). The joint test uses the largest one-sided \(p\) across the nominees and both extra seeds. The redraw uses the same sampled seed indices in every fold of a given model. It has no two-level estimate.
\end{minipage}
\par\medskip
\footnotesize
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcccc@{}}
\hline
Benchmark & Nominees & Folds & \MSeedReg{} & Joint & Joint \(p\), supplement \\
\hline
%%LOWER%%
\hline
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize
Folds, \MSeedReg{} and Joint give original / supplemented results. A matched fold has all required seeds. Y denotes a pass, N a complete comparison that did not pass, and M missing fits. The last column gives the joint test's fixed-fit Holm-adjusted \(p\) values in drop / adverse order. BLR denotes deterministic Best-LR+, reused across seeds.

\smallskip
\MSeedReg{} resamples seeds within folds for the tree and stochastic nominees. All other opponents retain seed \MSeedZero{}. The original and supplemented counts were \MSeedMainS{} and \MSeedSuppS{} for \MSeedReg{}, and \MSeedMainJoint{} and \MSeedSuppJoint{} for the robust joint test. Coverage of all \MSeedFolds{} matched folds was \MSeedMainComplete{} benchmarks originally and \MSeedSuppComplete{} with eligible fits.

\smallskip
\MSeedRule{} specified eligibility before nomination. The extra fits ran after the main results were read. A post hoc check traced \MSeedUsed{} of \MSeedFits{} fits to this table. Only the deep-model panel required the remaining \MSeedDeep{}. The \MSeedAbsent{} combinations outside the trigger list remain missing. The original decisions stand.
\end{minipage}
\end{table*}
"""


def pairs(m):
    return m[1]+'('+m[2]+', '+m[3]+')}'


def finalize(old):
    new=re.sub(r'(\\newcommand\{\\MSeed(?:\w+Row(?:Fixed|Two)|Bench[A-H]P)\}\{)([\d.]+)/([\d.]+)\}',pairs,old)
    new=re.sub(r'(\\newcommand\{\\MSeedBench[A-H](?:Folds|Reg|Joint)\}\{)([\dMYN]+)/([\dMYN]+)\}',
               lambda m:m[1]+m[2]+r'\(\,\to\,\)'+m[3]+'}',new)
    rows=[]
    for line in new.splitlines():
        if 'RowFixed{}' in line:
            fields=line.split(' & ')
            for i in (2,5):
                fields[i]+=r'/\MSeedTotal{}'
            line=' & '.join(fields)
        rows.append(line)
    new='\n'.join(rows)+'\n'
    new=new.replace('Paired counts show passes after dropping undefined draws / counting them against the tree.',
                    'Each pair gives the count after dropping undefined draws, then after counting them against the tree.')
    new=new.replace(r'Folds, \MSeedReg{} and Joint give original / supplemented results.',r'Arrows run from the original to the supplemented comparison.')
    new=new.replace("The last column gives the joint test's fixed-fit Holm-adjusted "+r'\(p\) values in drop / adverse order.',
                    r'The last column gives the joint Holm-adjusted \(p\) values for fixed fits in the same order as above.')
    new=new.replace('The redraw uses the same sampled seed indices in every fold of a given model. It has no two-level estimate.',
                    "Seed redraws use the same indices across folds within a model. No two-level estimate was computed for this row.")
    new=new.replace(r'The \MSeedAbsent{} combinations outside the trigger list remain missing.',
                    r'The \MSeedAbsent{} model--benchmark--seed--fold combinations outside the trigger list remain missing.')
    assert re.findall(r'\d+(?:\.\d+)?',old)==re.findall(r'\d+(?:\.\d+)?',new)
    assert new.count(r'/\MSeedTotal{}')==14 and new.count(r'\(\,\to\,\)')==24
    return new
