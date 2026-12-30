# Boosted Trees Versus Knowledge Tracing

Analysis scripts, recorded package versions and the supplementary record for the paper *Boosted Trees Versus Knowledge
Tracing*. The paper compares a gradient-boosted tree with eleven opponents for knowledge tracing (ten deep models and
Best-LR+) when every model is fitted on records ordered before a common cut-off and scored on held-out learners' later
records.

Main result: the tree beat all eleven opponents on 7 of 8 benchmarks, with a median lead of 1.26 AUC points. It kept 4
wins when three restrictions on its item information were imposed together and won on 4 benchmarks when AUC was computed
within learners (exploratory). Scoring only the first response at each timestamp lowered the lead on XES3G5M from 1.41 to
0.35 points (post hoc). The test on a held-out course, DBE-KT22, was inconclusive.

![Lead of the tree over the strongest opponent on eight benchmarks and on DBE-KT22](docs/figure1.png)

Figure 1 of the paper: the tree's lead over the strongest opponent, in AUC points.

The repository holds no learner-level data, predictions or trained models. Aggregate numbers are included only where a
check or a table needs them (`manuscript/`, `results/`).

## Quick start

    python -I -B run_checks.py
    python -I -B run_checks.py --numpy

Run both from the root of the repository. The first command needs Python 3.12 and nothing else. It compares the scripts with their
digest, recomputes win counts, medians and tables of the paper from the number files in `manuscript/`, and runs the
self-tests on synthetic input. The second adds the checks that need NumPy, SciPy, pandas and scikit-learn
(`environment/requirements-cpu.txt`). Each line reports PASS, FAIL or SKIP; SKIP names the missing package. Both commands
finish in under a minute.

We ran them with Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1 and scikit-learn 1.9.1: 41 checks passed in the
first and 59 in the second. `--all` starts eight more tests that need PyTorch, Numba or XGBoost. With PyTorch 2.11.0,
Numba 0.68.1 and XGBoost 3.4.1 on eight CPU threads all 67 passed, in 27 minutes.

## Contents

| Path | Content |
|---|---|
| `supplementary_record.pdf` | Sections S1 to S11 cited in the paper: registration record, log of changes and deviations, DBE-KT22 eligibility and order of events, internal codes, further tables, simulation error, reconstruction |
| `TABLES_AND_FIGURES.md` | The script behind every table and figure of the paper and the record |
| `environment/` | Recorded package versions, CPU and GPU side |
| `manuscript/` | TeX macro files with numbers of the manuscript, read by the checks |
| `results/` | DBE-KT22: AUC, lead, interval and p value for each opponent (aggregates) |
| `ours/` | Scripts that prepare and score a benchmark, the global time split, the tree's features and fit, Best-LR+, the harness for the sequence models, the plug-in head |
| `p5/` | The paired comparison (`p5_compare.py`), the further analyses (`p5_ext.py`), tree variants (`kt14p5_var.py`), retuning, seeds |
| `p5/firstkc/` | The tree that reads the first knowledge component only |
| `p5/s9/` | The DBE-KT22 workflow, for users authorised by the Australian Data Archive |
| `p5/audit/` | Post hoc checks, one folder per question |
| `paper5/` | Figures 3 to 7. The scripts need `pdflatex` with the newtx fonts |
| `licenses/` | pyKT's licence |
| `docs/` | Figure 1 of the paper, shown above |

Comments in the scripts carry codes of the analysis plan and of its checks (SH, AC, M, N, r and fix numbers). They only
matter for tracing a change; Table S5 of the record explains the ones the paper relies on.

Some scripts contain Chinese text that we did not translate. In `p5/firstkc/` and `p5/m11/` it is in comments, error
messages, table headers and names of JSON fields. [`p5/firstkc/README.md`](p5/firstkc/README.md) and
[`p5/m11/README.md`](p5/m11/README.md) translate the headers and the fields. `p5/p5_ext.py` writes its sentences in
Chinese and in English. In `p5/s9/`, 修 with a number is an item of the revision plan, and 甲, 乙
and 丙 are parts (a), (b) and (c) of a section of an amendment. `manuscript/rules_macros.tex` quotes the registered rules
in Chinese and gives an English version of each.

## Prepare a benchmark

You need Linux, Git and Python 3.12. The commands start in the root of the repository and take ASSISTments 2017 as the example. `WORK`
is a new directory and `OUT` an existing one, both outside the repository.

    WORK=/path/to/work
    OUT=/path/to/results
    DATA=$WORK/pykt/data
    python3.12 -m venv $WORK/env && . $WORK/env/bin/activate
    pip install -r environment/requirements-gpu.txt

    # pyKT at the commit of the study. The script makes its four one-line changes and checks every file
    git clone https://github.com/pykt-team/pykt-toolkit $WORK/checkout
    git -C $WORK/checkout checkout ccbaf37b07e3e7ff7b2415475b2faacb967d54ea
    python -I -B p5/audit/adapters/prepare_runtime.py --mode archive --source $WORK/checkout --dest $WORK/pykt
    cp $WORK/checkout/examples/data_preprocess.py $WORK/pykt/examples/
    cp -r $WORK/checkout/configs $WORK/pykt/
    mkdir -p $DATA/assist2017

Put the raw file `anonymized_full_release_competition_dataset.csv` into `$DATA/assist2017/` and go on with

    # pyKT's conversion and split of the learners. int_times.py writes times such as 778000.0 as 778000 for pyKT's loaders
    (cd $WORK/pykt/examples && PYTHONPATH=.. TZ=EST5EDT,M3.2.0,M11.1.0 python data_preprocess.py --dataset_name assist2017)
    python -I ours/int_times.py $DATA/assist2017

    # cut the fitting and validation rows at the 0.7 quantile of the recorded order
    python -I ours/make_gt.py $DATA/assist2017 $DATA/assist2017_gt70 0.7
    python -I ours/add_arm_configs.py $WORK/pykt assist2017_gt70

    # compare the prepared and the cut files with those of the study
    (cd $DATA && sha256sum --ignore-missing -c "$OLDPWD/ours/prepared.sha256")

On 23 December 2026 we ran these commands from the raw files of all ten benchmarks in empty directories, and every file
matched. ASSISTments 2017 took three minutes and 3 GB of memory. Junyi 2015, Slepemapy and EdNet need 15 to 17 GB. The
digests of `data.txt` are for Unix line endings, because the study wrote these files on Windows.

The names of the other benchmarks in pyKT are `assist2009`, `assist2012`, `nips_task34`, `ednet`, `algebra2005`,
`bridge2algebra2006`, `junyi2015` and `slepemapy`. pyKT's dataset guide
(https://pykt-toolkit.readthedocs.io/en/latest/datasets.html) says where each raw file goes. Create the folder
`$DATA/<name>` first. Four points differ:

- Some releases give local times without a time zone. The value of `TZ` is the setting of the study: US Eastern time
  with today's daylight-saving rule in all years.
- The raw file of ASSISTments 2009 is not in UTF-8. Convert it with `iconv -f ISO-8859-1 -t UTF-8` before pyKT reads it.
  This release has no clock. After `int_times.py` run `python -I ours/as09_asof_map.py RAW.csv $DATA/assist2009
  $DATA/assist2009_asof`, which adds the recorded order, and give `$DATA/assist2009_asof` to `make_gt.py`.
- XES3G5M comes split in pyKT's format, but without the plain test file. `python -I ours/prepare_xes.py $WORK/pykt
  /path/to/XES3G5M/question_level` builds it with pyKT's own function and registers the dataset.
- For Junyi 2015 put `junyi_ProblemLog_original.csv` and `junyi_Exercise_table.csv` into `$DATA/junyi2015` and run
  `python -I ours/prepare_junyi.py $WORK/pykt` instead of `data_preprocess.py`. pyKT's command also
  writes window and concept-level files that the study does not use. We stopped it after 39 minutes, when it had written
  79 GB and used 63 GB of memory.

## Refit the tree and Best-LR+

The commands continue those above and need no GPU.

    export TS_SHIFT=3 NO_IDORDER=1 NO_TS=0 KT_KINDS=test XGB_DEVICE=cpu

    # 1. the default tree
    python -I -X utf8 ours/kt12b_generic.py $DATA assist2017_gt70 --out $OUT --tag tree --seed 1 --depth 8 --colsample 0.7

    # 2. the tree without the seventeen transition columns
    DROP='pt*:pn*:trans_te' python -I -X utf8 ours/kt12b_generic.py $DATA assist2017_gt70 --out $OUT --tag without_transition --seed 1 --depth 8 --colsample 0.7

    # 3. Best-LR+
    python -I -X utf8 ours/kt25_bestlrplus.py $DATA assist2017_gt70 --kinds test --out $OUT

    # 4. AUC on the events at or after the cut-off
    python -I ours/score_after_cut.py $DATA/assist2017_gt70 tree=$OUT/assist2017_gt70_question_tree_test_fold{}.npy \
        without_transition=$OUT/assist2017_gt70_question_without_transition_test_fold{}.npy \
        bestlrplus=$OUT/assist2017_gt70_question_bestlrplus_test_fold{}.npy

From the raw file in an empty directory, step 4 printed

    51,668 events at or after the cut-off
    tree                     AUC  75.70
    without_transition       AUC  74.59   lead of tree +1.11
    bestlrplus               AUC  71.14   lead of tree +4.57

The fits took 28 minutes on eight threads of an AMD EPYC 9554, 19 of them for Best-LR+. The prediction files of the tree
and of Best-LR+ are those of the study byte for byte. Without the transition columns this holds for folds 0, 3 and 4. The
study had fitted folds 1 and 2 of that tree on an Intel Xeon E5-2640 v4; refitted on that processor type they match too.
The five archived folds average 74.61. Expect small differences on other processors: between these two types the AUC of a
tree or Best-LR+ fit over all test events moved by up to 0.06 points.

Each fit writes one NPY file per fold with four rows: test-file row, position, predicted probability, response.
`p5/audit/route/` runs the same steps for ASSISTments 2017 with fixed file digests and scores the three models on
identical events; its docstrings give the commands. Section S11 of the record reports our rerun of that route and where
it differs from the archived fits.

Other trees of the paper:

| Tree | How to obtain it |
|---|---|
| All three restrictions | `QM_TRAIN_ONLY=1 P5_KC_FIRST=1 P5_KC_UNKNOWN=1` with `p5/kt14p5_var.py` instead of `ours/kt12b_generic.py` |
| First component only | `p5/firstkc/`, start with `scope.py` |
| Frozen catalogue | `p5/audit/catalog/` |
| No time features | `NO_TS=1` |

## Refit a deep model

This needs one GPU. The first command prints the command of a fit, here fold 0 of AKT, and the second runs it.

    python -I -B p5/audit/adapters/model_commands.py --model akt --fold 0 --entry ours/kt17_plugin.py \
        --runtime $WORK/pykt --dataset assist2017_gt70 --output $OUT/akt > $WORK/akt_fold0.sh
    bash $WORK/akt_fold0.sh

The predictions are in `$OUT/akt/plugin_pred/`, in the format above. The scripts for `--entry`:

| Model (`--model`) | Script |
|---|---|
| AKT, simpleKT, sparseKT, qDKT (`akt`, `simplekt`, `sparsekt`, `qdkt`) | `ours/kt17_plugin.py` |
| DKT, SAKT, DTransformer (`dkt`, `sakt`, `dtransformer`) | `ours/kt17_more.py` |
| qDKT with back-off (`qdktb`) | `ours/kt17_backoff.py` |
| CoKT (`cokt`), also needs `--cache` with a new directory and `--cokt` with a clone of the authors' repository (see `ours/cokt_network.py`) | `ours/kt17_cokt.py` |
| IEKT (`iekt`) | `p5/kt17_iekt.py` |

`--output` must not exist yet, so give every fold its own directory. We ran fold 0 of five models on an RTX A5000. The AUC
on the events after the cut-off was

| Model | Refit | Archive | Time |
|---|---:|---:|---:|
| AKT | 71.38 | 71.41 | 7 min |
| DKT | 68.05 | 68.42 | 3 min |
| qdktb | 66.83 | 66.83 | 3 min |
| CoKT | 73.19 | 73.19 | 32 min |
| IEKT | 73.24 | 73.24 | 41 min |

The prediction files of CoKT and IEKT are those of the study byte for byte. The other three differ because training on a
GPU is not deterministic. This CoKT run used the study's own copy of the network. `ours/kt17_cokt.py` now loads the authors'
classes. At the same weights the two versions give identical outputs, and after four epochs on synthetic data their
predictions agreed to within 2e-7.

For fits on the standard split give the name of the dataset without `_gt70` and score them with
`python -I ours/score_after_cut.py --all`.

The comparison with FINER in the appendix imports FINER's own code:

    git clone https://github.com/hyLiu1994/FINER $WORK/finer
    git -C $WORK/finer checkout cdc5dc6684cec30cd1f531a5f8416be0b196c994
    python -I -B p5/kt18p5_finer.py $DATA assist2009_gt70 $WORK/finer 0 --variant fixed --oof --seed 1 --save_pred --out $OUT/finer

This is fold 0 of ASSISTments 2009. It took ten minutes on an RTX A5000 and used 16 GB of its memory. The test AUC over
all events was 69.01, as in the archive.

## Data

The benchmarks are public and are not redistributed here. The paper cites the source of each. DBE-KT22 is distributed by
the Australian Data Archive (doi:10.26193/6DZWOH) under its access conditions, and the scripts in `p5/s9/` run only with an
authorised copy.

## Not included

- the archived result files that the table scripts read, and the training logs
- the registration texts; the record lists their digests
- pyKT, FINER and other third-party code
- the typesetting step of the first-component table

## Citation

```bibtex
@unpublished{yu2026boostedtrees,
  title  = {Boosted Trees Versus Knowledge Tracing},
  author = {Haiwei Yu},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/USERZEROA/kt-boosted-trees}
}
```

The split and the deep opponents continue the evaluation in
[Random Splits Overstate Knowledge Tracing](https://arxiv.org/abs/2612.17303)
([code](https://github.com/USERZEROA/kt-global-timeline)).

## License

The MIT licence in [LICENSE](LICENSE) covers the scripts written for this study. pyKT is under the MIT licence
([licenses/pyKT-MIT.txt](licenses/pyKT-MIT.txt)); `p5/audit/adapters/prepare_runtime.py` changes four of its lines. Best-LR+
(`ours/kt25_bestlrplus.py`) is our implementation of Schmucker et al., JEDM 2022. The repositories of CoKT and FINER state no
licence, so none of their code is included; the scripts read it from your own clone. Datasets keep the terms of their
providers.
