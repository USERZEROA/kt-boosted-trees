# Tables and figures

Which script produces which table or figure. Paths are relative to this folder. `x_...` are options of
`p5/p5_ext.py run --analysis`, and the short names after `p5/p5_compare.py` are its `--analysis` options.

The table scripts read prediction files or the aggregate results made from them. Neither is included, so these entries
show how a number was computed and what a holder of the data has to run. The numbers that can be checked without data are
listed at the end.

## Article

| Item | Content | Script |
|---|---|---|
| Figure 1 | Leads under four views and on DBE-KT22 | drawn in the article source from the values of Tables 3, 6, 8 and 23 |
| Figure 2 | The split | schematic |
| Figure 3 | All leads per benchmark | `paper5/make_p5_peropp.py` |
| Figure 4 | Leads by item frequency | `paper5/make_p5_figs.py` |
| Figure 5 | Ablations | `paper5/make_p5_figs.py` |
| Figure 6 | Gains in both pipelines | `paper5/make_p5_figs.py` |
| Figure 7 | Plug-in head | `paper5/make_p5_figs.py` |
| Table 1 | What the paper adds | text; counts from Tables 3 to 8 |
| Table 2 | Benchmarks, cut-offs, scored learners | `ours/make_gt.py` (cut-offs), `p5/explain/p5_explain_data.py` (effective learners, unseen items), `p5/audit/keys/panel_keys.py` (target counts) |
| Table 3 | Lead over the strongest opponent | `p5/p5_compare.py --analysis main`; bands: `p5/p5_ext.py run --analysis x_main` |
| Table 4 | Other panels and seeds | `p5/p5_compare.py` `main`, `tuned`, `s4`; `p5/p5_ext.py` `x_main` (fixed upgrade panel, joint test), `x_strict` (strict panel); `p5/audit/challenger/`; `p5/m11/` (added seeds) |
| Table 5 | Trees with restricted item information | `p5/firstkc/` (first component), `p5/audit/catalog/` (frozen catalogue), `p5/p5_ext.py` `x_kc` (all three restrictions) |
| Table 6 | The same predictions scored in three ways | `p5/p5_compare.py --analysis main`; first response of a time block: `p5/audit/ties/tied_history.py`; within learners: `p5/p5_ext.py` `x_within`; pair shares: `p5/audit/support/support_audit.py` |
| Table 7 | Ablations of the tree | `p5/p5_compare.py --analysis s5` |
| Table 8 | DBE-KT22, three exports | `p5/p5_compare.py --analysis s9`, `p5/s9/s9_extra.py` (authorised users) |
| Table 9 | Input columns | column lists in `ours/kt1_gbdt.py`, `kt7_semantic.py`, `kt8_rich.py`, `kt9_rich2.py` and `kt14_pairs2.py` |
| Table 10 | Opponents | `ours/kt17_more.py`, `ours/kt17_backoff.py`, `ours/kt17_cokt.py`, `p5/kt17_iekt.py`, `ours/kt25_bestlrplus.py` |
| Table 11 | Published AUCs and ours on the standard split | published: Table 2 of the simpleKT paper (arXiv 2302.06881); ours: fits with the base dataset, `ours/score_after_cut.py --all` |
| Table 12 | Counts that differ between the two resampling versions | two-level: `p5/p5_compare.py` `s5`, `s1`; fits fixed: `p5/p5_ext.py` `x_main`, `x_n1`; unseen items: `x_strata` |
| Table 13 | Recorded decision | `p5/p5_compare.py --analysis decide`; strict column: `p5/p5_ext.py` `x_strict` |
| Table 14 | Overlap with the earlier evaluation | text; pair sets `UNREAD_ALL` and `UNREAD_BLR` in `p5/p5_compare.py` |
| Table 15 | Leads with bands, all and deep opponents | `p5/p5_compare.py --analysis main`, `p5/p5_ext.py` `x_main` |
| Table 16 | Lead over each opponent | `p5/p5_compare.py --analysis main` |
| Table 17 | Absolute AUC | `p5/p5_compare.py` `main`, `s8`, `s9`; last row: `s4` |
| Table 18 | Retuned panels | `p5/select_tune.py`, `p5/p5_compare.py --analysis tuned`, `p5/dispatch_top2.py`, `p5/strict_gen.py`, `p5/p5_ext.py` `x_strict`, `x_main` |
| Table 19 | Panels with a logistic model that has transition statistics | `p5/audit/challenger/compare_challengers.py` |
| Table 20 | Seeds | `p5/p5_compare.py --analysis s4`, `p5/p5_ext.py` `x_seeds`, `p5/m11/` |
| Table 21 | Item information of the four trees | text; switches in `p5/kt14p5_var.py` |
| Table 22 | All three restrictions; no time features | fits: `p5/kt14p5_var.py`; tests: `p5/p5_ext.py` `x_kc`, `x_m8` |
| Table 23 | Two trees against the strongest deep model and Best-LR+ | `p5/p5_ext.py` `x_main`, `x_kc` |
| Table 24 | First-component tree | `p5/firstkc/` (start with `scope.py`) |
| Table 25 | Frozen catalogue | `p5/audit/catalog/` |
| Table 26 | Data properties | `p5/explain/p5_explain_data.py`, `p5/explain/p5_explain_extract.py` |
| Table 27 | Item frequency | `p5/p5_ext.py` `x_strata` |
| Table 28 | Equal timestamps | `p5/audit/ties/tied_history.py` |
| Table 29 | Within items and within learners | `p5/p5_ext.py` `x_within` |
| Table 30 | Six weightings | `p5/audit/support/support_audit.py` |
| Table 31 | Log loss, Brier score, calibration | `p5/p5_ext.py` `x_calib` |
| Table 32 | Joint tests of lead and transition gain | `p5/p5_compare.py --analysis s5`, `p5/p5_ext.py` `x_main` |
| Table 33 | Logistic and second tree pipeline | fits: `p5/kt25x_factorial.py`; tests: `p5/p5_compare.py --analysis s2`, `p5/p5_ext.py` `x_2x2`; `p5/audit/pipelines/` |
| Table 34 | Plug-in head | fits: `ours/kt17_plugin.py`; tests: `p5/p5_compare.py --analysis s1`, `p5/p5_ext.py` `x_n1` |
| Table 35 | Reduced head | fits: `ours/kt17_plugin.py --fe_groups`; tests: `p5/p5_ext.py` `x_n7` |
| Table 36 | Junyi 2015 and Slepemapy | `p5/p5_compare.py --analysis s8` |
| Table 37 | Other cut-offs | `p5/p5_compare.py --analysis s6 --q 60` and `--q 80`; `p5/audit/panels/panels_audit.py` |
| Table 38 | DBE-KT22 per opponent | `p5/p5_compare.py --analysis s9`; export: `p5/s9/dbe_opponents.py`, values in `results/dbe_opponents.csv` |

## Supplementary record

| Item | Content | Script |
|---|---|---|
| Table S1 | Registration record | text; `p5/audit/rules/check_rules.py` |
| Table S2 | Chronology | text |
| Table S3 | Log of changes and deviations | text |
| Table S4 | DBE-KT22, recorded order and pure prefix | `p5/s9/s9_extra.py` (authorised users) |
| Table S5 | Internal codes | text |
| Table S6 | Every opponent with tests | `paper5/make_p5_peropp.py` |
| Table S7 | Selected configurations | `p5/select_tune.py` |
| Table S8 | Seeds, original coverage | `p5/p5_compare.py --analysis s4`, `p5/p5_ext.py` `x_seeds` |
| Table S9 | Seeds with added fits | `p5/m11/` |
| Table S10 | Learner-by-item resampling | `p5/p5_ext.py` `x_calib` |
| Table S11 | The two added benchmarks | `p5/p5_ext.py` `x_s8` |
| Table S12 | Strata | `p5/p5_ext.py` `x_strata`, `p5/audit/strata/horizon_holm.py` |
| Table S13 | Pairs by cut-off | `p5/p5_compare.py --analysis s6`; `p5/audit/panels/` |
| Table S14 | Pairs by cut-off, continued | `p5/p5_compare.py --analysis s6`; `p5/audit/panels/` |
| Table S15 | EdNet reference tree | `p5/audit/reference/` |
| Table S16 | EdNet bounds | `p5/audit/ednet/ednet_bounds.py` |
| Table S17 | Pipelines and logistic reference | `p5/audit/pipelines/`, `p5/audit/logistic/` |
| Table S18 | Frozen catalogue, all tests | `p5/audit/catalog/` |
| Table S19 | Frozen catalogue, unseen items | `p5/audit/catalog/` |
| Table S20 | Matched execution | `p5/audit/matchcat/` |
| Table S21 | CoKT retrieval | `p5/audit/retrieval/`, `p5/audit/crossrow/`, `p5/audit/tworow/` |
| Table S22 | What changes the comparison | collected from the other tables |
| Table S23 | Ranking support | `p5/audit/support/` |
| Table S24 | Eligibility by activity | `p5/audit/support/` |
| Table S25 | Same-learner and cross-learner pairs | `p5/audit/between/pair_partition.py` |
| Table S26 | Three comparators | `p5/audit/rankunit/` |
| Table S27 | Equal timestamps, all targets | `p5/audit/ties/tied_history.py` |
| Table S28 | Simulation error | `p5/audit/mc/` |
| Table S29 | Order statistics behind the bands | `p5/audit/compact/quantile_bounds.py` |
| Table S30 | Refits from the original release | commands of `README.md`, sections "Prepare a benchmark" to "Refit a deep model" |

## Printed numbers that can be checked without data

`python -I -B run_checks.py` recomputes these from the files in `manuscript/`; the simulation check needs `--numpy`.

| File in `manuscript/` | What is recomputed | Script |
|---|---|---|
| `aggregate_macros.tex` | Wins, median leads and Holm decisions of the default, amended and fixed upgrade panels, the joint test and the transition gain (Tables 3, 4, 7 and 32) | `p5/audit/aggregate/test_aggregate.py` |
| `sv_macros.tex` | The three retuned panels (Table 18) | `p5/audit/sv/sv_reconcile.py` |
| `panels_macros.tex` | Smaller panels and ranking units (Tables 6 and 37) | `p5/audit/panels/panels_audit.py` |
| `mc_macros.tex` | Simulation bounds (record, Section S10) | `p5/audit/mc/check_rows.py` |
| `example_macros.tex` | The ASSISTments 2017 example (record, Section S11) | `p5/audit/example/check_example.py` |
| `rules_macros.tex` | Dates and rules (record, Sections S1 and S2) | `p5/audit/rules/check_rules.py` |
| `between_macros.tex`, `approved_macros.tex` | Pair decomposition and three comparators (record, Section S9) | `p5/audit/between/verify_pair_table.py`, `p5/audit/rankunit/check_rank_table.py` |
