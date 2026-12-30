# Seeds with added fits

Start with the docstring of `m11_gen.py`. The scripts document a completed analysis and have no command to run. Their comments and error messages are in Chinese, and so are the names of the JSON fields. `bind.py` rebuilds the content of `sh118.json`, the list of the added fits:

| Field | Meaning |
|---|---|
| 规则 | Rule: only missing cells that the rule had triggered are added. The original list and its cutoff are unchanged |
| 原清单 | SHA-256 of the original list of inputs |
| 原始输入, 原始缺格 | Number of inputs and of missing cells in the original list |
| 原路径复核清单 | SHA-256 of the list checked again on the default paths |
| 原路径缺格 | Number of cells still missing on the default paths |
| 原路径已缺但由补充路径覆盖 | Number of these that the paths of the added fits cover |
| 补充绑定, 分派 | SHA-256 of the binding of the added fits and of the file with the nominated opponents |
| 新增 | Number of added fits |
| 全体面板新增 | Fits added for the panel of all opponents |
| 仅深度面板新增 | Fits added only for the panel of deep models |
| 未触发缺格 | Missing cells that the rule did not trigger |
| 补充格 | The added cells |
| 补充输入数 | Number of inputs with the added fits |
| 说明 | Note: the list was made after the fits had ended. The rules on triggers, eligibility and the cutoff were fixed before the nominations |

`render.py` writes the table of the supplement and `audit.json`:

| Field | Meaning |
|---|---|
| 说明 | Note: post hoc check of the records and typesetting, no statistic was computed again |
| 原实读, 补充表实读, 新增实读 | Number of files read for the original table, for the supplementary table, and added |
| 仅深度面板未读 | Number of files of the deep-model panel that were not read |
| 原输入原样保留 | The original inputs are unchanged |
| 两种种子零对照逐字段相同 | Both comparisons at seed 0 are equal field by field |
| 原表, 补充表 | Original table, supplementary table |
| 稳健固定拟合 | Benchmarks that pass with fixed fits under both treatments of undefined draws |
| 固定与两层差异标记 | Benchmarks that pass with fixed fits or with two-level resampling but not with both, undefined draws dropped |
| 各版本 | The versions of the test |
| 面板 | Panels, by benchmark |
| 对手 | Opponents |
| 原配对折, 补充配对折 | Folds with complete pairs in the original table and in the supplementary table |
| 原缺的入围者 | Shortlisted models without complete fits in the original analysis |
| 补充联合固定拟合两种处理的Holm值 | Holm-adjusted p-values of the joint test with fixed fits in the supplementary table, for both treatments of undefined draws |
| 未触发缺格 | Missing cells that the rule did not trigger, by model and benchmark |
