# Tree that reads only the first knowledge component

The docstring of `scope.py` describes the inputs, the folder layout and the order of the scripts. The workflow needs the archived predictions, which are not included. Comments, error messages and table headers in these scripts are in Chinese. `aggregate.py` writes `absolute.tsv`, `paired.tsv`, `tests.tsv` and `alignment.tsv` with these headers:

| Header | Meaning |
|---|---|
| 基准 | Benchmark |
| 分层 | Stratum: all items, seen items or unseen items |
| 满足估计条件 | 1 if the conditions for estimation hold |
| 模型 | Model |
| 折0 to 折4 | AUC in folds 0 to 4 |
| 等权均值 | Mean of the five folds |
| 对手或配对差名称 | Opponent or contrast |
| 差值 | Difference in AUC: tree with the first component minus opponent. The two contrasts between trees are `full_minus_first` (full tree minus tree with the first component) and `first_minus_sh` (tree with the first component minus restricted tree) |
| 固定, 两层 | Resampling with fixed fits, two-level resampling |
| 下界, 上界 | Lower and upper bound of the interval |
| 未定义数 | Number of undefined draws |
| 丢弃p, 不利p | p value with undefined draws dropped, or counted as unfavorable |
| 家族 | Family of hypotheses |
| 版本 | Version of the test |
| 原始p, Holm后p | p value before and after the Holm adjustment |
| 过线 | 1 if the test passes |
| 尾部精度可翻转 | 1 if the Monte Carlo error of the tail could change the decision |
| 计分事件, 计分学习者 | Scored events, scored learners |
| 多知识点事件 | Events with several knowledge components |
| 首项与静态查表不符 | Events whose first component differs from the static table |
| 训练期全表未见 | Events whose item does not occur in the training period, all folds together |
| 折0训练未见 to 折4训练未见 | Events whose item does not occur in the training data of folds 0 to 4 |
| 核对文件数 | Number of files checked |
| 来源SHA256 | SHA-256 of `firstkc_results.json` |

`render.py` writes the table of the paper and a note in Chinese (`结果说明.md`) with the same results.
