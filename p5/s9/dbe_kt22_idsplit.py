"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

DBE-KT22 outer split from stable learner ids only (Paper 5 append 3, item 修19). Never reads answer labels.

Reads only student_id, question_id and start_time of Transaction.csv (pandas usecols; the answer_state column is
never parsed). Eligible learners: at least 3 rows with a student id, a question id and a parseable start time
(pyKT min_seq_len=3). Learners are listed in ascending student_id order, which is the order the converter writes
them to data.txt; the assignment then replays pyKT 0.0.38 split_datasets exactly:
  train_test_split: users.sample(frac=1.0, random_state=1024); the last int(0.2*n) rows are the outer test set;
  KFold_split: train.sample(frac=1.0, random_state=1024); folds 0..4 in order, the first (n mod 5) folds get +1.
Output: <out>/dbe_kt22_idsplit.csv (student_id, role in {test, train}, fold in {-1, 0..4}) and its SHA-256.

usage: python -I dbe_kt22_idsplit.py <ADA zip> <out dir>
"""
import hashlib
import os
os.umask(0o077)
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

zip_path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read("2_DBE_KT22_datafiles_100102_csv.zip")))
tx = pd.read_csv(io.BytesIO(inner.read("Transaction.csv")), usecols=["student_id", "question_id", "start_time"],
                 low_memory=False)
tx = tx.dropna(subset=["student_id", "question_id", "start_time"])
tx = tx[pd.to_datetime(tx["start_time"], errors="coerce", utc=True).notna()]
counts = tx["student_id"].astype("int64").value_counts()
users = pd.DataFrame({"uid": sorted(int(u) for u in counts[counts >= 3].index)})

shuffled = users.sample(frac=1.0, random_state=1024)
n = shuffled.shape[0]
test_num = int(n * 0.2)
train_df, test_df = shuffled[0:n - test_num], shuffled[n - test_num:]
kf = train_df.sample(frac=1.0, random_state=1024)
m, size, rest, folds = kf.shape[0], int(kf.shape[0] / 5), kf.shape[0] % 5, []
for i in range(5):
    k = size + 1 if rest > 0 else size
    rest -= 1 if rest > 0 else 0
    folds += [i] * k
kf = kf.assign(role="train", fold=folds)
split = pd.concat([kf, test_df.assign(role="test", fold=-1)]).rename(columns={"uid": "student_id"})
split = split.sort_values("student_id")[["student_id", "role", "fold"]]
path = out / "dbe_kt22_idsplit.csv"
split.to_csv(path, index=False)
digest = hashlib.sha256(path.read_bytes()).hexdigest()
(out / "dbe_kt22_idsplit.sha256").write_text(f"{digest}  dbe_kt22_idsplit.csv\n")
print(f"eligible learners {n}; outer test {test_num}; train/valid {m}; fold sizes",
      split[split.role == "train"].fold.value_counts().sort_index().tolist(), "; sha256", digest)
