"""Shared helpers: find the data file, read it with pandas, and read the group's ONE train/test split."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "bank-additional-full.csv")
RESULTS = os.path.join(ROOT, "results")
SEED = 42            # used for the bootstrap only (the split comes from Zain's id files)
TEST_SHARE = 0.20


def detect_sep(path=DATA):
    """The UCI file uses ';' but the copy in data/ uses ','. Look at the first line and use whichever is there,
    so the same code reads both."""
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","


def load_raw():
    """Read the data file, make dots in names underscores, add row_id (0..n-1) and the 0/1 target."""
    df = pd.read_csv(DATA, sep=detect_sep(DATA))
    df.columns = [c.replace(".", "_") for c in df.columns]
    df.insert(0, "row_id", np.arange(len(df)))
    df["subscribed"] = (df["y"] == "yes").astype(int)
    return df


def make_split(df=None):
    """Return (train_ids, test_ids) from the group's ONE shared split.

    The split is made by Zain's preprocessing script (hash of row_id, 80/20) and saved in
    results/train_ids.csv and results/test_ids.csv. Everyone reads those same two files, so the
    EDA, the Spark model and Shafia's models all use exactly the same train and test rows.
    Do NOT make a second split here."""
    tr_path = os.path.join(RESULTS, "train_ids.csv")
    te_path = os.path.join(RESULTS, "test_ids.csv")
    if not (os.path.exists(tr_path) and os.path.exists(te_path)):
        raise FileNotFoundError("Run Zain's preprocessing script first, it creates results/train_ids.csv "
                                "and results/test_ids.csv.")
    train_ids = np.sort(pd.read_csv(tr_path)["row_id"].to_numpy())
    test_ids = np.sort(pd.read_csv(te_path)["row_id"].to_numpy())
    assert len(np.intersect1d(train_ids, test_ids)) == 0, "a row is in both train and test"
    if df is not None:
        assert len(train_ids) + len(test_ids) == len(df), "train + test must cover every row once"
    return train_ids, test_ids
