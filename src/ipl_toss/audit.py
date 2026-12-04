"""Re-check the original coursework model (legacy/code) under a fair evaluation.

Original task: predict the toss decision (bat/field) from venue + toss winner,
random 80/20 split, LR vs SVM, accuracy only.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .stats_tests import mcnemar_exact


def _xy(df):
    d = df[["venue", "toss_winner", "toss_decision", "winner"]].dropna()
    X = pd.get_dummies(d[["venue", "toss_winner"]], drop_first=True)
    y = (d["toss_decision"] == "bat").astype(int)
    return d, X, y


def audit_original(raw: pd.DataFrame) -> dict:
    """`raw` = the unmodified Kaggle CSV (2008-2017), exactly as the original scripts read it."""
    d, X, y = _xy(raw)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    lr = LogisticRegression(max_iter=500).fit(Xtr, ytr)
    svm = SVC(kernel="linear", random_state=42).fit(Xtr, ytr)
    lr_ok, svm_ok = lr.predict(Xte) == yte, svm.predict(Xte) == yte
    majority = max(yte.mean(), 1 - yte.mean())

    seasons = raw.loc[d.index, "season"]
    tr, te = seasons <= 2015, seasons >= 2016
    lr_t = LogisticRegression(max_iter=500).fit(X[tr], y[tr])
    acc_time = float((lr_t.predict(X[te]) == y[te]).mean())
    always_field = float((y[te] == 0).mean())

    return {
        "random_split": {"lr_accuracy": float(lr_ok.mean()), "svm_accuracy": float(svm_ok.mean()),
                         "majority_baseline": float(majority), "test_size": int(len(yte)),
                         "mcnemar_lr_vs_svm": mcnemar_exact(lr_ok, svm_ok)},
        "time_split_2016_17": {"lr_accuracy": acc_time, "always_field_baseline": always_field,
                               "test_size": int(te.sum())},
    }
