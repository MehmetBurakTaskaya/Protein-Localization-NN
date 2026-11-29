"""The classical baseline: 95 sequence features, logistic regression and a linear SVM.

    python scripts/07_baseline.py

Features are computed for every set and deletion variant (the single evaluation step needs
them) but only train and validation are used here: models are fitted on train, C is chosen on
validation Q10 (first maximum over the grid, i.e. the strongest regularisation among ties), and
of the two chosen models the one with the higher validation Q10 becomes the baseline row of
the results table. The test set is not scored here.
"""

import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

import common  # noqa: E402
import features as F  # noqa: E402

C_GRID = [0.01, 0.1, 1.0, 10.0]
JOBS = ["train", "val", "test", "hard", "cn", "test:N30", "test:M30", "test:C30"]
OUT_MODELS = os.path.join(common.ROOT, "results", "models")


def make_model(kind, c):
    if kind == "logreg":
        return LogisticRegression(C=c, max_iter=5000)
    return LinearSVC(C=c, max_iter=20000, dual="auto", random_state=0)


def main():
    df = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    t0 = time.time()
    frames = []
    for job in JOBS:
        s, _, variant = job.partition(":")
        sub = df[df["set"] == s]
        X = F.feature_matrix([common.baseline_variant(q, variant or "full") for q in sub["seq"]])
        f = pd.DataFrame(X, columns=F.NAMES)
        f.insert(0, "job", job)
        f.insert(1, "acc", sub["acc"].values)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    feats.to_parquet(os.path.join(common.PROCESSED, "baseline_features.parquet"), index=False)
    feat_s = time.time() - t0

    def xy(job):
        part = feats[feats["job"] == job]
        lab = df.set_index("acc").loc[part["acc"], "label_idx"].values
        return part[F.NAMES].values, lab

    Xtr, ytr = xy("train")
    Xva, yva = xy("val")
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd

    report = {"n_features": len(F.NAMES), "feature_seconds": round(feat_s, 1),
              "train": int(len(ytr)), "val": int(len(yva)), "grid": {}, "chosen": {}}
    os.makedirs(OUT_MODELS, exist_ok=True)
    for kind in ("logreg", "linear_svm"):
        rows = []
        for c in C_GRID:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                t = time.time()
                m = make_model(kind, c).fit(Ztr, ytr)
                fit_s = time.time() - t
            pred = m.predict(Zva)
            rows.append({"C": c, "val_q10": float(accuracy_score(yva, pred)),
                         "val_macro_f1": float(f1_score(yva, pred, average="macro")),
                         "fit_seconds": round(fit_s, 2),
                         "convergence_warnings": sum(issubclass(x.category, ConvergenceWarning)
                                                     for x in w)})
            print("%-10s C=%-5g val Q10 %.4f  macro-F1 %.4f  %.1f s%s"
                  % (kind, c, rows[-1]["val_q10"], rows[-1]["val_macro_f1"], fit_s,
                     "  (not converged)" if rows[-1]["convergence_warnings"] else ""), flush=True)
        best = max(range(len(rows)), key=lambda i: (rows[i]["val_q10"], -i))
        c = rows[best]["C"]
        m = make_model(kind, c).fit(Ztr, ytr)
        np.savez(os.path.join(OUT_MODELS, "baseline_%s.npz" % kind), mean=mu, sd=sd,
                 coef=m.coef_, intercept=m.intercept_, C=c, names=np.array(F.NAMES))
        report["grid"][kind] = rows
        report["chosen"][kind] = {"C": c, "val_q10": rows[best]["val_q10"],
                                  "val_macro_f1": rows[best]["val_macro_f1"]}
    row = max(report["chosen"], key=lambda k: report["chosen"][k]["val_q10"])
    report["baseline_row"] = row
    with open(os.path.join(common.ROOT, "results", "baseline_selection.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print("chosen:", json.dumps(report["chosen"]), "| baseline row:", row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
