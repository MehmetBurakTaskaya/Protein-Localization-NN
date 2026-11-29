"""Rebuild every results table from results/final_metrics.json (no model is run).

    python scripts/10_tables.py

Writes results/results_table.md and .csv (the main table), results/all_models.md,
results/per_class_f1.md, results/confusion_primary.md and results/comparisons.md.
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common  # noqa: E402

RES = os.path.join(common.ROOT, "results")
SEEDS = [1337, 1338, 1339]
SHORT = {"Nucleus": "Nucleus", "Cytoplasm": "Cytoplasm", "Extracellular": "Extracellular",
         "Mitochondrion": "Mitochondrion", "Cell.membrane": "Cell membrane",
         "Endoplasmic.reticulum": "ER", "Plastid": "Plastid", "Golgi.apparatus": "Golgi",
         "Lysosome/Vacuole": "Lysosome/Vacuole", "Peroxisome": "Peroxisome"}
POOL_NAME = {"a": "(a) mean", "b": "(b) mean + first-30 mean", "c": "(c) attention"}


def f3(x):
    return "—" if x is None else "%.3f" % x


def pm(s):
    return "%.3f ± %.3f" % (s["mean"], s["sd"])


def seed_mean(models, pool, getter):
    return float(np.mean([getter(models["%s_s%d" % (pool, s)]) for s in SEEDS]))


def write(name, lines):
    with open(os.path.join(RES, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    m = json.load(open(os.path.join(RES, "final_metrics.json"), encoding="utf-8"))
    test, hard = m["jobs"]["test"], m["jobs"]["hard"]
    ref = m["reference"]["deeploc_test"]
    la = m["reference"]["light_attention_prott5"]
    p = m["primary"]
    st, sh = test["seed_summary"][p], hard["seed_summary"][p]

    rows = [
        ["Baseline: logistic regression on 95 sequence features",
         f3(test["models"]["logreg"]["q10"]), f3(test["models"]["logreg"]["gorodkin"]),
         f3(test["models"]["logreg"]["macro_f1"]), f3(hard["models"]["logreg"]["q10"])],
        ["This project: ESM-2 35M, %s, MLP (3 seeds, mean ± sd)" % POOL_NAME[p],
         pm(st["q10"]), pm(st["gorodkin"]), pm(st["macro_f1"]), pm(sh["q10"])],
        ["DeepLoc 1.0 (2017): 16-network ensemble on PSI-BLAST profiles",
         "%.4f" % ref["published"]["q10"], "%.4f" % ref["published"]["gorodkin"],
         f3(ref["macro_f1"]) + " (from its Table 5)", "—"],
        ["Light attention on ProtT5, 3B parameters (2021), upper reference",
         "%.3f ± %.3f" % (la["setDeepLoc_q10"], la["setDeepLoc_sd"]), "—", "—",
         "%.3f ± %.3f" % (la["setHARD_q10"], la["setHARD_sd"])],
    ]
    head = ["Model", "setDeepLoc Q10", "Gorodkin", "macro-F1", "setHARD Q10"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    pmk = m["pass_marks"]
    md += ["", "setDeepLoc: 2,773 test proteins of the DeepLoc dataset (official test flag); the "
           "light-attention row was measured on 2,768 of them (exact duplicates removed). "
           "setHARD: 490 proteins.", "",
           "Pass marks fixed before training: primary model Q10 >= %.3f on setDeepLoc: %.4f, %s; "
           "pooling (a) on setHARD within %.3f-%.3f (published 0.549 for the same frozen model "
           "and pooling): %.4f, %s." % (
               pmk["G1_primary_test_q10"]["threshold"], pmk["G1_primary_test_q10"]["value"],
               "passed" if pmk["G1_primary_test_q10"]["passed"] else "not passed",
               pmk["G2_a_hard_q10"]["range"][0], pmk["G2_a_hard_q10"]["range"][1],
               pmk["G2_a_hard_q10"]["value"],
               "passed" if pmk["G2_a_hard_q10"]["passed"] else "not passed")]
    write("results_table.md", md)
    with open(os.path.join(RES, "results_table.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)

    md = ["| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |", "|---|---|---|---|---|"]
    for kind, label in [("logreg", "Logistic regression"), ("linear_svm", "Linear SVM")]:
        md.append("| %s | %s | %s | %s | %s |" % (
            label, f3(test["models"][kind]["q10"]), f3(test["models"][kind]["gorodkin"]),
            f3(test["models"][kind]["macro_f1"]), f3(hard["models"][kind]["q10"])))
    for pool in "abc":
        s, h = test["seed_summary"][pool], hard["seed_summary"][pool]
        md.append("| %s, 3 seeds | %s | %s | %s | %s |" % (
            POOL_NAME[pool], pm(s["q10"]), pm(s["gorodkin"]), pm(s["macro_f1"]), pm(h["q10"])))
        e, eh = test["models"]["%s_ens" % pool], hard["models"]["%s_ens" % pool]
        md.append("| %s, 3-seed ensemble | %s | %s | %s | %s |" % (
            POOL_NAME[pool], f3(e["q10"]), f3(e["gorodkin"]), f3(e["macro_f1"]), f3(eh["q10"])))
    write("all_models.md", md)

    md = ["Per-class F1 on setDeepLoc (heads: mean of 3 seeds).", "",
          "| Class | n | Logistic regression | (a) | (b) | (c) | DeepLoc 1.0 |",
          "|---|---|---|---|---|---|---|"]
    tm = test["models"]
    for c in common.CLASSES:
        md.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            SHORT[c], tm["logreg"]["per_class"][c]["n"], f3(tm["logreg"]["per_class"][c]["f1"]),
            *[f3(seed_mean(tm, pool, lambda x: x["per_class"][c]["f1"])) for pool in "abc"],
            f3(ref["per_class"][c]["f1"])))
    write("per_class_f1.md", md)

    cm = np.mean([np.array(tm["%s_s%d" % (p, s)]["confusion"]) for s in SEEDS], axis=0)
    names = [SHORT[c] for c in common.CLASSES]
    md = ["Confusion matrix of the primary model on setDeepLoc, mean of 3 seeds (rows: true "
          "class, columns: predicted).", "",
          "| true \\ predicted | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for i, n in enumerate(names):
        md.append("| %s | %s |" % (n, " | ".join("%.0f" % x for x in cm[i])))
    write("confusion_primary.md", md)

    md = ["Paired bootstrap of the difference in Q10 (2,000 resamples of proteins; per-protein "
          "correctness averaged over the 3 seeds).", "",
          "| Comparison | Test set | Difference | 95% interval | Differs |", "|---|---|---|---|---|"]
    label = {"b_minus_baseline": "(b) minus baseline", "b_minus_a": "(b) minus (a)",
             "c_minus_b": "(c) minus (b)"}
    for job, name in [("test", "setDeepLoc"), ("hard", "setHARD")]:
        for k, v in m["jobs"][job]["bootstrap"].items():
            md.append("| %s | %s | %+.4f | %+.4f to %+.4f | %s |" % (
                label[k], name, v["difference"], v["ci95"][0], v["ci95"][1],
                "yes" if v["differs"] else "no"))
    write("comparisons.md", md)
    print("tables written to %s" % RES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
