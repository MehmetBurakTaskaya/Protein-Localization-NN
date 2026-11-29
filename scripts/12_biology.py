"""The biology checks: expectations E1-E8 of the analysis plan and the exploratory checks.

    python scripts/12_biology.py

Reads only stored outputs (results/final_metrics.json, results/predictions/), the sorting-
signal set and the UniProt annotation; no model is run. The operational test of every
expectation was written down before this script was run (rule addendum 4).
Writes results/biology_checks.json and results/biology_checks.md.
"""

import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import fisher_exact, spearmanr  # noqa: E402

import common  # noqa: E402

RES = os.path.join(common.ROOT, "results")
PRED = os.path.join(RES, "predictions")
SEEDS = [1337, 1338, 1339]
C = common.CLASSES
IDX = common.CLASS_INDEX
NTERM_CLASSES = ["Mitochondrion", "Plastid", "Extracellular", "Endoplasmic.reticulum"]
SIGNAL_CODES = {"1": "SP", "2": "TM", "3": "MT", "4": "CH", "5": "TH", "6": "NLS",
                "7": "NES", "8": "PTS", "9": "GPI"}
E7_TYPES = ["SP", "MT", "CH"]


def load_pred(job):
    with np.load(os.path.join(PRED, "%s.npz" % job)) as z:
        return {k: z[k] for k in z.files}


def sensitivity(y, pred):
    return np.array([(pred[y == k] == k).mean() for k in range(len(C))])


def seed_sens(p, pool):
    y = p["labels"]
    return np.mean([sensitivity(y, p["%s_s%d" % (pool, s)].argmax(1)) for s in SEEDS], axis=0)


def seed_confusion(p, pool):
    y = p["labels"]
    cms = []
    for s in SEEDS:
        pred = p["%s_s%d" % (pool, s)].argmax(1)
        cm = np.zeros((10, 10))
        np.add.at(cm, (y, pred), 1)
        cms.append(cm)
    return np.mean(cms, axis=0)


def bh(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def main():
    m = json.load(open(os.path.join(RES, "final_metrics.json"), encoding="utf-8"))
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    test = load_pred("test")
    y = test["labels"]
    out = {"model": "primary (b), mean of 3 seeds unless stated", "expectations": {},
           "secondary": {}, "exploratory": {}}
    E = out["expectations"]

    # E1-E4 on the seed-mean confusion matrix of the primary model
    cm = seed_confusion(test, "b")
    pairs = {(C[i], C[j]): cm[i, j] + cm[j, i] for i in range(10) for j in range(i + 1, 10)}
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:4]
    E["E1"] = {"test": "Nucleus-Cytoplasm is the largest off-diagonal pair (both directions)",
               "top_pairs": [["%s / %s" % k, round(v, 1)] for k, v in top],
               "held": top[0][0] == ("Nucleus", "Cytoplasm")}

    sec = [IDX[c] for c in common.SECRETORY]
    err = sum(cm[i].sum() - cm[i, i] for i in sec)
    to_sec = sum(cm[i, j] for i in sec for j in sec if j != i)
    E["E2"] = {"test": "share of misclassified secretory-pathway proteins that land in another "
                       "secretory class > 0.5",
               "errors": round(err, 1), "to_other_secretory": round(to_sec, 1),
               "share": round(to_sec / err, 3), "held": bool(to_sec / err > 0.5)}

    n_test = np.bincount(y, minlength=10)
    mi, pl = IDX["Mitochondrion"], IDX["Plastid"]
    obs = cm[mi, pl] + cm[pl, mi]
    exp = ((cm[mi].sum() - cm[mi, mi]) * n_test[pl] / (n_test.sum() - n_test[mi])
           + (cm[pl].sum() - cm[pl, pl]) * n_test[mi] / (n_test.sum() - n_test[pl]))
    E["E3"] = {"test": "observed Mitochondrion<->Plastid errors / expected from class sizes > 1",
               "observed": round(obs, 2), "expected": round(exp, 2),
               "ratio": round(obs / exp, 2), "held": bool(obs / exp > 1)}

    tm = m["jobs"]["test"]["models"]
    f1 = {c: float(np.mean([tm["b_s%d" % s]["per_class"][c]["f1"] for s in SEEDS])) for c in C}
    lowest = sorted(C, key=lambda c: f1[c])[:3]
    E["E4"] = {"test": "the three lowest F1 are exactly Golgi, Lysosome/Vacuole, Peroxisome",
               "lowest_three": [[c, round(f1[c], 3)] for c in lowest],
               "held": set(lowest) == {"Golgi.apparatus", "Lysosome/Vacuole", "Peroxisome"}}

    # E5-E6: deletion variants
    variants = {v: load_pred("test_%s" % v) for v in common.VARIANTS}
    for v, p in variants.items():
        if not (list(p["accs"]) == list(test["accs"])):
            raise SystemExit("variant %s is not aligned with the test set" % v)

    def ablation(pool):
        if pool in ("logreg", "linear_svm"):
            full = sensitivity(y, test[pool].argmax(1))
            sens = {v: sensitivity(y, variants[v][pool].argmax(1)) for v in variants}
            q10 = {v: float((variants[v][pool].argmax(1) == y).mean()) for v in variants}
            q10["full"] = float((test[pool].argmax(1) == y).mean())
        else:
            full = seed_sens(test, pool)
            sens = {v: seed_sens(variants[v], pool) for v in variants}
            q10 = {v: float(np.mean([(variants[v]["%s_s%d" % (pool, s)].argmax(1) == y).mean()
                                     for s in SEEDS])) for v in variants}
            q10["full"] = float(np.mean([(test["%s_s%d" % (pool, s)].argmax(1) == y).mean()
                                         for s in SEEDS]))
        rows = {}
        for k, c in enumerate(C):
            rows[c] = {"sens_full": round(float(full[k]), 4),
                       **{"loss_%s" % v: round(float(full[k] - sens[v][k]), 4) for v in sens},
                       "n_specific_loss": round(float(sens["M30"][k] - sens["N30"][k]), 4)}
        return {"q10": {k: round(v, 4) for k, v in q10.items()}, "per_class": rows}

    abl = {pool: ablation(pool) for pool in ["b", "a", "c", "logreg"]}
    out["secondary"]["ablation"] = abl
    rows = abl["b"]["per_class"]
    ln = {c: rows[c]["n_specific_loss"] for c in C}
    rank = sorted(C, key=lambda c: -ln[c])
    E["E5"] = {"test": "N-specific loss (sens M30 - sens N30) of each of Mitochondrion, Plastid, "
                       "Extracellular, ER exceeds that of Nucleus and of Cytoplasm",
               "n_specific_loss": {c: ln[c] for c in rank},
               "held": bool(min(ln[c] for c in NTERM_CLASSES) >
                            max(ln["Nucleus"], ln["Cytoplasm"])),
               "the_four_are_the_top_four": set(rank[:4]) == set(NTERM_CLASSES)}
    per = rows["Peroxisome"]
    n_per = int(n_test[IDX["Peroxisome"]])
    E["E6"] = {"test": "Peroxisome: loss after C30 > loss after N30",
               "loss_C30": per["loss_C30"], "loss_N30": per["loss_N30"],
               "proteins_lost_C30": round(per["loss_C30"] * n_per, 1),
               "proteins_lost_N30": round(per["loss_N30"] * n_per, 1), "n": n_per,
               "held": bool(per["loss_C30"] > per["loss_N30"])}

    # E7: attention of pooling (c) over annotated sorting signals
    with np.load(os.path.join(PRED, "attention_c_test.npz")) as z:
        att_accs, off = list(z["accs"]), z["offsets"]
        att = np.mean([z["seed%d" % s].astype(np.float32) for s in SEEDS], axis=0)
    seq_of = dict(zip(prot["acc"], prot["seq"]))
    pos = {a: i for i, a in enumerate(att_accs)}
    with open(os.path.join(common.RAW, "deeploc2", "SortingSignalsSwissprot.csv"),
              encoding="utf-8", newline="") as fh:
        ss = [r for r in csv.DictReader(fh)
              if r["ACC"] in pos and r["Sequence"] == seq_of.get(r["ACC"])]
    ratios = collections.defaultdict(list)
    for r in ss:
        k = pos[r["ACC"]]
        a = att[off[k]:off[k + 1]]
        ann = common.cut(r["AnnotEncoded"])
        if len(ann) != len(a):
            raise SystemExit("annotation and attention lengths differ for %s" % r["ACC"])
        codes = np.frombuffer(ann.encode("ascii"), dtype=np.uint8) - ord("0")
        for code, name in SIGNAL_CODES.items():
            mask = codes == int(code)
            if mask.any():
                ratios[name].append(float(a[mask].sum() / (mask.sum() / len(a))))
    E["E7"] = {"test": "median attention enrichment in SP, MT and CH regions > 1",
               "proteins_with_annotation": len(ss),
               "per_type": {t: {"n": len(v), "median_ratio": round(float(np.median(v)), 2),
                                "share_above_1": round(float(np.mean(np.array(v) > 1)), 3)}
                            for t, v in sorted(ratios.items(), key=lambda kv: -len(kv[1]))},
               "held": {t: bool(len(ratios[t]) and np.median(ratios[t]) > 1) for t in E7_TYPES}}

    # E8: per-class F1 against training-set class size
    n_train = prot[prot["set"] == "train"]["label"].value_counts()
    rho, p_rho = spearmanr([f1[c] for c in C], [n_train[c] for c in C])
    E["E8"] = {"test": "Spearman rho of per-class F1 against training class size > 0",
               "rho": round(float(rho), 3), "p": round(float(p_rho), 4),
               "points": {c: [int(n_train[c]), round(f1[c], 3)] for c in C},
               "held": bool(rho > 0)}

    # Exploratory 1: the 146 Cytoplasm-Nucleus proteins
    cn = load_pred("cn")
    nuc, cyt = IDX["Nucleus"], IDX["Cytoplasm"]

    def split_summary(prob):
        return {"mean_p_nucleus": round(float(prob[:, nuc].mean()), 3),
                "mean_p_cytoplasm": round(float(prob[:, cyt].mean()), 3),
                "argmax_nucleus_or_cytoplasm": round(float(np.isin(prob.argmax(1),
                                                                   [nuc, cyt]).mean()), 3),
                "both_above_0.2": round(float(((prob[:, nuc] > 0.2) &
                                               (prob[:, cyt] > 0.2)).mean()), 3)}
    single = np.isin(y, [nuc, cyt])
    out["exploratory"]["dual_label_proteins"] = {
        pool: {"cytoplasm_nucleus_146": split_summary(cn["%s_ens" % pool]),
               "single_label_nucleus_or_cytoplasm_test": split_summary(
                   test["%s_ens" % pool][single])} for pool in ["b", "a", "c"]}

    # Exploratory 2: nucleus/cytoplasm errors against UniProt keywords
    up = pd.read_csv(os.path.join(common.RAW, "uniprot", "annotations.tsv"), sep="\t",
                     dtype=str).fillna("").set_index("requested")
    pred = test["b_ens"].argmax(1)
    accs = list(test["accs"])
    err_idx = [i for i in range(len(y)) if y[i] in (nuc, cyt) and pred[i] in (nuc, cyt)
               and y[i] != pred[i]]
    ok_idx = [i for i in range(len(y)) if y[i] in (nuc, cyt) and pred[i] == y[i]]
    kw = {accs[i]: set(filter(None, up.loc[accs[i], "Keywords"].split(";")))
          if accs[i] in up.index else set() for i in err_idx + ok_idx}
    err_acc = [accs[i] for i in err_idx if accs[i] in up.index]
    ok_acc = [accs[i] for i in ok_idx if accs[i] in up.index]
    counts = collections.Counter(k for a in err_acc + ok_acc for k in kw[a])
    tests = []
    for k, n in counts.items():
        if n < 10:
            continue
        a_ = sum(k in kw[a] for a in err_acc)
        c_ = sum(k in kw[a] for a in ok_acc)
        odds, p_ = fisher_exact([[a_, len(err_acc) - a_], [c_, len(ok_acc) - c_]])
        tests.append((k, a_, c_, odds, p_))
    q = bh([t[4] for t in tests]) if tests else []
    table = sorted([{"keyword": t[0], "in_errors": t[1], "in_correct": t[2],
                     "odds_ratio": round(float(t[3]), 2), "p": float(t[4]), "q": float(qq)}
                    for t, qq in zip(tests, q)], key=lambda r: r["p"])

    def dual(a):
        s = up.loc[a, "Subcellular location [CC]"] if a in up.index else ""
        return "Nucleus" in s and "Cytoplasm" in s
    de, do = sum(map(dual, err_acc)), sum(map(dual, ok_acc))
    odds, p_dual = fisher_exact([[de, len(err_acc) - de], [do, len(ok_acc) - do]])
    out["exploratory"]["nucleus_cytoplasm_errors"] = {
        "model": "primary (b), 3-seed ensemble",
        "errors": len(err_acc), "correct": len(ok_acc),
        "keywords_tested": len(table),
        "significant_q_below_0.05": [r for r in table if r["q"] < 0.05],
        "top_by_p": table[:15],
        "current_uniprot_lists_both_nucleus_and_cytoplasm": {
            "errors": [de, len(err_acc)], "correct": [do, len(ok_acc)],
            "share_errors": round(de / len(err_acc), 3), "share_correct": round(do / len(ok_acc), 3),
            "odds_ratio": round(float(odds), 2), "p": float(p_dual)}}

    with open(os.path.join(RES, "biology_checks.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")

    md = ["| | Expectation (written before the results) | Operational test | Result | Held |",
          "|---|---|---|---|---|"]
    text = {
        "E1": "Nucleus-Cytoplasm confusion is the largest single source of error",
        "E2": "Misclassified secretory-pathway proteins mostly land in another secretory class",
        "E3": "Mitochondrion-Plastid confusion exceeds what class sizes predict",
        "E4": "Golgi, Lysosome/Vacuole and Peroxisome have the lowest F1",
        "E5": "Deleting residues 1-30 hurts Mitochondrion, Plastid, Extracellular and ER most",
        "E6": "Peroxisome loses more from the C-terminal than from the N-terminal deletion",
        "E7": "Attention concentrates on signal peptides and transit peptides",
        "E8": "Per-class F1 rises with class size"}
    result = {
        "E1": "%s: %.0f" % tuple(E["E1"]["top_pairs"][0]),
        "E2": "%.2f" % E["E2"]["share"],
        "E3": "ratio %.2f (%.1f observed, %.1f expected)" % (E["E3"]["ratio"],
                                                            E["E3"]["observed"],
                                                            E["E3"]["expected"]),
        "E4": ", ".join("%s %.3f" % (a, b) for a, b in E["E4"]["lowest_three"]),
        "E5": ", ".join("%s %+.3f" % (c, v) for c, v in E["E5"]["n_specific_loss"].items()),
        "E6": "C30 %.3f vs N30 %.3f of %d" % (E["E6"]["loss_C30"], E["E6"]["loss_N30"],
                                             E["E6"]["n"]),
        "E7": ", ".join("%s %.2f (n=%d)" % (t, E["E7"]["per_type"][t]["median_ratio"],
                                            E["E7"]["per_type"][t]["n"])
                        for t in E7_TYPES if t in E["E7"]["per_type"]),
        "E8": "rho %.2f, p %.3f" % (E["E8"]["rho"], E["E8"]["p"])}
    for k in sorted(E):
        held = E[k]["held"]
        if isinstance(held, dict):
            held = ", ".join("%s %s" % (t, "yes" if v else "no") for t, v in held.items())
        else:
            held = "yes" if held else "no"
        md.append("| %s | %s | %s | %s | %s |" % (k, text[k], E[k]["test"], result[k], held))
    with open(os.path.join(RES, "biology_checks.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
