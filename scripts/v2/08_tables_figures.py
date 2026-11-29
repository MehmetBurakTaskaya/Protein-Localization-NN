"""Version 2 tables, expectation checks and summary figure, from stored outputs only.

    python scripts/v2/08_tables_figures.py [--res results/v2]

Writes results/v2/results_table.md, results/v2/expectations.md and .json, and
figures/v2/fig_v2_summary.png (+ pdf).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import v2common as V  # noqa: E402

common = V.common
SEEDS = [1337, 1338, 1339]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
    "legend.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"v1_c": "v1: ESM-2 35M, attention", "v1_a": "v1: ESM-2 35M, mean",
         "v1_b": "v1: ESM-2 35M, mean + first 30", "v2_c": "v2: %s, attention (primary)",
         "v2_a": "v2: %s, mean", "v2_d": "v2: %s, mean + last 10",
         "v2_af": "v2: %s, mean, focal loss"}
SHORT = {"Nucleus": "Nucleus", "Cytoplasm": "Cytoplasm", "Cell.membrane": "Cell membrane",
         "Mitochondrion": "Mitochondrion", "Endoplasmic.reticulum": "ER",
         "Golgi.apparatus": "Golgi", "Lysosome/Vacuole": "Lysosome/Vacuole",
         "Peroxisome": "Peroxisome"}


def pm(s, k):
    return "%.3f ± %.3f" % (s[k]["mean"], s[k]["sd"])


def name(g, size):
    return NAMES[g] % size if "%s" in NAMES[g] else NAMES[g]


def num(x):
    return np.nan if x is None else x


def sens(models, g, cls):
    return float(np.nanmean([num(models["%s_s%d" % (g, s)]["per_class"][cls]["sensitivity"])
                             for s in SEEDS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=V.RES)
    ap.add_argument("--fig", default=V.FIG)
    args = ap.parse_args()
    m = json.load(open(os.path.join(args.res, "final_metrics.json"), encoding="utf-8"))
    v1 = json.load(open(os.path.join(common.ROOT, "results", "final_metrics.json"),
                        encoding="utf-8"))
    size = m["model"].split("_")[2]
    hc, ha = m["jobs"]["hpa"]["clean"], m["jobs"]["hpa"]["all"]
    test, hard = m["jobs"]["test"], m["jobs"]["hard"]
    groups_v2 = ["v2_c", "v2_a", "v2_d", "v2_af"]
    groups_hpa = ["v1_a", "v1_b", "v1_c"] + groups_v2

    md = ["### HPA, cleaned of homologs of the training data (%d proteins)" % hc["models"]
          ["v2_c_s1337"]["n"], "",
          "| Model | Exact match | Hit rate | Jaccard | macro-F1 (8 HPA classes) |",
          "|---|---|---|---|---|"]
    for g in groups_hpa:
        s = hc["seed_summary"][g]
        md.append("| %s | %s | %s | %s | %s |" % (name(g, size), pm(s, "exact_match"),
                                                 pm(s, "hit_rate"), pm(s, "jaccard"),
                                                 pm(s, "macro_f1")))
    b = hc["bootstrap"]
    md += ["", "Paired bootstrap on exact match (2,000 resamples): v2 (c) − v1 (c) %+.3f "
           "[%+.3f, %+.3f]; v2 (c) − v2 (a) %+.3f [%+.3f, %+.3f]." % (
               b["v2_c_minus_v1_c"]["difference"], *b["v2_c_minus_v1_c"]["ci95"],
               b["v2_c_minus_v2_a"]["difference"], *b["v2_c_minus_v2_a"]["ci95"]), "",
           "**Main claim of version 2:** %s." % m["main_claim"]["verdict"], ""]

    md += ["### HPA, all 1,717 proteins, beside the published values", "",
           "| Model | Exact match | Jaccard | micro-F1 | macro-F1 |", "|---|---|---|---|---|"]
    for g in ["v1_c", "v2_c"]:
        s = ha["seed_summary"][g]
        md.append("| %s | %s | %s | %s | %s |" % (name(g, size), pm(s, "exact_match"),
                                                 pm(s, "jaccard"), pm(s, "micro_f1"),
                                                 pm(s, "macro_f1")))
    for pub, v in m["published_hpa"].items():
        md.append("| %s (published) | %.2f | %.2f | %.2f | %.2f |" % (
            pub, v["accuracy"], v["jaccard"], v["micro_f1"], v["macro_f1"]))
    md += ["", m["published_note"], ""]

    cls6 = ["Cytoplasm", "Nucleus", "Cell.membrane", "Mitochondrion", "Endoplasmic.reticulum",
            "Golgi.apparatus"]
    md += ["### MCC per location on all HPA proteins", "",
           "| Model | " + " | ".join(SHORT[c] for c in cls6) + " |", "|---|" + "---|" * 6]
    for g in ["v1_c", "v2_c"]:
        vals = [np.nanmean([num(ha["models"]["%s_s%d" % (g, s)]["per_class"][c]["mcc"])
                            for s in SEEDS]) for c in cls6]
        md.append("| %s | %s |" % (name(g, size), " | ".join("%.2f" % x for x in vals)))
    for pub, v in m["published_hpa"].items():
        md.append("| %s (published) | %s |" % (pub, " | ".join("%.2f" % v["mcc"][c]
                                                               for c in cls6)))

    v1t, v1h = v1["jobs"]["test"]["seed_summary"], v1["jobs"]["hard"]["seed_summary"]
    md += ["", "### setDeepLoc and setHARD, a second look (both were seen in version 1)", "",
           "| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |", "|---|---|---|---|---|",
           "| v1: ESM-2 35M, attention | %s | %s | %s | %s |" % (
               pm(v1t["c"], "q10"), pm(v1t["c"], "gorodkin"), pm(v1t["c"], "macro_f1"),
               pm(v1h["c"], "q10"))]
    for g in groups_v2:
        s, h = test["seed_summary"][g], hard["seed_summary"][g]
        md.append("| %s | %s | %s | %s | %s |" % (name(g, size), pm(s, "q10"), pm(s, "gorodkin"),
                                                 pm(s, "macro_f1"), pm(h, "q10")))
    md.append("| DeepLoc 1.0 (published) | 0.7797 | 0.7347 | — | — |")
    md.append("| Light attention, ProtT5 3B (published) | 0.860 | — | — | 0.652 |")
    os.makedirs(args.res, exist_ok=True)
    with open(os.path.join(args.res, "results_table.md"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("\n".join(md) + "\n")

    # expectations of the plan (operational tests fixed before any version 2 result)
    E = {}
    e1 = b["v2_c_minus_v1_c"]
    E["E1v2"] = {"text": "v2 (c) beats v1 (c) on HPA-clean (95 % interval above zero)",
                 "value": e1, "held": e1["above_zero"]}
    e2 = b["v2_c_minus_v2_a"]
    E["E2v2"] = {"text": "v2 (c) is not worse than v2 (a) on HPA-clean (difference >= 0)",
                 "value": e2, "held": e2["difference"] >= 0}
    tm = test["models"]
    pd_, pa = sens(tm, "v2_d", "Peroxisome"), sens(tm, "v2_a", "Peroxisome")
    E["E3v2"] = {"text": "the C-terminal window (d) raises peroxisome sensitivity over (a), setDeepLoc",
                 "value": {"d": pd_, "a": pa, "d_proteins": pd_ * 30, "a_proteins": pa * 30},
                 "held": pd_ > pa}
    ts = test["seed_summary"]
    f_mf, a_mf = ts["v2_af"]["macro_f1"]["mean"], ts["v2_a"]["macro_f1"]["mean"]
    f_q, a_q = ts["v2_af"]["q10"]["mean"], ts["v2_a"]["q10"]["mean"]
    hs = hc["seed_summary"]
    hf_mf, ha_mf = hs["v2_af"]["macro_f1"]["mean"], hs["v2_a"]["macro_f1"]["mean"]
    hf_x, ha_x = hs["v2_af"]["exact_match"]["mean"], hs["v2_a"]["exact_match"]["mean"]
    E["E4v2"] = {"text": "focal loss raises macro-F1 and lowers Q10 / exact match against (a)",
                 "value": {"setDeepLoc": {"macro_f1": [f_mf, a_mf], "q10": [f_q, a_q]},
                           "hpa_clean": {"macro_f1": [hf_mf, ha_mf], "exact": [hf_x, ha_x]}},
                 "held_setDeepLoc": f_mf > a_mf and f_q < a_q,
                 "held_hpa_clean": hf_mf > ha_mf and hf_x < ha_x}
    E["E4v2"]["held"] = E["E4v2"]["held_setDeepLoc"] and E["E4v2"]["held_hpa_clean"]
    gaps = {g: ts[g]["q10"]["mean"] - hs[g]["exact_match"]["mean"] for g in groups_v2}
    E["E5v2"] = {"text": "every v2 model scores at least 15 points lower on HPA-clean (exact match) "
                         "than on setDeepLoc (Q10)", "value": gaps,
                 "held": all(v >= 0.15 for v in gaps.values())}
    with open(os.path.join(args.res, "expectations.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(E, fh, indent=1)
        fh.write("\n")
    rows = ["| | Expectation (written before the results) | Held |", "|---|---|---|"]
    for k, v in E.items():
        rows.append("| %s | %s | %s |" % (k, v["text"], "yes" if v["held"] else "no"))
    with open(os.path.join(args.res, "expectations.md"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")

    # summary figure
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.6, 4.0),
                                     gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    rows1 = [("v1_c", "v1 · 35M · attention"), ("v2_a", "v2 · %s · mean" % size),
             ("v2_c", "v2 · %s · attention" % size)]
    for ax, key, src, label in [(a1, "exact_match", hs, "Exact match, HPA-clean (%d proteins)"
                                 % hc["models"]["v2_c_s1337"]["n"]),
                                (a2, "q10", None, "Q10, setDeepLoc (2,773 proteins, second look)")]:
        ax.grid(True, axis="x")
        for y, (g, lab) in enumerate(rows1):
            s = (src[g] if src is not None else (v1t["c"] if g == "v1_c" else ts[g]))[key]
            col = ORANGE if g.startswith("v1") else BLUE
            ax.errorbar(s["mean"], y, xerr=s["sd"], fmt="o", color=col, ms=7, capsize=3,
                        mec=SURFACE, mew=1.2, zorder=3)
            ax.text(s["mean"], y - 0.28, "%.3f" % s["mean"], color=INK2, fontsize=8.5,
                    ha="center")
        ax.set_yticks(range(len(rows1)), [r[1] for r in rows1])
        ax.set_ylim(len(rows1) - 0.5, -0.9)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(label)
    a1.axvline(m["published_hpa"]["LAProtT5 (single label, DeepLoc 1.0 data)"]["accuracy"],
               color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    a1.text(m["published_hpa"]["LAProtT5 (single label, DeepLoc 1.0 data)"]["accuracy"], -0.75,
            " LAProtT5, all HPA 0.45", color=MUTED, fontsize=7.5, va="center")
    a1.set_title("Untouched test set", pad=8)
    for x, t in [(0.7797, " DeepLoc 0.780"), (0.860, " ProtT5 3B 0.860")]:
        a2.axvline(x, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
        a2.text(x, -0.75, t, color=MUTED, fontsize=7.5, va="center")
    a2.set_title("DeepLoc test set", pad=8)

    cls = ["Nucleus", "Cytoplasm", "Cell.membrane", "Mitochondrion", "Endoplasmic.reticulum",
           "Golgi.apparatus"]
    yy = np.arange(len(cls))
    a3.grid(True, axis="x")
    for off, (g, col, mk, lab) in zip([-0.18, 0.0, 0.18], [
            ("v1_c", ORANGE, "s", "v1 · 35M"), ("v2_c", BLUE, "o", "v2 · %s" % size),
            ("pub", AQUA, "^", "LAProtT5 (published)")]):
        if g == "pub":
            vals = [m["published_hpa"]["LAProtT5 (single label, DeepLoc 1.0 data)"]["mcc"][c]
                    for c in cls]
        else:
            vals = [np.nanmean([num(ha["models"]["%s_s%d" % (g, s)]["per_class"][c]["mcc"])
                                for s in SEEDS]) for c in cls]
        a3.scatter(vals, yy + off, s=34, color=col, marker=mk, label=lab, zorder=3,
                   edgecolors=SURFACE, linewidths=1.0)
    a3.set_yticks(yy, [SHORT[c] for c in cls])
    a3.set_ylim(len(cls) - 0.5, -0.5)
    a3.tick_params(axis="y", length=0)
    a3.set_xlabel("MCC per location, all HPA proteins")
    a3.set_title("Per location, beside the published model", pad=8)
    a3.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout(w_pad=2.5)
    os.makedirs(args.fig, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.fig, "fig_v2_summary.%s" % ext), dpi=200,
                    bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)
    print("version 2 tables and figure written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
