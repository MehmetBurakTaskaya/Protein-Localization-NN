"""Draw the figures from the files in results/ only (no model is run, no data needed).

    python scripts/13_figures.py

fig0  summary for the top of the README
fig1  per-class F1 against training-set class size
fig2  confusion matrix of the primary model on setDeepLoc
fig3  per-class sensitivity lost to each deletion variant
fig4  where the attention-pooling head looks: enrichment over annotated sorting signals, and
      the mean attention profile over the first 60 residues
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import common  # noqa: E402

RES = os.path.join(common.ROOT, "results")
FIG = os.path.join(common.ROOT, "figures")
SEEDS = [1337, 1338, 1339]

# Validated categorical slots 1-3 (all-pairs safe), chrome and the sequential blue ramp
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
        "#0d366b"]
SHORT = {"Nucleus": "Nucleus", "Cytoplasm": "Cytoplasm", "Extracellular": "Extracellular",
         "Mitochondrion": "Mitochondrion", "Cell.membrane": "Cell membrane",
         "Endoplasmic.reticulum": "ER", "Plastid": "Plastid", "Golgi.apparatus": "Golgi",
         "Lysosome/Vacuole": "Lysosome/Vacuole", "Peroxisome": "Peroxisome"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False, "legend.labelcolor": INK2, "axes.spines.top": False,
    "axes.spines.right": False})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        # no creation date in the PDF, so that a rebuild gives identical bytes
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=200, bbox_inches="tight",
                    metadata=meta)
    plt.close(fig)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")


def footnote(ax, text):
    ax.text(0, -0.30, text, transform=ax.transAxes, color=INK2, fontsize=8.5, va="top")


def fig0(m, bio):
    test = m["jobs"]["test"]
    ref, la = m["reference"]["deeploc_test"], m["reference"]["light_attention_prott5"]
    boot = test["bootstrap"]["b_minus_a"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8),
                             gridspec_kw={"hspace": 0.68, "wspace": 0.75})
    (a1, a2), (a3, a4) = axes

    rows = [("Baseline: logistic regression,\n95 sequence features",
             test["models"]["logreg"]["q10"], 0.0, ORANGE),
            ("ESM-2 35M, (a) mean", test["seed_summary"]["a"]["q10"]["mean"],
             test["seed_summary"]["a"]["q10"]["sd"], BLUE),
            ("ESM-2 35M, (b) mean + first 30\n(primary)", test["seed_summary"]["b"]["q10"]["mean"],
             test["seed_summary"]["b"]["q10"]["sd"], BLUE),
            ("ESM-2 35M, (c) attention", test["seed_summary"]["c"]["q10"]["mean"],
             test["seed_summary"]["c"]["q10"]["sd"], BLUE)]
    yy = np.arange(len(rows))
    a1.grid(True, axis="x")
    for y, (label, v, sd, col) in zip(yy, rows):
        a1.errorbar(v, y, xerr=sd if sd else None, fmt="o", color=col, ms=7, capsize=3,
                    zorder=3, mec=SURFACE, mew=1.2)
        text = "%.3f%s" % (v, " ± %.3f" % sd if sd else "")
        if sd:   # left of the dot, clear of the reference lines on the right
            a1.text(v - 0.012, y, text, color=INK2, fontsize=8.5, ha="right", va="center")
        else:
            a1.text(v + 0.012, y, text, color=INK2, fontsize=8.5, ha="left", va="center")
    for x, name, side in [(ref["published"]["q10"], "DeepLoc 1.0 (2017)\n0.780", "right"),
                          (la["setDeepLoc_q10"], "ProtT5 3B +\nlight attention\n0.860", "left")]:
        a1.axvline(x, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
        a1.text(x + (0.006 if side == "left" else -0.006), -1.05, name, color=MUTED,
                fontsize=7.5, ha=side, va="top", zorder=4,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0))
    a1.set_yticks(yy, [r[0] for r in rows])
    a1.set_ylim(len(rows) - 0.5, -1.15)
    a1.set_xlim(0.55, 0.95)
    a1.tick_params(axis="y", length=0)
    a1.set_xlabel("Q10 accuracy, setDeepLoc (2,773 test proteins)")
    a1.set_title("Close to DeepLoc with a 35M model", pad=8)
    footnote(a1, "Pass mark (Q10 ≥ 0.750) met. Adding the first-30 mean\n"
                 "did not help overall: (b) − (a) %+.3f [%+.3f, %+.3f]."
             % (boot["difference"], boot["ci95"][0], boot["ci95"][1]))

    abl = bio["secondary"]["ablation"]["b"]
    classes = ["Mitochondrion", "Plastid", "Extracellular", "Golgi.apparatus", "Nucleus",
               "Cytoplasm"]
    yy = np.arange(len(classes))
    full = [abl["per_class"][c]["sens_full"] for c in classes]
    cut = [abl["per_class"][c]["sens_full"] - abl["per_class"][c]["loss_N30"] for c in classes]
    a2.grid(True, axis="x")
    for y, f, c in zip(yy, full, cut):
        a2.plot([c, f], [y, y], color=AXIS, linewidth=2, zorder=2)
    a2.scatter(full, yy, s=46, color=BLUE, zorder=3, edgecolors=SURFACE, linewidths=1.2,
               label="full sequence")
    a2.scatter(cut, yy, s=46, color=ORANGE, marker="s", zorder=3, edgecolors=SURFACE,
               linewidths=1.2, label="residues 1-30 deleted")
    a2.set_yticks(yy, [SHORT[c] for c in classes])
    a2.set_ylim(len(classes) - 0.5, -0.5)
    a2.set_xlim(0, 1)
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("Sensitivity, primary model (b)")
    a2.set_title("Deleting residues 1-30 removes organelle targeting", pad=8)
    a2.legend(loc="lower left", fontsize=8, handletextpad=0.3)
    q = abl["q10"]
    footnote(a2, "Q10 %.3f → %.3f. Deleting 30 middle or C-terminal\nresidues costs %.1f and "
                 "%.1f points." % (q["full"], q["N30"], 100 * (q["full"] - q["M30"]),
                                   100 * (q["full"] - q["C30"])))

    per = bio["expectations"]["E7"]["per_type"]
    order = ["MT", "SP", "CH", "TM", "NLS", "PTS"]
    names = {"MT": "mitochondrial transit", "SP": "signal peptide", "CH": "chloroplast transit",
             "TM": "first transmembrane", "NLS": "nuclear localization",
             "PTS": "peroxisomal targeting"}
    yy = np.arange(len(order))
    med = [per[t]["median_ratio"] for t in order]
    a3.grid(True, axis="x")
    a3.scatter(med, yy, s=46, color=[ORANGE if t == "PTS" else BLUE for t in order], zorder=3,
               edgecolors=SURFACE, linewidths=1.2)
    for y, v in zip(yy, med):
        a3.text(v * 1.12, y + 0.05, "%.1f×" % v, color=INK2, fontsize=8.5, va="center")
    a3.axvline(1, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    a3.text(1.06, -0.42, "uniform", color=MUTED, fontsize=7.5, va="center")
    a3.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    a3.set_xticks(ticks, ["%g" % t for t in ticks])
    a3.minorticks_off()
    a3.set_xlim(0.4, 30)
    a3.set_yticks(yy, ["%s (n=%d)" % (names[t], per[t]["n"]) for t in order])
    a3.set_ylim(len(order) - 0.5, -0.5)
    a3.tick_params(axis="y", length=0)
    a3.set_xlabel("Attention in the annotated signal / uniform (median)")
    a3.set_title("Attention lands on targeting signals", pad=8)
    sens_per = abl["per_class"]["Peroxisome"]["sens_full"]
    footnote(a3, "Pooling (c), 186 test proteins with mapped signals. The\nperoxisomal signal "
                 "is not used: %.0f of 30 peroxisomal proteins found." % (sens_per * 30))
    version2_panel(a4, test)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.95, bottom=0.12)
    save(fig, "fig0_summary")


def version2_panel(ax, test_v1):
    """Version 1 against version 2 (ESM-2 150M), both with attention pooling."""
    path = os.path.join(RES, "v2", "final_metrics.json")
    if not os.path.exists(path):
        ax.set_visible(False)
        return
    m2 = json.load(open(path, encoding="utf-8"))
    size = m2["model"].split("_")[2]
    deep = [(test_v1["seed_summary"]["c"]["q10"], "v1 · 35M", ORANGE, "s"),
            (m2["jobs"]["test"]["seed_summary"]["v2_c"]["q10"], "v2 · %s" % size, BLUE, "o")]
    hpa = m2["jobs"]["hpa"]["clean"]["seed_summary"]
    new = [(hpa["v1_c"]["exact_match"], "v1 · 35M", ORANGE, "s"),
           (hpa["v2_c"]["exact_match"], "v2 · %s" % size, BLUE, "o")]
    ax.grid(True, axis="x")
    labels = []
    for y, (s, lab, col, mk) in zip([0, 1, 3, 4], deep + new):
        ax.errorbar(s["mean"], y, xerr=s["sd"], fmt=mk, color=col, ms=7, capsize=3, zorder=3,
                    mec=SURFACE, mew=1.2)
        ax.text(s["mean"] + 0.02, y, "%.3f" % s["mean"], color=INK2, fontsize=8.5, va="center")
        labels.append(lab)
    ax.plot([0.7797, 0.7797], [-0.5, 1.5], color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(0.7797, -0.62, "DeepLoc 0.780", color=MUTED, fontsize=7.5, ha="center", va="bottom",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0))
    ax.text(0.33, -0.95, "DeepLoc test set (seen in v1): Q10", color=INK, fontsize=8.5,
            va="center")
    ax.text(0.33, 2.15, "Untouched HPA set: exact match", color=INK, fontsize=8.5, va="center")
    ax.set_yticks([0, 1, 3, 4], labels)
    ax.set_ylim(4.6, -1.3)
    ax.set_xlim(0.33, 0.9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Score, attention pooling, mean of 3 seeds")
    ax.set_title("Version 2: a four times larger model", pad=8)
    b = m2["jobs"]["hpa"]["clean"]["bootstrap"]["v2_c_minus_v1_c"]
    footnote(ax, "Better on data seen before; on the untouched set\nv2 − v1 = %+.3f [%+.3f, %+.3f], "
                 "within noise." % (b["difference"], b["ci95"][0], b["ci95"][1]))


def fig1(m, bio, splits):
    tm, ref = m["jobs"]["test"]["models"], m["reference"]["deeploc_test"]
    n_train = splits["per_class"]["train"]
    x = np.array([n_train[c] for c in common.CLASSES])
    series = [
        ("ESM-2 35M, pooling (b) (mean of 3 seeds)", BLUE, "o",
         [np.mean([tm["b_s%d" % s]["per_class"][c]["f1"] for s in SEEDS])
          for c in common.CLASSES]),
        ("Baseline, logistic regression", ORANGE, "s",
         [tm["logreg"]["per_class"][c]["f1"] for c in common.CLASSES]),
        ("DeepLoc 1.0 (from its Table 5)", AQUA, "^",
         [ref["per_class"][c]["f1"] for c in common.CLASSES])]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.grid(True, axis="y")
    for label, col, mk, y in series:
        ax.scatter(x, y, s=38, color=col, marker=mk, label=label, zorder=3,
                   edgecolors=SURFACE, linewidths=1.2)
    yb = series[0][3]
    offsets = {"Peroxisome": (6, 4), "Lysosome/Vacuole": (7, 4), "Golgi.apparatus": (6, 2),
               "Endoplasmic.reticulum": (6, -3), "Plastid": (6, 3), "Cell.membrane": (-7, 5),
               "Mitochondrion": (6, 2), "Extracellular": (6, 2), "Cytoplasm": (6, -10),
               "Nucleus": (-8, 6)}
    for xi, yi, c in zip(x, yb, common.CLASSES):
        dx, dy = offsets[c]
        ax.annotate(SHORT[c], (xi, yi), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=INK2, ha="right" if dx < 0 else "left")
    ax.set_xscale("log")
    ax.set_xlabel("Training proteins in the class (log scale)")
    ax.set_ylabel("F1 on setDeepLoc")
    ax.set_ylim(-0.03, 1.0)
    ax.set_title("Per-class F1 rises with class size", pad=18)
    rho = bio["expectations"]["E8"]["rho"]
    subtitle(ax, "Spearman rho %.2f for the ESM-2 model (10 classes)" % rho)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig1_per_class_f1_vs_size")


def fig2(m):
    tm = m["jobs"]["test"]["models"]
    cm = np.mean([np.array(tm["b_s%d" % s]["confusion"]) for s in SEEDS], axis=0)
    frac = cm / cm.sum(1, keepdims=True)
    names = [SHORT[c] for c in common.CLASSES]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    ax.pcolormesh(frac, cmap=cmap, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=1.5)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 0.5:
                ax.text(j + 0.5, i + 0.5, "%.0f" % cm[i, j], ha="center", va="center",
                        fontsize=7.5, color="#ffffff" if frac[i, j] > 0.45 else INK)
    ax.set_xticks(np.arange(10) + 0.5, names, rotation=45, ha="right")
    ax.set_yticks(np.arange(10) + 0.5, names)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True class")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where the primary model goes wrong", pad=18)
    subtitle(ax, "setDeepLoc, pooling (b), mean of 3 seeds. Cell: proteins; shade: share of the row")
    save(fig, "fig2_confusion_primary")


def fig3(bio):
    abl = bio["secondary"]["ablation"]["b"]
    names = [SHORT[c] for c in common.CLASSES]
    n_test = {c: abl["per_class"][c] for c in common.CLASSES}
    vals = {v: [n_test[c]["loss_%s" % v] for c in common.CLASSES] for v in common.VARIANTS}
    q = abl["q10"]
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.grid(True, axis="x")
    h = 0.26
    y = np.arange(10)
    spec = [("N30", "residues 1-30 deleted", BLUE), ("M30", "30 middle residues deleted", ORANGE),
            ("C30", "last 30 residues deleted", AQUA)]
    for k, (v, label, col) in enumerate(spec):
        ax.barh(y + (k - 1) * h, vals[v], height=h * 0.9, color=col, zorder=3,
                label="%s: %s (Q10 %.3f)" % (v, label, q[v]))
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Sensitivity lost (full sequence minus deletion variant)")
    ax.tick_params(axis="y", length=0)
    ax.set_title("Deleting the N-terminus removes mitochondrial and plastid targeting", pad=18)
    subtitle(ax, "Trained heads unchanged, sequences re-embedded; full-sequence Q10 %.3f"
             % q["full"])
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "fig3_deletion_ablation")


def fig4(bio):
    per = bio["expectations"]["E7"]["per_type"]
    order = [t for t in ["NLS", "MT", "TM", "GPI", "SP", "TH", "CH", "PTS"] if t in per]
    full = {"SP": "signal peptide", "MT": "mitochondrial transit", "CH": "chloroplast transit",
            "TH": "thylakoid transit", "TM": "first transmembrane", "NLS": "nuclear localization",
            "GPI": "GPI anchor", "PTS": "peroxisomal targeting"}
    with np.load(os.path.join(RES, "predictions", "attention_c_test.npz")) as z:
        accs, off = list(z["accs"]), z["offsets"]
        att = np.mean([z["seed%d" % s].astype(np.float32) for s in SEEDS], axis=0)
    with np.load(os.path.join(RES, "predictions", "test.npz")) as z:
        if list(z["accs"]) != accs:
            raise SystemExit("attention and predictions are not aligned")
        labels = np.array(common.CLASSES)[z["labels"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    yy = np.arange(len(order))
    med = [per[t]["median_ratio"] for t in order]
    a1.grid(True, axis="x")
    a1.scatter(med, yy, s=40, color=BLUE, zorder=3, edgecolors=SURFACE, linewidths=1.2)
    a1.axvline(1, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    a1.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    a1.set_xticks(ticks, ["%g" % t for t in ticks])
    a1.minorticks_off()
    a1.set_yticks(yy, ["%s (n=%d)" % (full[t], per[t]["n"]) for t in order])
    a1.invert_yaxis()
    a1.tick_params(axis="y", length=0)
    a1.set_xlabel("Attention in the signal / expected if uniform (median)")
    a1.text(1.06, len(order) - 1.5, "uniform", color=MUTED, fontsize=7.5, va="center")
    a1.set_title("Attention sits on annotated signals", pad=18)
    subtitle(a1, "186 test proteins with experimentally mapped signals")

    win = 60
    spec = [("Mitochondrion", BLUE, "-"), ("Extracellular", ORANGE, "--"),
            ("Nucleus", AQUA, ":")]
    a2.grid(True, axis="y")
    ends = []
    for cls, col, ls in spec:
        prof = [att[off[k]:off[k] + win] * (off[k + 1] - off[k])
                for k in range(len(accs)) if labels[k] == cls and off[k + 1] - off[k] >= win]
        mean = np.mean(prof, axis=0)
        a2.plot(np.arange(1, win + 1), mean, color=col, linewidth=2, linestyle=ls,
                label="%s (n=%d)" % (SHORT[cls], len(prof)))
        ends.append([float(np.exp(np.log(mean[-6:]).mean())), SHORT[cls]])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least a factor 1.4 apart (log axis)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.4)
    for yv, name in ends:
        a2.text(win + 1.5, yv, name, color=INK2, fontsize=7.5, va="center")
    a2.plot([1, win], [1, 1], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    a2.set_yscale("log")
    a2.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    a2.minorticks_off()
    a2.set_xlim(1, win + 12)
    a2.set_xlabel("Residue position from the N-terminus")
    a2.set_ylabel("Attention relative to uniform")
    a2.set_title("Mean attention over the first 60 residues", pad=18)
    subtitle(a2, "Pooling (c), mean of 3 seeds, setDeepLoc proteins of 60+ residues")
    a2.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout(w_pad=3)
    save(fig, "fig4_attention")


def main():
    m = json.load(open(os.path.join(RES, "final_metrics.json"), encoding="utf-8"))
    bio = json.load(open(os.path.join(RES, "biology_checks.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(RES, "dataset_splits.json"), encoding="utf-8"))
    fig0(m, bio)
    fig1(m, bio, splits)
    fig2(m)
    fig3(bio)
    fig4(bio)
    print("figures written to %s" % FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
