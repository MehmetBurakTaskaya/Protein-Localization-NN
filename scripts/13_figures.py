"""Draw the figures from stored outputs only (no model is run).

    python scripts/13_figures.py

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
import pandas as pd  # noqa: E402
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
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=200, bbox_inches="tight")
    plt.close(fig)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")


def fig1(m, bio, prot):
    tm, ref = m["jobs"]["test"]["models"], m["reference"]["deeploc_test"]
    n_train = prot[prot["set"] == "train"]["label"].value_counts()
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


def fig4(bio, prot):
    per = bio["expectations"]["E7"]["per_type"]
    order = [t for t in ["NLS", "MT", "TM", "GPI", "SP", "TH", "CH", "PTS"] if t in per]
    full = {"SP": "signal peptide", "MT": "mitochondrial transit", "CH": "chloroplast transit",
            "TH": "thylakoid transit", "TM": "first transmembrane", "NLS": "nuclear localization",
            "GPI": "GPI anchor", "PTS": "peroxisomal targeting"}
    with np.load(os.path.join(RES, "predictions", "attention_c_test.npz")) as z:
        accs, off = list(z["accs"]), z["offsets"]
        att = np.mean([z["seed%d" % s].astype(np.float32) for s in SEEDS], axis=0)
    labels = prot.set_index("acc").loc[accs, "label"].values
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
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    fig1(m, bio, prot)
    fig2(m)
    fig3(bio)
    fig4(bio, prot)
    print("figures written to %s" % FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
