"""Remove HPA proteins homologous to the training data (MMseqs2), as fixed in the plan.

    python scripts/v2/03_homology.py

Query: the 1,717 HPA proteins. Target: the 11,036 training and validation proteins of version 1.
Search with MMseqs2 at sensitivity 7.5 and a permissive E-value, then remove an HPA protein if any
alignment covers at least 80 % of the shorter sequence and has either at least 30 % identity or an
E-value of at most 1e-6 (the criterion DeepLoc used to partition its own data).

Writes the `clean` column into data/processed/v2_hpa.parquet, the ids kept in
results/v2/hpa_clean_ids.txt and the counts in results/v2/hpa_homology.json.
"""

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import v2common as V  # noqa: E402

common = V.common
MMSEQS = os.path.join(V.TOOLS, "mmseqs", "mmseqs.bat")
COLS = ["query", "target", "fident", "alnlen", "evalue", "qstart", "qend", "tstart", "tend",
        "qlen", "tlen"]
MIN_ID, MAX_E, MIN_COV = 0.30, 1e-6, 0.80


def shorter_coverage(h):
    """Fraction of the shorter of the two sequences that the alignment covers."""
    q_cov = (h["qend"] - h["qstart"] + 1) / h["qlen"]
    t_cov = (h["tend"] - h["tstart"] + 1) / h["tlen"]
    return q_cov.where(h["qlen"] <= h["tlen"], t_cov)


def is_homologous(h):
    cov = shorter_coverage(h)
    return (cov >= MIN_COV) & ((h["fident"] >= MIN_ID) | (h["evalue"] <= MAX_E))


def write_fasta(path, ids, seqs):
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for i, s in zip(ids, seqs):
            fh.write(">%s\n%s\n" % (i, s))


def main():
    hpa = pd.read_parquet(V.HPA_TABLE)
    prot = pd.read_parquet(os.path.join(common.PROCESSED, "proteins.parquet"))
    target = prot[prot["set"].isin(["train", "val"])]
    work = os.path.join(common.PROCESSED, "v2_homology")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    q, t, out = (os.path.join(work, n) for n in ("hpa.fasta", "train_val.fasta", "hits.m8"))
    write_fasta(q, hpa["acc"], hpa["seq"])
    write_fasta(t, target["acc"], target["seq"])
    cmd = ["cmd", "/c", MMSEQS, "easy-search", q, t, out, os.path.join(work, "tmp"),
           "-s", "7.5", "-e", "10", "--max-seqs", "2000", "--threads", "8",
           "--format-output", ",".join(COLS)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.exists(out):
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        raise SystemExit("MMseqs2 failed")
    hits = pd.read_csv(out, sep="\t", names=COLS)
    hom = hits[is_homologous(hits)]
    removed = set(hom["query"])
    hpa["clean"] = ~hpa["acc"].isin(removed)
    hpa.to_parquet(V.HPA_TABLE, index=False)

    version = subprocess.run(["cmd", "/c", MMSEQS, "version"], capture_output=True,
                             text=True).stdout.strip()
    clean = hpa[hpa["clean"]]
    report = {
        "mmseqs2_version": version,
        "parameters": {"sensitivity": 7.5, "search_evalue": 10, "max_seqs": 2000,
                       "remove_if": "shorter-sequence coverage >= %.2f and (identity >= %.2f "
                                    "or E <= %g)" % (MIN_COV, MIN_ID, MAX_E)},
        "hpa_proteins": len(hpa), "with_any_hit": int(hits["query"].nunique()),
        "removed": len(removed), "kept": int(hpa["clean"].sum()),
        "removed_by_identity": int(hits[(shorter_coverage(hits) >= MIN_COV) &
                                        (hits["fident"] >= MIN_ID)]["query"].nunique()),
        "removed_by_evalue_only": int(hits[(shorter_coverage(hits) >= MIN_COV) &
                                           (hits["fident"] < MIN_ID) &
                                           (hits["evalue"] <= MAX_E)]["query"].nunique()),
        "kept_labels_per_protein": {int(k): int(v) for k, v in
                                    clean["n_labels"].value_counts().items()},
        "kept_any_label_by_class": {c: int(clean["y_" + c].sum()) for c in common.CLASSES
                                    if clean["y_" + c].sum()},
        "max_identity_of_kept_with_80pct_coverage": float(
            hits[(shorter_coverage(hits) >= MIN_COV) & ~hits["query"].isin(removed)]["fident"]
            .max()) if len(hits) else None,
    }
    os.makedirs(V.RES, exist_ok=True)
    with open(os.path.join(V.RES, "hpa_homology.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(V.RES, "hpa_clean_ids.txt"), "w", encoding="ascii",
              newline="\n") as fh:
        fh.write("\n".join(sorted(clean["acc"])) + "\n")
    shutil.rmtree(os.path.join(work, "tmp"), ignore_errors=True)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
