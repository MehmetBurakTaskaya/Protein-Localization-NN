"""Build the HPA table of version 2: data/processed/v2_hpa.parquet.

    python scripts/v2/02_build_hpa.py

One row per HPA protein: its Ensembl protein id, sequence, the set of true locations (a protein
can have up to three), one 0/1 column per class of version 1, and the length the language model
sees after the 1,022-residue cut. Counts go to results/v2/hpa_summary.json.
"""

import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import v2common as V  # noqa: E402

common = V.common


def main():
    path = os.path.join(common.RAW, "deeploc2_hpa", "hpa_testset.csv")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        labels = [V.HPA_COLUMNS[c] for c in V.HPA_COLUMNS if int(float(r[c])) == 1]
        if not labels:
            raise SystemExit("protein %s has no label" % r["sid"])
        rec = {"acc": r["sid"], "seq": r["fasta"], "labels": ";".join(labels),
               "n_labels": len(labels), "length": len(r["fasta"]),
               "model_length": len(common.cut(r["fasta"])),
               "lengths_column": int(r["Lengths"])}
        for c in common.CLASSES:
            rec["y_" + c] = int(c in labels)
        out.append(rec)
    df = pd.DataFrame(out)
    if df["acc"].duplicated().any():
        raise SystemExit("duplicate HPA ids")
    df.to_parquet(V.HPA_TABLE, index=False)

    single = df[df["n_labels"] == 1]
    summary = {
        "proteins": len(df),
        "labels_per_protein": {int(k): int(v) for k, v in df["n_labels"].value_counts().items()},
        "single_label_by_class": dict(collections.Counter(single["labels"]).most_common()),
        "any_label_by_class": {c: int(df["y_" + c].sum()) for c in common.CLASSES},
        "length_median": int(df["length"].median()),
        "length_over_1022": int((df["length"] > common.MAX_RES).sum()),
        "residues_seen_by_model": int(df["model_length"].sum()),
        "lengths_column_equals_sequence_length": int((df["lengths_column"] == df["length"]).sum()),
        "identical_sequences_within": int(df["seq"].duplicated().sum()),
    }
    os.makedirs(V.RES, exist_ok=True)
    with open(os.path.join(V.RES, "hpa_summary.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
