"""Build the one protein table every later step reads: data/processed/proteins.parquet.

    python scripts/04_build_dataset.py

Sets, as fixed in the analysis plan:
  train  light-attention training split, without the 146 Cytoplasm-Nucleus proteins
  val    light-attention validation split, same exclusion
  test   the DeepLoc file's official test flag, all 2,773 proteins (setDeepLoc)
  hard   setHARD, 490 proteins (second test set)
  cn     the 146 Cytoplasm-Nucleus proteins, held out for an exploratory check
The 55 surplus copies of identical sequences on the training side are in no set.
"""

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import common  # noqa: E402

EXPECTED = {"train": 9381, "val": 1655, "test": 2773, "hard": 490, "cn": 146}


def main():
    dl = common.parse_deeploc(common.read_fasta(
        os.path.join(common.RAW, "deeploc1", "deeploc_data.fasta")))
    by_acc = {r["acc"]: r for r in dl}

    def la_accessions(fn):
        rows = common.parse_deeploc(common.read_fasta(
            os.path.join(common.RAW, "light_attention", fn)))
        return [r["acc"] for r in rows]

    la_train = set(la_accessions("deeploc_our_train_set.fasta"))
    la_val = set(la_accessions("deeploc_our_val_set.fasta"))

    out = []
    for r in dl:
        if r["loc"] == common.DUAL_LABEL:
            s = "cn"
        elif r["flag"] == "test":
            s = "test"
        elif r["acc"] in la_train:
            s = "train"
        elif r["acc"] in la_val:
            s = "val"
        else:
            continue  # a surplus copy of an identical training-side sequence
        out.append({"acc": r["acc"], "set": s, "label": r["loc"], "mem": r["mem"], "seq": r["seq"]})

    hard = common.parse_deeploc(common.read_fasta(
        os.path.join(common.RAW, "light_attention", "setHARD.fasta")))
    for r in hard:
        out.append({"acc": r["acc"], "set": "hard", "label": r["loc"], "mem": r["mem"],
                    "seq": r["seq"]})

    df = pd.DataFrame(out)
    df["label_idx"] = df["label"].map(common.CLASS_INDEX).fillna(-1).astype(int)
    df["length"] = df["seq"].str.len()
    df["model_length"] = df["seq"].map(lambda s: len(common.cut(s)))

    counts = df["set"].value_counts().to_dict()
    for s, n in EXPECTED.items():
        if counts.get(s) != n:
            raise SystemExit("set %s has %s proteins, expected %d" % (s, counts.get(s), n))
    if df["acc"].duplicated().any():
        raise SystemExit("an accession appears in two sets")
    labelled = df[df["set"] != "cn"]
    if (labelled["label_idx"] < 0).any():
        raise SystemExit("unknown label outside the cn set: %s"
                         % sorted(set(labelled.loc[labelled["label_idx"] < 0, "label"])))
    if set(la_train) & set(la_val):
        raise SystemExit("training and validation share accessions")
    if any(by_acc[a]["flag"] == "test" for a in la_train | la_val):
        raise SystemExit("a validation or training protein is flagged test")

    os.makedirs(common.PROCESSED, exist_ok=True)
    path = os.path.join(common.PROCESSED, "proteins.parquet")
    df[["acc", "set", "label", "label_idx", "mem", "length", "model_length", "seq"]] \
        .to_parquet(path, index=False)

    summary = {
        "sets": {s: int(n) for s, n in counts.items()},
        "per_class": {s: dict(collections.Counter(df.loc[df["set"] == s, "label"]).most_common())
                      for s in EXPECTED},
        "residues_seen_by_model": {s: int(df.loc[df["set"] == s, "model_length"].sum())
                                   for s in EXPECTED},
    }
    with open(os.path.join(common.ROOT, "results", "dataset_splits.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(json.dumps(summary["sets"]), "->", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
