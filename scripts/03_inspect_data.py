"""Open every raw file and count: entries, labels, lengths, duplicates and overlaps.

    python scripts/03_inspect_data.py

Writes results/dataset_report.json. Nothing here is a model result; it is what the files
contain, checked against what the papers say they contain.
"""

import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results", "dataset_report.json")

# Table 1 of Almagro Armenteros et al. 2017
PAPER_COUNTS = {
    "Nucleus": 4043, "Cytoplasm": 2542, "Extracellular": 1973, "Mitochondrion": 1510,
    "Cell.membrane": 1340, "Endoplasmic.reticulum": 862, "Plastid": 757,
    "Golgi.apparatus": 356, "Lysosome/Vacuole": 321, "Peroxisome": 154,
}
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path):
    """Return a list of (header_fields, sequence) in file order."""
    records, header, chunks = [], None, []
    with open(path, encoding="ascii") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header, chunks = line[1:].split(), []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def parse(records):
    """DeepLoc-style headers: accession, Location-M/S/U, optional flag word."""
    rows = []
    for fields, seq in records:
        loc, _, mem = fields[1].rpartition("-")
        rows.append({"acc": fields[0], "loc": loc, "mem": mem,
                     "flag": fields[2] if len(fields) > 2 else "", "seq": seq})
    return rows


def length_summary(seqs):
    L = np.array([len(s) for s in seqs])
    q = np.percentile(L, [0, 5, 25, 50, 75, 95, 100])
    return {"n": int(L.size), "mean": round(float(L.mean()), 1),
            "min_p5_p25_median_p75_p95_max": [int(x) for x in q],
            "over_1000": int((L > 1000).sum()), "over_1022": int((L > 1022).sum()),
            "total_residues": int(L.sum()),
            "residues_after_cut_at_1022": int(np.minimum(L, 1022).sum())}


def main():
    rep = {}

    # ---- DeepLoc 1.0, DTU file ----------------------------------------------------------
    dl = parse(read_fasta(os.path.join(RAW, "deeploc1", "deeploc_data.fasta")))
    accs = collections.Counter(r["acc"] for r in dl)
    dup_acc = {a: n for a, n in accs.items() if n > 1}
    seq_groups = collections.defaultdict(list)
    for r in dl:
        seq_groups[r["seq"]].append(r)
    same_seq = [g for g in seq_groups.values() if len(g) > 1]
    conflicting = [g for g in same_seq if len({r["loc"] for r in g}) > 1]
    cross_split = [g for g in same_seq if len({r["flag"] == "test" for r in g}) > 1]
    dup_acc_detail = []
    for a in sorted(dup_acc):
        g = [r for r in dl if r["acc"] == a]
        dup_acc_detail.append({"acc": a, "labels": [r["loc"] for r in g],
                               "flags": [r["flag"] for r in g],
                               "same_sequence": len({r["seq"] for r in g}) == 1})
    per_class = collections.Counter(r["loc"] for r in dl)
    per_class_unique = collections.Counter(
        r["loc"] for r in {r["acc"]: r for r in dl}.values())
    test = [r for r in dl if r["flag"] == "test"]
    train = [r for r in dl if r["flag"] != "test"]
    nonstd = collections.Counter(c for r in dl for c in r["seq"] if c not in STANDARD)
    rep["deeploc1"] = {
        "entries": len(dl),
        "unique_accessions": len(accs),
        "accessions_listed_more_than_once": len(dup_acc),
        "extra_entries_from_repeats": sum(n - 1 for n in dup_acc.values()),
        "repeated_accession_examples": dup_acc_detail[:8],
        "repeated_accessions_all_same_sequence": all(d["same_sequence"] for d in dup_acc_detail),
        "repeated_accessions_with_different_labels": sum(
            len(set(d["labels"])) > 1 for d in dup_acc_detail),
        "identical_sequence_groups": len(same_seq),
        "identical_sequence_groups_with_conflicting_labels": len(conflicting),
        "identical_sequence_groups_spanning_train_and_test": len(cross_split),
        "flags": dict(collections.Counter(r["flag"] or "(none)" for r in dl)),
        "test_entries": len(test),
        "test_unique_accessions": len({r["acc"] for r in test}),
        "train_entries": len(train),
        "train_unique_accessions": len({r["acc"] for r in train}),
        "labels": sorted(per_class),
        "per_class_entries": dict(per_class.most_common()),
        "per_class_unique_accessions": dict(per_class_unique.most_common()),
        "per_class_paper_table1": PAPER_COUNTS,
        "per_class_test": dict(collections.Counter(r["loc"] for r in test).most_common()),
        "membrane_flag": dict(collections.Counter(r["mem"] for r in dl)),
        "membrane_flag_test": dict(collections.Counter(r["mem"] for r in test)),
        "empty_label": sum(1 for r in dl if not r["loc"]),
        "non_standard_residues": dict(nonstd.most_common()),
        "sequences_with_non_standard_residues": sum(
            1 for r in dl if set(r["seq"]) - STANDARD),
        "length_all": length_summary([r["seq"] for r in dl]),
        "length_by_class_median": {
            c: int(np.median([len(r["seq"]) for r in dl if r["loc"] == c])) for c in per_class},
    }

    # ---- light-attention split ----------------------------------------------------------
    la = {}
    for part, fn in [("train", "deeploc_our_train_set.fasta"),
                     ("val", "deeploc_our_val_set.fasta"),
                     ("test", "deeploc_test_set.fasta")]:
        la[part] = parse(read_fasta(os.path.join(RAW, "light_attention", fn)))
    dl_by_acc = collections.defaultdict(list)
    for r in dl:
        dl_by_acc[r["acc"]].append(r)
    la_rep = {}
    for part, rows in la.items():
        acc = [r["acc"] for r in rows]
        in_dl = [a for a in acc if a in dl_by_acc]
        dl_test = [a for a in in_dl if any(x["flag"] == "test" for x in dl_by_acc[a])]
        seq_match = sum(1 for r in rows if any(x["seq"] == r["seq"] for x in dl_by_acc[r["acc"]]))
        label_match = sum(1 for r in rows
                          if any(x["loc"] == r["loc"] for x in dl_by_acc[r["acc"]]))
        la_rep[part] = {"entries": len(rows), "unique_accessions": len(set(acc)),
                        "found_in_deeploc1": len(in_dl),
                        "flagged_test_in_deeploc1": len(dl_test),
                        "same_sequence_as_deeploc1": seq_match,
                        "same_label_as_deeploc1": label_match,
                        "per_class": dict(collections.Counter(r["loc"] for r in rows)
                                          .most_common()),
                        "length": length_summary([r["seq"] for r in rows])}
    la_all = {r["acc"] for rows in la.values() for r in rows}
    overlap_tv = {r["acc"] for r in la["train"]} & {r["acc"] for r in la["val"]}
    overlap_tt = ({r["acc"] for r in la["train"]} | {r["acc"] for r in la["val"]}) & \
        {r["acc"] for r in la["test"]}
    missing = [r for r in {r["acc"]: r for r in dl}.values() if r["acc"] not in la_all]
    la_rep["train_val_accession_overlap"] = len(overlap_tv)
    la_rep["trainval_test_accession_overlap"] = len(overlap_tt)
    la_rep["deeploc1_accessions_not_in_any_la_file"] = len(missing)
    la_rep["missing_by_flag"] = dict(collections.Counter(r["flag"] or "(none)" for r in missing))
    la_rep["missing_by_class"] = dict(collections.Counter(r["loc"] for r in missing)
                                      .most_common())
    la_rep["missing_length"] = length_summary([r["seq"] for r in missing]) if missing else None
    la_rep["test_vs_deeploc1_test"] = {
        "deeploc1_test_not_in_la_test": sorted({r["acc"] for r in test} -
                                               {r["acc"] for r in la["test"]}),
    }
    rep["light_attention"] = la_rep

    # ---- setHARD ------------------------------------------------------------------------
    hard = parse(read_fasta(os.path.join(RAW, "light_attention", "setHARD.fasta")))
    dl_seqs = {r["seq"] for r in dl}
    rep["setHARD"] = {
        "entries": len(hard), "unique_accessions": len({r["acc"] for r in hard}),
        "accessions_also_in_deeploc1": len({r["acc"] for r in hard} & set(accs)),
        "sequences_also_in_deeploc1": sum(1 for r in hard if r["seq"] in dl_seqs),
        "flags": dict(collections.Counter(r["flag"] for r in hard)),
        "per_class": dict(collections.Counter(r["loc"] for r in hard).most_common()),
        "membrane_flag": dict(collections.Counter(r["mem"] for r in hard)),
        "length": length_summary([r["seq"] for r in hard]),
    }

    # ---- DeepLoc 2.0 sorting signals ----------------------------------------------------
    import csv
    with open(os.path.join(RAW, "deeploc2", "SortingSignalsSwissprot.csv"),
              encoding="utf-8", newline="") as fh:
        ss = list(csv.DictReader(fh))
    code_to_type = collections.defaultdict(collections.Counter)
    for r in ss:
        types = r["Types"].split("_") if r["Types"] else []
        for code in set(r["AnnotEncoded"]) - {"0"}:
            for t in types:
                code_to_type[code][t] += 1
    test_acc = {r["acc"] for r in test}
    train_acc = {r["acc"] for r in train}
    rep["sorting_signals"] = {
        "rows": len(ss), "columns": list(ss[0].keys()),
        "annotation_length_equals_sequence_length": sum(
            len(r["AnnotEncoded"]) == len(r["Sequence"]) for r in ss),
        "types": dict(collections.Counter(t for r in ss for t in r["Types"].split("_")
                                          if t).most_common()),
        "kingdom": dict(collections.Counter(r["Kingdom"] for r in ss).most_common()),
        "codes_seen": sorted({c for r in ss for c in r["AnnotEncoded"]}),
        "code_cooccurs_with_type": {c: dict(v.most_common(3))
                                    for c, v in sorted(code_to_type.items())},
        "accessions_in_deeploc1_test": len({r["ACC"] for r in ss} & test_acc),
        "accessions_in_deeploc1_train": len({r["ACC"] for r in ss} & train_acc),
        "accessions_not_in_deeploc1": len({r["ACC"] for r in ss} - set(accs)),
        "same_sequence_in_deeploc1_test": sum(
            1 for r in ss if r["ACC"] in test_acc and
            any(x["seq"] == r["Sequence"] for x in dl_by_acc[r["ACC"]])),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2)
        fh.write("\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
