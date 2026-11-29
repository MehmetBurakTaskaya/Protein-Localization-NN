"""Shared definitions: classes, splits, the length cut and the deletion variants.

Everything here implements a rule fixed in the analysis plan before any model was trained.
No torch and no pandas are imported here, so the import order of the calling script decides.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")

# The ten DeepLoc classes, in the order of the paper's Table 1 (largest first).
CLASSES = [
    "Nucleus", "Cytoplasm", "Extracellular", "Mitochondrion", "Cell.membrane",
    "Endoplasmic.reticulum", "Plastid", "Golgi.apparatus", "Lysosome/Vacuole", "Peroxisome",
]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
DUAL_LABEL = "Cytoplasm-Nucleus"   # present in the file, absent from the paper; held out
SECRETORY = ["Endoplasmic.reticulum", "Golgi.apparatus", "Lysosome/Vacuole",
             "Cell.membrane", "Extracellular"]

MAX_RES = 1022      # ESM-2 accepts 1,024 tokens including BOS and EOS
HALF = MAX_RES // 2
DELETION = 30       # residues removed by each ablation variant
VARIANTS = ("N30", "M30", "C30")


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


def parse_deeploc(records):
    """DeepLoc-style headers: accession, Location-M/S/U, optional flag word."""
    rows = []
    for fields, seq in records:
        loc, _, mem = fields[1].rpartition("-")
        rows.append({"acc": fields[0], "loc": loc, "mem": mem,
                     "flag": fields[2] if len(fields) > 2 else "", "seq": seq})
    return rows


def cut(seq):
    """The model-visible sequence: at most MAX_RES residues, first and last HALF kept."""
    if len(seq) <= MAX_RES:
        return seq
    return seq[:HALF] + seq[-HALF:]


def delete_n(seq, k=DELETION):
    return seq[k:]


def delete_c(seq, k=DELETION):
    return seq[:-k]


def delete_middle(seq, k=DELETION):
    start = (len(seq) - k) // 2
    return seq[:start] + seq[start + k:]


def model_variant(seq, variant):
    """The sequence the protein language model sees for one deletion variant.

    N30 and C30 delete from the full sequence and then cut, so exactly the first or last
    30 residues are gone. M30 deletes the middle of what the model would otherwise see: for
    sequences longer than MAX_RES the cut has already removed the true middle, so the 30
    residues around the junction of the cut sequence are deleted instead.
    """
    if variant == "full":
        return cut(seq)
    if variant == "N30":
        return cut(delete_n(seq))
    if variant == "C30":
        return cut(delete_c(seq))
    if variant == "M30":
        return delete_middle(cut(seq))
    raise ValueError(variant)


def baseline_variant(seq, variant):
    """The sequence the baseline features are computed from (no length cut)."""
    if variant == "full":
        return seq
    if variant == "N30":
        return delete_n(seq)
    if variant == "C30":
        return delete_c(seq)
    if variant == "M30":
        return delete_middle(seq)
    raise ValueError(variant)
