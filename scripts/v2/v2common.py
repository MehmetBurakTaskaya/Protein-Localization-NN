"""Shared definitions for version 2 (see the README, "Version 2").

Version 2 keeps the training data, the length cut and the ten classes of version 1, embeds with a
larger ESM-2 model, and adds an untouched test set: the Human Protein Atlas (HPA) set of DeepLoc 2.0,
cleaned of proteins homologous to the training data.
"""

import os
import sys

V2_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(V2_DIR))

import common  # noqa: E402

ROOT = common.ROOT
RES = os.path.join(ROOT, "results", "v2")
FIG = os.path.join(ROOT, "figures", "v2")
EMB = os.path.join(ROOT, "data", "embeddings_v2")
TOOLS = os.path.join(ROOT, "data", "tools")
HPA_TABLE = os.path.join(common.PROCESSED, "v2_hpa.parquet")

MODELS = {
    # name: (Hugging Face revision, hidden size)
    "esm2_t33_650M_UR50D": ("08e4846e537177426273712802403f7ba8261b6c", 1280),
    "esm2_t30_150M_UR50D": ("a695f6045e2e32885fa60af20c13cb35398ce30c", 640),  # the plan's fall-back
    "esm2_t12_35M_UR50D": ("6fbf070e65b0b7291e7bbcd451118c216cff79d8", 480),
}
V1_MODEL = "esm2_t12_35M_UR50D"

# HPA columns of the DeepLoc 2.0 test set, mapped to the class names of version 1.
# HPA has no Extracellular and no Plastid column.
HPA_COLUMNS = {
    "Nucleus": "Nucleus", "Cytoplasm": "Cytoplasm", "Mitochondrion": "Mitochondrion",
    "Cell membrane": "Cell.membrane", "Endoplasmic reticulum": "Endoplasmic.reticulum",
    "Golgi apparatus": "Golgi.apparatus", "Lysosome/Vacuole": "Lysosome/Vacuole",
    "Peroxisome": "Peroxisome",
}
HPA_CLASSES = [common.CLASS_INDEX[c] for c in HPA_COLUMNS.values()]

LAST = 10   # residues in the C-terminal window of pooling (d)


def ensure(path):
    os.makedirs(path, exist_ok=True)
    return path
