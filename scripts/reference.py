"""Published reference values, transcribed from the papers.

DeepLoc 1.0: Almagro Armenteros et al. 2017, Bioinformatics 33:3387-3395,
doi:10.1093/bioinformatics/btx431.
  Table 5, confusion matrix of the final DeepLoc model (profiles) on the test set; rows are the
  true class, columns the predicted class, both in the order of common.CLASSES. The column
  order is not printed in the table; it was confirmed by recomputing the published
  per-class sensitivity and MCC from this matrix (tests/test_reference.py).
  Table 7, accuracy and Gorodkin measure on the DeepLoc test set.
Light attention: Stärk et al. 2021, Bioinformatics Advances 1:vbab035,
doi:10.1093/bioadv/vbab035, Table 2 (Q10 in %, mean +- sd over 10 seeds).
Fine-tuning study: Schmirler et al. 2024, Nature Communications 15:7407,
doi:10.1038/s41467-024-51844-2, supplementary Table S3/S5, frozen mean-pooled embeddings,
Q10 on setHARD in %.
"""

DEEPLOC_TABLE5 = [
    # Nuc  Cyt  Ext  Mit  Mem   ER  Pla  Gol  Lys  Per
    [680, 103, 4, 5, 2, 8, 1, 2, 2, 1],      # Nucleus
    [94, 361, 7, 18, 5, 4, 3, 8, 1, 7],      # Cytoplasm
    [3, 5, 365, 5, 5, 4, 2, 0, 4, 0],        # Extracellular
    [9, 21, 0, 247, 0, 5, 14, 2, 1, 3],      # Mitochondrion
    [5, 15, 6, 1, 203, 20, 1, 4, 18, 0],     # Cell membrane
    [3, 6, 6, 3, 18, 120, 1, 7, 8, 1],       # Endoplasmic reticulum
    [1, 2, 0, 8, 0, 0, 140, 0, 1, 0],        # Plastid
    [4, 17, 1, 0, 9, 8, 1, 26, 4, 0],        # Golgi apparatus
    [0, 7, 11, 1, 20, 9, 0, 4, 12, 0],       # Lysosome/Vacuole
    [0, 13, 0, 4, 1, 4, 0, 0, 0, 8],         # Peroxisome
]
DEEPLOC_TABLE5_SENS = [0.842, 0.711, 0.929, 0.818, 0.744, 0.694, 0.921, 0.371, 0.188, 0.267]
DEEPLOC_TABLE5_MCC = [0.784, 0.608, 0.907, 0.812, 0.732, 0.654, 0.883, 0.414, 0.194, 0.321]

DEEPLOC_TEST = {"q10": 0.7797, "gorodkin": 0.7347,
                "note": "final model: ensemble of 16 networks on PSI-BLAST profiles"}
LIGHT_ATTENTION_PROTT5 = {"setDeepLoc_q10": 0.860, "setDeepLoc_sd": 0.003,
                          "setHARD_q10": 0.652, "setHARD_sd": 0.006,
                          "note": "ProtT5 (3B parameters), light attention, test set of 2,768"}
SCHMIRLER_ESM2_35M_MEAN_SETHARD = {"q10": 0.549, "pm": 0.0091,
                                   "note": "frozen ESM-2 35M, mean pooling; the +- is reported "
                                           "without saying whether it is an SE or a CI"}

# Pass marks of the analysis plan (K10)
PASS_G1_MIN_Q10 = 0.750          # primary model on setDeepLoc, mean of three seeds
PASS_G2_RANGE = (0.519, 0.579)   # pooling (a) on setHARD, mean of three seeds
