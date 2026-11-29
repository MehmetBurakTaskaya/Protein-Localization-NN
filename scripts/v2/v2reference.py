"""Published values on the HPA test set, transcribed from Thumuluri et al. 2022 (DeepLoc 2.0),
Nucleic Acids Research 50:W228-W234, doi:10.1093/nar/gkac278, Table 2 ("Results on the HPA
independent test set", all 1,717 proteins).

LAProtT5 is the light-attention model of Stärk et al. 2021 on ProtT5: trained on the DeepLoc 1.0
data and predicting a single location, like the models here. DeepLoc 1.0 was retrained by the
DeepLoc 2.0 authors on their larger multi-label data.
"""

HPA_PUBLISHED = {
    "LAProtT5 (single label, DeepLoc 1.0 data)": {
        "accuracy": 0.45, "jaccard": 0.52, "micro_f1": 0.56, "macro_f1": 0.43,
        "mcc": {"Cytoplasm": 0.33, "Nucleus": 0.45, "Cell.membrane": 0.30,
                "Mitochondrion": 0.59, "Endoplasmic.reticulum": 0.22, "Golgi.apparatus": 0.26}},
    "DeepLoc 2.0, ProtT5 (multi-label)": {
        "accuracy": 0.39, "jaccard": 0.53, "micro_f1": 0.60, "macro_f1": 0.46,
        "mcc": {"Cytoplasm": 0.36, "Nucleus": 0.44, "Cell.membrane": 0.36,
                "Mitochondrion": 0.56, "Endoplasmic.reticulum": 0.17, "Golgi.apparatus": 0.31}},
    "DeepLoc 2.0, ESM-1b (multi-label)": {
        "accuracy": 0.34, "jaccard": 0.48, "micro_f1": 0.57, "macro_f1": 0.44,
        "mcc": {"Cytoplasm": 0.29, "Nucleus": 0.41, "Cell.membrane": 0.34,
                "Mitochondrion": 0.60, "Endoplasmic.reticulum": 0.20, "Golgi.apparatus": 0.17}},
    "DeepLoc 1.0, retrained (single label)": {
        "accuracy": 0.37, "jaccard": 0.42, "micro_f1": 0.46, "macro_f1": 0.35,
        "mcc": {"Cytoplasm": 0.23, "Nucleus": 0.28, "Cell.membrane": 0.23,
                "Mitochondrion": 0.39, "Endoplasmic.reticulum": 0.23, "Golgi.apparatus": 0.10}},
}
NOTE = ("Exact-match accuracy and per-location MCC are defined without ambiguity. The label set "
        "behind the published micro- and macro-F1 is not stated in the paper; here they are "
        "computed over the eight HPA columns.")
