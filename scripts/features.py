"""The 95 classical features of the baseline, as fixed in the analysis plan.

  20  amino-acid composition of the whole sequence
  20  amino-acid composition of the first 30 residues
   1  log10 of the length
   2  net charge per residue, (K + R - D - E) / L, whole sequence and first 30
   2  mean Kyte-Doolittle hydropathy, whole sequence and first 30
   1  highest mean Kyte-Doolittle hydropathy over any 19-residue window
  49  dipeptide composition in a 7-letter reduced alphabet (Shen et al. 2007)

Compositions count only the 20 standard amino acids. When a window (30 or 19) is longer than
the sequence, the whole sequence is used. Non-standard residues get hydropathy 0 and break
dipeptides.
"""

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
      "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
      "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
GROUPS = ["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]
N_TERM = 30
WINDOW = 19

_IDX = np.full(256, -1, np.int64)
for i, a in enumerate(AA):
    _IDX[ord(a)] = i
_KD = np.zeros(256)
for a, v in KD.items():
    _KD[ord(a)] = v
_GRP = np.full(256, -1, np.int64)
for g, letters in enumerate(GROUPS):
    for a in letters:
        _GRP[ord(a)] = g
_CHARGE = np.zeros(256)
for a, v in {"K": 1, "R": 1, "D": -1, "E": -1}.items():
    _CHARGE[ord(a)] = v

NAMES = (["aac_" + a for a in AA] + ["n30_" + a for a in AA] + ["log10_length"]
         + ["charge_all", "charge_n30", "kd_all", "kd_n30", "kd_max19"]
         + ["dip_%d%d" % (i, j) for i in range(7) for j in range(7)])


def _codes(seq):
    return np.frombuffer(seq.encode("ascii"), dtype=np.uint8)


def _composition(b):
    idx = _IDX[b]
    idx = idx[idx >= 0]
    if idx.size == 0:
        return np.zeros(20)
    return np.bincount(idx, minlength=20) / idx.size


def _mean_kd(b):
    std = _IDX[b] >= 0
    return float(_KD[b][std].mean()) if std.any() else 0.0


def features(seq):
    b = _codes(seq)
    n = b[:N_TERM]
    kd = _KD[b]
    if len(b) >= WINDOW:
        c = np.concatenate([[0.0], np.cumsum(kd)])
        kd_max = float(((c[WINDOW:] - c[:-WINDOW]) / WINDOW).max())
    else:
        kd_max = float(kd.mean())
    g = _GRP[b]
    ok = (g[:-1] >= 0) & (g[1:] >= 0)
    pairs = g[:-1][ok] * 7 + g[1:][ok]
    dip = np.bincount(pairs, minlength=49) / pairs.size if pairs.size else np.zeros(49)
    return np.concatenate([
        _composition(b), _composition(n), [np.log10(len(b))],
        [_CHARGE[b].sum() / len(b), _CHARGE[n].sum() / len(n)],
        [_mean_kd(b), _mean_kd(n), kd_max], dip,
    ])


def feature_matrix(seqs):
    return np.stack([features(s) for s in seqs])
