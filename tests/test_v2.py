import importlib.util
import os
import sys

import torch  # noqa: F401  (imported before pandas, see the README)

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "scripts", "v2")
sys.path.insert(0, V2)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import common  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(V2, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load("ev2", "07_evaluate.py")
TR = load("tr2", "06_train.py")
HOM = load("hom2", "03_homology.py")
I = common.CLASS_INDEX


def onehot_probs(classes):
    p = np.full((len(classes), 10), 0.01, np.float32)
    for i, c in enumerate(classes):
        p[i, I[c]] = 0.9
    return p


def test_hpa_metrics_on_a_hand_made_case():
    Y = np.zeros((3, 10), np.int64)
    Y[0, I["Nucleus"]] = 1
    Y[1, I["Nucleus"]] = Y[1, I["Cytoplasm"]] = 1
    Y[2, I["Mitochondrion"]] = 1
    probs = onehot_probs(["Nucleus", "Nucleus", "Extracellular"])
    m, exact = EV.hpa_metrics(Y, probs)
    assert exact.tolist() == [1, 0, 0]
    assert np.isclose(m["exact_match"], 1 / 3)
    assert np.isclose(m["hit_rate"], 2 / 3)
    assert np.isclose(m["jaccard"], (1 + 0.5 + 0) / 3)
    # eight HPA columns: tp = 2 (Nucleus twice), fp = 0, fn = 2 (Cytoplasm, Mitochondrion)
    assert np.isclose(m["micro_f1"], 4 / 6)
    assert np.isclose(m["per_class"]["Nucleus"]["sensitivity"], 1.0)


def test_hpa_mcc_does_not_overflow_with_large_counts():
    rng = np.random.default_rng(0)
    n = 3000
    truth = rng.choice([I["Nucleus"], I["Cytoplasm"], I["Mitochondrion"]], n)
    Y = np.zeros((n, 10), np.int64)
    Y[np.arange(n), truth] = 1
    pred = np.where(rng.random(n) < 0.8, truth, I["Cytoplasm"])
    probs = np.full((n, 10), 0.01, np.float32)
    probs[np.arange(n), pred] = 0.9
    m, _ = EV.hpa_metrics(Y, probs)
    for c in ("Nucleus", "Cytoplasm", "Mitochondrion"):
        mcc = m["per_class"][c]["mcc"]
        assert mcc is not None and -1 <= mcc <= 1
    t = Y[:, I["Nucleus"]].astype(bool)
    p = pred == I["Nucleus"]
    from sklearn.metrics import matthews_corrcoef
    assert np.isclose(m["per_class"]["Nucleus"]["mcc"], matthews_corrcoef(t, p))


def test_extracellular_prediction_is_an_empty_set_on_hpa():
    Y = np.zeros((1, 10), np.int64)
    Y[0, I["Cytoplasm"]] = 1
    m, _ = EV.hpa_metrics(Y, onehot_probs(["Plastid"]))
    assert m["exact_match"] == 0 and m["hit_rate"] == 0 and m["jaccard"] == 0


def test_focal_loss_with_gamma_zero_is_cross_entropy():
    torch.manual_seed(0)
    logits, y = torch.randn(8, 10), torch.randint(0, 10, (8,))
    assert torch.isclose(TR.focal_loss(logits, y, gamma=0.0),
                         torch.nn.functional.cross_entropy(logits, y))
    assert TR.focal_loss(logits, y, gamma=2.0) < TR.focal_loss(logits, y, gamma=0.0)


def test_homology_rule():
    h = pd.DataFrame({
        "fident": [0.45, 0.25, 0.25, 0.60],
        "evalue": [1e-3, 1e-8, 1e-3, 1e-20],
        "qstart": [1, 1, 1, 1], "qend": [90, 95, 95, 50],
        "tstart": [1, 1, 1, 1], "tend": [90, 95, 95, 50],
        "qlen": [100, 100, 100, 100], "tlen": [400, 400, 400, 400]})
    # identity passes; E-value passes; neither passes; coverage of the shorter only 50 %
    assert HOM.is_homologous(h).tolist() == [True, True, False, False]
    assert np.allclose(HOM.shorter_coverage(h), [0.90, 0.95, 0.95, 0.50])
