import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

import reference as R  # noqa: E402

# test-set class counts counted from the DeepLoc file (docs/data-dictionary.md)
TEST_COUNTS = [808, 508, 393, 302, 273, 173, 152, 70, 64, 30]


def test_table5_rows_match_the_test_set_we_downloaded():
    m = np.array(R.DEEPLOC_TABLE5)
    assert m.sum(1).tolist() == TEST_COUNTS
    assert m.sum() == 2773


def test_table5_gives_the_published_accuracy():
    m = np.array(R.DEEPLOC_TABLE5)
    assert round(np.trace(m) / m.sum(), 4) == R.DEEPLOC_TEST["q10"]


def test_table5_gives_the_published_sensitivity_and_mcc():
    # this also confirms the column order, which the table does not print
    m = np.array(R.DEEPLOC_TABLE5, dtype=float)
    n = m.sum()
    for k in range(10):
        tp = m[k, k]
        fn = m[k].sum() - tp
        fp = m[:, k].sum() - tp
        tn = n - tp - fn - fp
        sens = tp / (tp + fn)
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        assert abs(sens - R.DEEPLOC_TABLE5_SENS[k]) < 0.0015
        assert abs(mcc - R.DEEPLOC_TABLE5_MCC[k]) < 0.0015
