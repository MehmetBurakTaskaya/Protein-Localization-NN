import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

import features as F  # noqa: E402


def col(name):
    return F.NAMES.index(name)


def test_there_are_95_named_features():
    assert len(F.NAMES) == 95
    assert F.features("ACDEFGHIKLMNPQRSTVWY" * 3).shape == (95,)


def test_compositions_sum_to_one_and_ignore_nonstandard():
    f = F.features("AAAAXXCC" + "G" * 40)
    assert np.isclose(f[:20].sum(), 1)
    assert np.isclose(f[20:40].sum(), 1)
    # 4 A among 46 standard residues; the two X are not counted
    assert np.isclose(f[col("aac_A")], 4 / 46)


def test_first_30_window():
    f = F.features("K" * 30 + "D" * 70)
    assert np.isclose(f[col("n30_K")], 1.0)
    assert np.isclose(f[col("charge_n30")], 1.0)
    assert np.isclose(f[col("charge_all")], (30 - 70) / 100)


def test_hydropathy():
    f = F.features("I" * 19 + "D" * 81)
    assert np.isclose(f[col("kd_max19")], 4.5)
    assert np.isclose(f[col("kd_all")], (19 * 4.5 - 81 * 3.5) / 100)
    short = F.features("IIIIIIIIII")  # shorter than the 19-residue window
    assert np.isclose(short[col("kd_max19")], 4.5)


def test_reduced_dipeptides():
    f = F.features("AGRK" * 10)  # groups 0 0 4 4 repeated
    dip = f[-49:]
    assert np.isclose(dip.sum(), 1)
    assert dip[0 * 7 + 0] > 0 and dip[0 * 7 + 4] > 0 and dip[4 * 7 + 4] > 0
    assert dip[4 * 7 + 0] > 0  # K followed by the next A
    assert dip[1 * 7 + 1] == 0


def test_length_feature():
    assert np.isclose(F.features("A" * 100)[col("log10_length")], 2.0)
