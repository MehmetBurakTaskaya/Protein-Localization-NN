import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

import common  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"


def make(n):
    return "".join(AA[i % 20] for i in range(n))


def test_cut_short_is_identity():
    s = make(1022)
    assert common.cut(s) == s


def test_cut_long_keeps_both_ends():
    s = make(1500)
    c = common.cut(s)
    assert len(c) == 1022
    assert c[:511] == s[:511]
    assert c[-511:] == s[-511:]


def test_n30_removes_exactly_the_first_30():
    s = make(300)
    v = common.model_variant(s, "N30")
    assert v == s[30:]
    assert common.baseline_variant(s, "N30") == s[30:]


def test_c30_removes_exactly_the_last_30():
    s = make(300)
    assert common.model_variant(s, "C30") == s[:-30]


def test_n30_on_long_sequence_still_fills_the_window():
    s = make(2000)
    v = common.model_variant(s, "N30")
    assert len(v) == 1022
    assert v[:511] == s[30:541]
    assert v[-511:] == s[-511:]


def test_m30_short_deletes_the_middle():
    s = make(100)
    v = common.model_variant(s, "M30")
    assert v == s[:35] + s[65:]
    assert common.baseline_variant(s, "M30") == v


def test_m30_long_changes_what_the_model_sees():
    s = make(3000)
    full = common.model_variant(s, "full")
    v = common.model_variant(s, "M30")
    assert len(v) == 992
    assert v != full
    assert v[:496] == s[:496]
    assert v[-496:] == s[-496:]


def test_variant_lengths():
    # N30 and C30 delete before the cut, M30 after it
    for n in (40, 41, 500, 1022, 1023, 1052, 1053, 5000):
        s = make(n)
        assert len(common.model_variant(s, "N30")) == min(n - 30, common.MAX_RES)
        assert len(common.model_variant(s, "C30")) == min(n - 30, common.MAX_RES)
        assert len(common.model_variant(s, "M30")) == min(n, common.MAX_RES) - 30


def test_classes_are_ten_and_exclude_the_dual_label():
    assert len(common.CLASSES) == 10
    assert common.DUAL_LABEL not in common.CLASSES
