import numpy as np
import pytest

import features as ft


def test_text_hides_coins_dates_and_numbers():
    text = ft.mask("Support ZetaChain (ZETA) v2.1 and 1000PEPEUSDT on Aug 18, 9:00AM UTC", {"ZETA", "PEPE"})
    assert not any(w in text for w in ("zeta", "pepe", "aug", "2.1"))


def test_depth_outcome_by_hand():
    def block(level):
        b = np.full((60, 8), 100.0)
        b[:, 0] = level
        return b
    got = ft.future(block(50.0), np.log(100.0), 100.0)
    assert got["depth"] == pytest.approx(np.log(0.5)) and got["ret"] == 0
