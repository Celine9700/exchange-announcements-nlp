import features as ft


def test_text_hides_coins_dates_and_numbers():
    text = ft.mask("Support ZetaChain (ZETA) v2.1 and 1000PEPEUSDT on Aug 18, 9:00AM UTC", {"ZETA", "PEPE"})
    assert not any(w in text for w in ("zeta", "pepe", "aug", "2.1"))
