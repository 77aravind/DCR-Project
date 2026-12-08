from utils.helpers import Stopwatch, mask_secret, na, new_id


def test_mask_secret():
    assert mask_secret(None) == "NOT SET"
    masked = mask_secret("sk-abcdef123456")
    assert "abcdef" not in masked
    assert masked.endswith("3456")


def test_stopwatch_measures():
    with Stopwatch() as sw:
        sum(range(10000))
    assert sw.elapsed_ms is not None and sw.elapsed_ms >= 0


def test_na_formats_none_as_na():
    assert na(None) == "N/A"
    assert na(12.345) == "12.35"


def test_new_id_unique():
    assert new_id() != new_id()
