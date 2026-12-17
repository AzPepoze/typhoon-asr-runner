import pytest

from src.config import parse_on_off

# ============================
# Tests
# ============================


def test_parse_on_off_accepts_on_and_off_in_any_case():
    assert parse_on_off("on") is True
    assert parse_on_off(" ON ") is True
    assert parse_on_off("off") is False
    assert parse_on_off("") is False


def test_parse_on_off_rejects_other_values():
    with pytest.raises(ValueError):
        parse_on_off("yes")
