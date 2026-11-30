"""drug_stock_to_v3 price-list format (Inaya, 2026-11-30): prices written as text."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
d = pytest.importorskip("drug_stock_to_v3")


@pytest.mark.parametrize("text,prefer,want", [
    ("120 - Buyer / 150 - Treated", "treated", 150.0),
    ("120 - Buyer / 150 - Treated", None, 120.0),
    ("15 per tab", "treated", 15.0),
    ("1,300", None, 1300.0),
    ("400 for one week", None, 400.0),
    (250, None, 250.0),
    ("Not Covered", None, None),
    (None, None, None),
])
def test_price_text(text, prefer, want):
    assert d.price_text(text, prefer) == want


def test_inaya_target_is_products_only_price_list():
    cfg = d.TARGETS["inaya_prod"]
    assert cfg["format"] == "price_list" and cfg["facility"] == 385 and "store_id" not in cfg
