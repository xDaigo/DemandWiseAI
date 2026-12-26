import pytest
from inventory import calculate_inventory


def test_order_required():

    recommended, order = calculate_inventory(28.08, 18, 10)

    assert recommended == 31
    assert order == 13


def test_sufficient_stock():

    recommended, order = calculate_inventory(21.35, 24, 10)

    assert recommended == 24
    assert order == 0


def test_negative_stock():

    with pytest.raises(ValueError):

        calculate_inventory(20, -1)