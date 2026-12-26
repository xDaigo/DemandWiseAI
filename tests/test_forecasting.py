import pytest
import pandas as pd
from forecasting import forecast_product


@pytest.fixture
def sales_data():

    dates = pd.date_range(
        start="2026-11-02",
        periods=26,
        freq="D"
    )

    units_sold = []

    for day_number, date in enumerate(dates):

        weekend_bonus = 5 if date.day_of_week >= 5 else 0

        units_sold.append(
            10 + 2 * day_number + weekend_bonus
        )

    return pd.DataFrame({
        "date": dates,
        "product": ["Onigiri"] * len(dates),
        "units_sold": units_sold
    })
    
def test_forecast_product(sales_data):

    prediction, mae = forecast_product(
        sales_data,
        "Onigiri"
    )

    assert prediction == pytest.approx(67.0)
    assert mae == pytest.approx(0.0, abs=1e-8)
    
def test_unknown_product(sales_data):

    with pytest.raises(ValueError, match="No sales found"):

        forecast_product(sales_data, "Pasta")
        
def test_insufficient_data(sales_data):

    small_dataset = sales_data.head(10)

    with pytest.raises(ValueError, match="Not enough historical data"):

        forecast_product(small_dataset, "Onigiri")