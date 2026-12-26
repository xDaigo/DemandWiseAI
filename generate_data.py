import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

dates = pd.date_range(
    end="2026-12-06",
    periods=90,
    freq="D"
)

products = {
    "Onigiri": 20,
    "Sandwich": 14,
    "Salad": 12
}

rows = []

for day_number, date in enumerate(dates):

    for product, base_sales in products.items():

        trend = day_number * 0.1

        weekend_bonus = 0

        if date.day_of_week >= 5:
            weekend_bonus = 6

        noise = rng.integers(-4, 5)

        units_sold = max(
            0,
            int(round(base_sales + trend + weekend_bonus + noise))
        )

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "product": product,
            "units_sold": units_sold
        })

        df = pd.DataFrame(rows)

df.to_csv("data/sales_history.csv", index=False)

print(df.head())
print(f"Generated rows: {len(df)}")