import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

def forecast_product(df, product_name):

    product_data = df[df["product"] == product_name].copy()
    
    if product_data.empty:
        raise ValueError(f"No sales found for {product_name}.")

    if len(product_data) < 16:
        raise ValueError("Not enough historical data.")

    product_data = product_data.sort_values("date")

    first_date = product_data["date"].min()

    product_data["day_number"] = (
        product_data["date"] - first_date
    ).dt.days

    product_data["is_weekend"] = (
        product_data["date"].dt.day_of_week >= 5
    ).astype(int)

    X = product_data[["day_number", "is_weekend"]]
    y = product_data["units_sold"]

    # Evaluate the model
    test_model = LinearRegression()

    test_model.fit(X.iloc[:-14], y.iloc[:-14])

    test_predictions = test_model.predict(X.iloc[-14:])

    mae = mean_absolute_error(y.iloc[-14:], test_predictions)

    # Train using all available historical data
    model = LinearRegression()
    model.fit(X, y)

    next_date = product_data["date"].max() + pd.Timedelta(days=1)

    future_data = pd.DataFrame({
        "day_number": [(next_date - first_date).days],
        "is_weekend": [int(next_date.day_of_week >= 5)]
    })

    prediction = model.predict(future_data)[0]

    return prediction, mae