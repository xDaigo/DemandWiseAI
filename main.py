import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from DemandWiseAI.inventory import calculate_inventory
from forecasting import forecast_product

# 1. Load dataset
df = pd.read_csv("data/sales_history.csv")

print(f"Original rows: {df.shape[0]}")

# 2. Identify problems
print(df.isna().sum())

print(f"Duplicates: {df.duplicated().sum()}")

negative_sales = df[df["units_sold"] < 0]
print(negative_sales)

# 3. Clean dataset
df = df.dropna(subset=["units_sold"])
df = df.drop_duplicates()
df = df[df["units_sold"] >= 0]

print(f"Cleaned rows: {df.shape[0]}")

# 4. Convert dates
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")

df["day_name"] = df["date"].dt.day_name()
df["day_of_week"] = df["date"].dt.day_of_week

# 5. Explore dataset
print(df.head(2))
print(df.tail(2))
print(df.shape)

# 6. Select sales column
sales = df["units_sold"]

# 7. Descriptive statistics
total_sales = sales.sum()
average_sales = sales.mean()
median_sales = sales.median()
min_sales = sales.min()
max_sales = sales.max()

print(f"Total sales: {total_sales}")
print(f"Average sales per record: {average_sales:.2f}")
print(f"Median sales: {median_sales}")
print(f"Minimum sales: {min_sales}")
print(f"Maximum sales: {max_sales}")

# 8. Daily sales
daily_sales = df.groupby("date")["units_sold"].sum()

print(daily_sales)

last_two_days = daily_sales.tail(2)
recent_sales = last_two_days.sum()

recent_days = daily_sales.tail(3)
recent_average = recent_days.mean()

daily_average = daily_sales.mean()
difference = recent_average - daily_average

print(f"Recent sales: {recent_sales}")
print(f"Daily average: {daily_average:.2f}")
print(f"Recent average: {recent_average:.2f}")
print(f"Difference: {difference:.2f}")

# 9. Filter sales
high_sales = df[sales > 15]
total_high_sales = high_sales["units_sold"].sum()

print(f"Total high sales: {total_high_sales}")

selected_sales = df[
    (sales >= 12) & (sales <= 18)
]

selected_total = selected_sales["units_sold"].sum()

print(selected_sales)
print(f"Selected total: {selected_total}")

# 10. Statistics by product
sales_by_product = df.groupby("product")["units_sold"].sum()
average_by_product = df.groupby("product")["units_sold"].mean()
max_by_product = df.groupby("product")["units_sold"].max()

print(sales_by_product)
print(average_by_product)
print(max_by_product)

# 11. Weekend sales
weekend_sales = df[df["day_of_week"] >= 5]

total_weekend_sales = weekend_sales["units_sold"].sum()

print(weekend_sales)
print(f"Weekend sales: {total_weekend_sales}")

# 12. Daily sales chart

plt.figure(figsize=(8, 4))

plt.plot(
    daily_sales.index,
    daily_sales.values,
    marker="o"
)

plt.title("Daily Sales")
plt.xlabel("Date")
plt.ylabel("Units sold")

plt.xticks(rotation=45)
plt.tight_layout()


# 13. Sales by product chart

plt.figure(figsize=(8, 4))

plt.bar(
    sales_by_product.index,
    sales_by_product.values
)

plt.title("Sales by Product")
plt.xlabel("Product")
plt.ylabel("Units sold")

plt.tight_layout()

# 14. Moving average

moving_average = daily_sales.rolling(window=3).mean()

print(moving_average)

# 15. Moving average chart

plt.figure(figsize=(8, 4))

plt.plot(
    daily_sales.index,
    daily_sales.values,
    marker="o",
    label="Actual sales"
)

plt.plot(
    moving_average.index,
    moving_average.values,
    marker="o",
    label="Moving average"
)

plt.title("Sales and Moving Average")
plt.xlabel("Date")
plt.ylabel("Units sold")

plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

moving_average_2 = daily_sales.rolling(window=2).mean()

forecast_2 = moving_average_2.iloc[-1]

print(f"2-day forecast: {forecast_2:.2f}")

# 16. Forecast evaluation

historical_forecasts = moving_average.shift(1)

evaluation = pd.DataFrame({
    "actual": daily_sales,
    "predicted": historical_forecasts
})

evaluation = evaluation.dropna()

print(evaluation)

errors = evaluation["actual"] - evaluation["predicted"]

print(errors)
mae = errors.abs().mean()

print(f"MAE: {mae:.2f}")

mse = (errors ** 2).mean()

print(f"MSE: {mse:.2f}")

rmse = mse ** 0.5

print(f"RMSE: {rmse:.2f}")

historical_forecasts_2 = moving_average_2.shift(1)

predictions_2 = historical_forecasts_2.loc[evaluation.index]

errors_2 = evaluation["actual"] - predictions_2

mae_2 = errors_2.abs().mean()

print(f"2-day MAE: {mae_2:.2f}")

# 17. Prepare machine learning data

model_data = daily_sales.reset_index(name="units_sold")

model_data["day_number"] = (
    model_data["date"] - model_data["date"].min()
).dt.days

print(model_data)

X = model_data[["day_number"]]
y = model_data["units_sold"]

# Train the model

model = LinearRegression()

model.fit(X, y)

print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

# Predict next day

next_day = X["day_number"].max() + 1

future_data = pd.DataFrame({
    "day_number": [next_day]
})

prediction = model.predict(future_data)[0]

print(f"ML forecast: {prediction:.2f}")

# 18. Train and test split

test_days = 14

X_train = X.iloc[:-test_days]
X_test = X.iloc[-test_days:]

y_train = y.iloc[:-test_days]
y_test = y.iloc[-test_days:]

# Basic model

test_model = LinearRegression()

test_model.fit(X_train, y_train)

test_predictions = test_model.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)

print(f"Basic model MAE: {test_mae:.2f}")

# Baseline model

baseline_forecast = y_train.tail(3).mean()
baseline_predictions = [baseline_forecast] * len(y_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)

print(f"Baseline MAE: {baseline_mae:.2f}")

print(f"Training days: {len(X_train)}")
print(f"Testing days: {len(X_test)}")

# 19. Enhanced model

model_data["is_weekend"] = (
    model_data["date"].dt.day_of_week >= 5
).astype(int)

X_weekend = model_data[["day_number", "is_weekend"]]

X_weekend_train = X_weekend.iloc[:-test_days]
X_weekend_test = X_weekend.iloc[-test_days:]

weekend_model = LinearRegression()

weekend_model.fit(X_weekend_train, y_train)

weekend_predictions = weekend_model.predict(X_weekend_test)

weekend_mae = mean_absolute_error(
    y_test,
    weekend_predictions
)

print(f"Enhanced model MAE: {weekend_mae:.2f}")

# 20. Inventory recommendations

current_stocks = {
    "Onigiri": 22,
    "Sandwich": 18,
    "Salad": 24
}

for product, current_stock in current_stocks.items():

    prediction, product_mae = forecast_product(df, product)

    recommended_stock, order_quantity = calculate_inventory(
    prediction,
    current_stock
)

    print(f"\nProduct: {product}")
    print(f"Forecast: {prediction:.2f}")
    print(f"MAE: {product_mae:.2f}")
    print(f"Current stock: {current_stock}")
    print(f"Recommended stock: {recommended_stock}")
    print(f"Units to order: {order_quantity}")

plt.show()
