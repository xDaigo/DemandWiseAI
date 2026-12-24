import pandas as pd
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("data/sales_dirty.csv")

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
df["day_of_week"] = df["date"].dt.dayofweek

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

plt.show()