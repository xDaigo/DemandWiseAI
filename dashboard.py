import streamlit as st
import pandas as pd
from forecasting import forecast_product

from database import load_sales, get_sales_by_product
from inventory import calculate_inventory

st.set_page_config(
    page_title="DemandWise AI",
    layout="wide"
)

st.title("DemandWise AI")
st.caption("Sales analysis and demand forecasting")

try:
    df = load_sales()
except FileNotFoundError:
    st.error("Sales database not found. Run database.py first.")
    st.stop()

if df.empty:
    st.warning("No sales data available.")
    st.stop()

products = sorted(df["product"].unique())

selected_product = st.selectbox(
    "Select a product",
    products
)

product_data = load_sales(selected_product)

st.dataframe(product_data)

try:
    prediction, product_mae = forecast_product(
        df,
        selected_product
    )
except ValueError as e:
    st.error(f"Error in forecasting: {e}")
    st.stop()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total units sold",
    int(product_data["units_sold"].sum())
)

col2.metric(
    "Next-day forecast",
    f"{prediction:.2f}"
)

col3.metric(
    "Model MAE",
    f"{product_mae:.2f}"
)

st.subheader("Inventory management")

current_stock = st.number_input(
    "Current stock",
    min_value=0,
    value=20,
    step=1,
    key=f"stock_{selected_product}"
)

safety_buffer = st.slider(
    "Safety buffer (%)",
    min_value=0,
    max_value=30,
    value=10,
    step=5
)

recommended_stock, order_quantity = calculate_inventory(
    prediction,
    current_stock,
    safety_buffer
)

col4, col5 = st.columns(2)

col4.metric("Recommended stock", recommended_stock)
col5.metric("Units to order", order_quantity)

if order_quantity > 0:
    st.warning(f"Order {order_quantity} additional units.")
else:
    st.success("Current stock is sufficient.")

st.subheader("Historical sales")

daily_product_sales = product_data.groupby("date")["units_sold"].sum()

st.line_chart(daily_product_sales)

st.subheader("Sales by product")

sales_by_product = get_sales_by_product()

st.bar_chart(
    sales_by_product,
    x="product",
    y="total_sales"
)