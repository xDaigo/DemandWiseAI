import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = "data/sales.db"

def initialize_database():

    df = pd.read_csv("data/sales_history.csv")

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            date TEXT NOT NULL,
            product TEXT NOT NULL,
            units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
            PRIMARY KEY (date, product)
        )
    """)

    rows = list(
        df[["date", "product", "units_sold"]]
        .itertuples(index=False, name=None)
    )

    conn.executemany("""
        INSERT INTO sales (date, product, units_sold)
        VALUES (?, ?, ?)
        ON CONFLICT(date, product)
        DO UPDATE SET units_sold = excluded.units_sold
    """, rows)

    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM sales"
    ).fetchone()[0]

    print(f"Database rows: {count}")
    query = """
    SELECT product, SUM(units_sold) AS total_sales
    FROM sales
    GROUP BY product
    ORDER BY total_sales DESC
    """

    result = pd.read_sql_query(query, conn)

    print(result)

    conn.close()

def load_sales(product_name=None):
    
    if not Path(DB_PATH).is_file():
        raise FileNotFoundError("Sales database not found.")

    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT date, product, units_sold
        FROM sales
    """

    params = ()

    if product_name is not None:
        query += " WHERE product = ?"
        params = (product_name,)

    query += " ORDER BY date, product"

    df = pd.read_sql_query(
        query,
        conn,
        params=params,
        parse_dates=["date"]
    )

    conn.close()

    return df

def get_sales_by_product():

    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT product, SUM(units_sold) AS total_sales
        FROM sales
        GROUP BY product
        ORDER BY total_sales DESC
    """

    result = pd.read_sql_query(query, conn)

    conn.close()

    return result

if __name__ == "__main__":
    initialize_database()