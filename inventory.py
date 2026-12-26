from math import ceil


def calculate_inventory(prediction, current_stock, safety_buffer=10):

    if current_stock < 0:
        raise ValueError("Current stock must be non-negative.")

    if safety_buffer < 0:
        raise ValueError("Safety buffer must be non-negative.")

    recommended_stock = ceil(
        max(0, prediction) * (1 + safety_buffer / 100)
    )

    order_quantity = max(
        0,
        recommended_stock - current_stock
    )

    return recommended_stock, order_quantity