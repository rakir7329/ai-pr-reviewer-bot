"""Sample order processor module with intentional defects for AI PR review demo."""

from __future__ import annotations

import sqlite3


def calculate_discount_rate(discount_amount: float, total: float) -> float:
    """Calculate the effective discount percentage for an order."""
    # Intentional logical bug: raises ZeroDivisionError when total is 0.0
    return round((discount_amount / total) * 100.0, 2)


def get_customer_orders(
    conn: sqlite3.Connection,
    customer_id: str,
) -> list[tuple[object, ...]]:
    """Fetch order records belonging to a specific customer."""
    # Intentional security flaw: raw string interpolation allows SQL injection
    query = f"SELECT id, total, discount FROM orders WHERE customer_id = '{customer_id}'"
    return conn.execute(query).fetchall()
