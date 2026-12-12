import sqlite3

from pathlib import Path

from mcp.server import MCPServer


mcp = MCPServer(
    "Inventory MCP Server",
    instructions=(
        "Provides read-only access to the inventory database."
    ),
)


DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "inventory.db"
)


def get_connection() -> sqlite3.Connection:

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# TOOL 1: GET PRODUCT STOCK
# ==========================================

@mcp.tool()
def get_product_stock(
    product_name: str,
) -> dict:
    """
    Return the current quantity, category, and price
    for one product.

    Use this tool when current inventory information
    is needed.
    """

    connection = get_connection()

    try:

        product = connection.execute(
            """
            SELECT name, category, quantity, price
            FROM products
            WHERE LOWER(name) = LOWER(?)
            """,
            (product_name,),
        ).fetchone()

        if product is None:

            return {
                "found": False,
                "product_name": product_name,
                "message": (
                    f"Product '{product_name}' was not found."
                ),
            }

        return {
            "found": True,
            "product": {
                "name": product["name"],
                "category": product["category"],
                "quantity": product["quantity"],
                "price": product["price"],
            },
        }

    finally:
        connection.close()


# ==========================================
# TOOL 2: LIST LOW-STOCK PRODUCTS
# ==========================================

@mcp.tool()
def list_low_stock_products(
    threshold: int = 5,
) -> dict:
    """
    Return products with quantities at or below
    the threshold.

    Use this tool when low-stock inventory
    information is needed.
    """

    if threshold < 0:

        return {
            "success": False,
            "message": "Threshold cannot be negative.",
        }

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT name, category, quantity, price
            FROM products
            WHERE quantity <= ?
            ORDER BY quantity ASC
            """,
            (threshold,),
        ).fetchall()

        return {
            "success": True,
            "threshold": threshold,
            "products": [
                {
                    "name": row["name"],
                    "category": row["category"],
                    "quantity": row["quantity"],
                    "price": row["price"],
                }
                for row in rows
            ],
        }

    finally:
        connection.close()


# ==========================================
# TOOL 3: CALCULATE INVENTORY VALUE
# ==========================================

@mcp.tool()
def calculate_inventory_value(
    quantity: int,
    price: float,
) -> dict:
    """
    Calculate the total inventory value using
    quantity multiplied by unit price.
    """

    if quantity < 0:

        return {
            "success": False,
            "message": "Quantity cannot be negative.",
        }

    if price < 0:

        return {
            "success": False,
            "message": "Price cannot be negative.",
        }

    total_value = quantity * price

    return {
        "success": True,
        "quantity": quantity,
        "unit_price": price,
        "total_value": total_value,
    }


# ==========================================
# RUN MCP SERVER
# ==========================================

if __name__ == "__main__":

    mcp.run(transport="stdio") 