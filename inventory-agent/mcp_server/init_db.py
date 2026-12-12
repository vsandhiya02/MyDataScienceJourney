
import sqlite3
from pathlib import Path

# Define database location
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "mcp_server" / "inventory.db"


def create_database():
    # Create database folder if it doesn't exist
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Connect to SQLite database
    connection = sqlite3.connect(DATABASE_PATH)
    cursor = connection.cursor()

    # Create products table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            category TEXT,
            quantity INTEGER NOT NULL,
            price REAL NOT NULL
        )
    """)

    # Insert sample inventory records
    products = [
        ("Laptop", "Electronics", 8, 75000.00),
        ("Keyboard", "Electronics", 4, 2500.00),
        ("Wireless Mouse", "Electronics", 25, 1200.00),
        ("Office Chair", "Furniture", 3, 12500.00),
        ("Notebook", "Stationery", 50, 100.00)
    ]

    cursor.executemany("""
        INSERT OR REPLACE INTO products
        (name, category, quantity, price)
        VALUES (?, ?, ?, ?)
    """, products)

    connection.commit()
    connection.close()

    print("Database created successfully!")
    print(f"Database location: {DATABASE_PATH}")


if __name__ == "__main__":
    create_database()
