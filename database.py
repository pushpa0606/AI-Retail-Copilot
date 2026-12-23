"""SQLite database layer for AI Retail Copilot."""

from __future__ import annotations

import random
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "retail_copilot.db"

CATEGORIES = [
    "Electronics",
    "Apparel",
    "Home & Kitchen",
    "Groceries",
    "Accessories",
]

PAYMENT_METHODS = ["UPI", "Card", "Cash", "Net Banking"]


class ValidationError(ValueError):
    """Raised when user input fails validation rules."""


class InsufficientStockError(ValidationError):
    """Raised when a requested sale exceeds available inventory."""


@contextmanager
def _connect(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH, seed_sample: bool = True) -> None:
    """Create tables if missing and optionally seed realistic sample data once."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_price REAL NOT NULL CHECK(unit_price > 0),
                unit_cost REAL NOT NULL CHECK(unit_cost >= 0),
                stock_qty INTEGER NOT NULL CHECK(stock_qty >= 0),
                reorder_level INTEGER NOT NULL CHECK(reorder_level >= 0),
                is_sample INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sales (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sale_date TEXT NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL CHECK(quantity > 0),
                unit_price REAL NOT NULL CHECK(unit_price > 0),
                total_amount REAL NOT NULL CHECK(total_amount > 0),
                customer_name TEXT NOT NULL DEFAULT 'Walk-in Customer',
                payment_method TEXT NOT NULL DEFAULT 'UPI',
                notes TEXT NOT NULL DEFAULT '',
                is_sample INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE RESTRICT
            );

            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(sale_date);
            CREATE INDEX IF NOT EXISTS idx_sales_product ON sales(product_id);
            """
        )

        seeded = conn.execute(
            "SELECT value FROM app_meta WHERE key = 'sample_seeded'"
        ).fetchone()
        product_count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]

        if seed_sample and seeded is None and product_count == 0:
            _seed_sample_data(conn)


def _seed_sample_data(conn: sqlite3.Connection) -> None:
    """Insert deterministic, realistic retail products and ~60 days of sales."""
    today = date.today()
    now_iso = datetime.now().isoformat(timespec="seconds")

    sample_products: list[tuple[str, str, str, float, float, int, int, float]] = [
        # (sku, name, category, unit_price, unit_cost, stock_qty, reorder_level, weight)
        ("EL-101", "Wireless Earbuds Pro", "Electronics", 2499.0, 1550.0, 8, 12, 1.3),
        ("EL-102", "USB-C Fast Charger 65W", "Electronics", 1299.0, 740.0, 26, 10, 1.5),
        ("EL-103", "Bluetooth Mini Speaker", "Electronics", 1899.0, 1120.0, 0, 8, 0.9),
        ("AP-201", "Cotton Crew T-Shirt", "Apparel", 699.0, 320.0, 42, 15, 2.1),
        ("AP-202", "Slim Fit Denim Jeans", "Apparel", 1799.0, 960.0, 7, 10, 1.1),
        ("HK-301", "Stainless Steel Bottle 1L", "Home & Kitchen", 599.0, 280.0, 34, 12, 1.8),
        ("HK-302", "Ceramic Coffee Mug Set", "Home & Kitchen", 849.0, 410.0, 19, 8, 1.0),
        ("HK-303", "Smart LED Desk Lamp", "Home & Kitchen", 1499.0, 890.0, 11, 10, 0.0),
        ("GR-401", "Arabica Ground Coffee 250g", "Groceries", 450.0, 260.0, 9, 15, 2.0),
        ("GR-402", "Raw Forest Honey 500g", "Groceries", 520.0, 300.0, 28, 10, 1.4),
        ("AC-501", "RFID Leather Wallet", "Accessories", 999.0, 480.0, 21, 8, 1.1),
        ("AC-502", "Laptop Sleeve 15.6 inch", "Accessories", 899.0, 460.0, 6, 10, 1.2),
    ]

    product_ids: list[tuple[int, float, float]] = []
    for sku, name, category, price, cost, stock, reorder, weight in sample_products:
        cursor = conn.execute(
            """
            INSERT INTO products
                (sku, name, category, unit_price, unit_cost, stock_qty, reorder_level, is_sample, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (sku, name, category, price, cost, stock, reorder, now_iso),
        )
        product_ids.append((int(cursor.lastrowid), price, weight))

    rng = random.Random(42)
    sample_customers = [
        "Walk-in Customer",
        "Ananya R.",
        "Karthik M.",
        "Priya S.",
        "Rohan K.",
        "Sneha V.",
        "Vikram P.",
        "Divya N.",
    ]
    sellable = [item for item in product_ids if item[2] > 0]
    ids = [item[0] for item in sellable]
    price_map = {item[0]: item[1] for item in sellable}
    weights = [item[2] for item in sellable]

    sales_rows: list[tuple[Any, ...]] = []
    for days_ago in range(59, -1, -1):
        current_day = today - timedelta(days=days_ago)
        is_weekend = current_day.weekday() >= 5
        orders_today = rng.randint(4, 7) if is_weekend else rng.randint(2, 5)
        for _ in range(orders_today):
            pid = rng.choices(ids, weights=weights, k=1)[0]
            qty = rng.choices([1, 2, 3, 4], weights=[58, 25, 12, 5], k=1)[0]
            unit_price = price_map[pid]
            total = round(unit_price * qty, 2)
            customer = rng.choice(sample_customers)
            method = rng.choices(PAYMENT_METHODS, weights=[50, 26, 16, 8], k=1)[0]
            sales_rows.append(
                (
                    current_day.isoformat(),
                    pid,
                    qty,
                    unit_price,
                    total,
                    customer,
                    method,
                    "Sample historical order",
                    1,
                    f"{current_day.isoformat()}T{rng.randint(10, 20):02d}:{rng.randint(0, 59):02d}:00",
                )
            )

    conn.executemany(
        """
        INSERT INTO sales
            (sale_date, product_id, quantity, unit_price, total_amount, customer_name, payment_method, notes, is_sample, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        sales_rows,
    )

    conn.execute(
        "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('sample_seeded', '1')"
    )
    conn.execute(
        "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('sample_seeded_at', ?)",
        (now_iso,),
    )


def reset_to_sample_data(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Clear all local data and re-seed fresh sample data."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM sales;")
        conn.execute("DELETE FROM products;")
        conn.execute("DELETE FROM app_meta;")
        conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('products', 'sales');")
        _seed_sample_data(conn)


def get_products(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all products ordered by category and name."""
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT id, sku, name, category, unit_price, unit_cost,
                   stock_qty, reorder_level, is_sample, created_at
            FROM products
            ORDER BY category, name
            """,
            conn,
        )


def get_sales(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all sales joined with product details, newest first."""
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT s.id, s.sale_date, s.product_id, p.sku, p.name AS product_name,
                   p.category, s.quantity, s.unit_price, p.unit_cost,
                   s.total_amount, s.customer_name, s.payment_method,
                   s.notes, s.is_sample, s.created_at
            FROM sales s
            JOIN products p ON p.id = s.product_id
            ORDER BY s.sale_date DESC, s.id DESC
            """,
            conn,
        )


def add_product(
    sku: str,
    name: str,
    category: str,
    unit_price: float,
    unit_cost: float,
    stock_qty: int,
    reorder_level: int,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Validate and add a new product to inventory."""
    sku_clean = str(sku).strip().upper()
    name_clean = str(name).strip()
    category_clean = str(category).strip()

    if not sku_clean or len(sku_clean) < 2:
        raise ValidationError("SKU must be at least 2 characters long.")
    if not name_clean or len(name_clean) < 2:
        raise ValidationError("Product name must be at least 2 characters long.")
    if not category_clean:
        raise ValidationError("Category is required.")
    if unit_price <= 0:
        raise ValidationError("Unit selling price must be greater than 0.")
    if unit_cost < 0:
        raise ValidationError("Unit cost cannot be negative.")
    if stock_qty < 0 or int(stock_qty) != stock_qty:
        raise ValidationError("Opening stock must be a non-negative whole number.")
    if reorder_level < 0 or int(reorder_level) != reorder_level:
        raise ValidationError("Reorder level must be a non-negative whole number.")

    now_iso = datetime.now().isoformat(timespec="seconds")
    try:
        with _connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO products
                    (sku, name, category, unit_price, unit_cost, stock_qty, reorder_level, is_sample, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    sku_clean,
                    name_clean,
                    category_clean,
                    round(float(unit_price), 2),
                    round(float(unit_cost), 2),
                    int(stock_qty),
                    int(reorder_level),
                    now_iso,
                ),
            )
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValidationError(f"A product with SKU '{sku_clean}' already exists.") from exc


def restock_product(
    product_id: int,
    add_qty: int,
    new_reorder_level: int | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Increase stock for an existing product and optionally update reorder level."""
    if add_qty <= 0 or int(add_qty) != add_qty:
        raise ValidationError("Restock quantity must be a positive whole number.")
    if new_reorder_level is not None and (
        new_reorder_level < 0 or int(new_reorder_level) != new_reorder_level
    ):
        raise ValidationError("Reorder level must be a non-negative whole number.")

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT stock_qty, reorder_level FROM products WHERE id = ?",
            (int(product_id),),
        ).fetchone()
        if row is None:
            raise ValidationError("Selected product was not found.")

        updated_stock = int(row["stock_qty"]) + int(add_qty)
        updated_reorder = (
            int(new_reorder_level)
            if new_reorder_level is not None
            else int(row["reorder_level"])
        )
        conn.execute(
            "UPDATE products SET stock_qty = ?, reorder_level = ? WHERE id = ?",
            (updated_stock, updated_reorder, int(product_id)),
        )
        return updated_stock


def record_sale(
    product_id: int,
    quantity: int,
    sale_date: date | str,
    customer_name: str = "Walk-in Customer",
    payment_method: str = "UPI",
    unit_price_override: float | None = None,
    notes: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Atomically validate stock, record a sale, and decrement inventory."""
    if quantity <= 0 or int(quantity) != quantity:
        raise ValidationError("Sale quantity must be a positive whole number.")

    if isinstance(sale_date, date):
        sale_date_str = sale_date.isoformat()
        parsed_date = sale_date
    else:
        try:
            parsed_date = date.fromisoformat(str(sale_date).strip())
            sale_date_str = parsed_date.isoformat()
        except ValueError as exc:
            raise ValidationError("Sale date must be in YYYY-MM-DD format.") from exc

    if parsed_date > date.today():
        raise ValidationError("Sale date cannot be in the future.")

    method_clean = str(payment_method).strip()
    if method_clean not in PAYMENT_METHODS:
        raise ValidationError(
            f"Payment method must be one of: {', '.join(PAYMENT_METHODS)}."
        )

    customer_clean = str(customer_name).strip() or "Walk-in Customer"
    notes_clean = str(notes).strip()
    qty_int = int(quantity)

    if unit_price_override is not None and unit_price_override <= 0:
        raise ValidationError("Unit price must be greater than 0.")

    now_iso = datetime.now().isoformat(timespec="seconds")

    with _connect(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        product = conn.execute(
            "SELECT id, name, sku, unit_price, stock_qty FROM products WHERE id = ?",
            (int(product_id),),
        ).fetchone()
        if product is None:
            raise ValidationError("Selected product was not found.")

        available = int(product["stock_qty"])
        if qty_int > available:
            raise InsufficientStockError(
                f"Insufficient stock for {product['name']}. Available: {available}, requested: {qty_int}."
            )

        unit_price = (
            round(float(unit_price_override), 2)
            if unit_price_override is not None
            else round(float(product["unit_price"]), 2)
        )
        total_amount = round(unit_price * qty_int, 2)

        update_cur = conn.execute(
            """
            UPDATE products
            SET stock_qty = stock_qty - ?
            WHERE id = ? AND stock_qty >= ?
            """,
            (qty_int, int(product_id), qty_int),
        )
        if update_cur.rowcount != 1:
            raise InsufficientStockError(
                f"Could not deduct stock for {product['name']}. Please try again."
            )

        insert_cur = conn.execute(
            """
            INSERT INTO sales
                (sale_date, product_id, quantity, unit_price, total_amount, customer_name, payment_method, notes, is_sample, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                sale_date_str,
                int(product_id),
                qty_int,
                unit_price,
                total_amount,
                customer_clean,
                method_clean,
                notes_clean,
                now_iso,
            ),
        )
        return {
            "sale_id": int(insert_cur.lastrowid),
            "product_name": product["name"],
            "sku": product["sku"],
            "quantity": qty_int,
            "unit_price": unit_price,
            "total_amount": total_amount,
            "remaining_stock": available - qty_int,
        }


def get_sample_data_status(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return counts of sample vs live records for clear UI labeling."""
    with _connect(db_path) as conn:
        prod_row = conn.execute(
            "SELECT COALESCE(SUM(is_sample), 0) AS sample_cnt, COUNT(*) AS total_cnt FROM products"
        ).fetchone()
        sales_row = conn.execute(
            "SELECT COALESCE(SUM(is_sample), 0) AS sample_cnt, COUNT(*) AS total_cnt FROM sales"
        ).fetchone()
        return {
            "sample_products": int(prod_row["sample_cnt"]),
            "total_products": int(prod_row["total_cnt"]),
            "sample_sales": int(sales_row["sample_cnt"]),
            "total_sales": int(sales_row["total_cnt"]),
        }

