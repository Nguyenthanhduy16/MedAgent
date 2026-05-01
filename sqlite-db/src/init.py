import sqlite3
from sqlite3 import Connection
import pandas as pd

def _init_db(conn: Connection):

    cur = conn.cursor()

    cur.execute("""CREATE TABLE suppliers (
                    supplier_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    contact TEXT,
                    address TEXT
                );
                """)

    cur.execute("""CREATE TABLE imports (
                    import_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    import_date TEXT,
                    total_amount INTEGER,
                    supplier_id INTEGER,
                    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
                );""")

    cur.execute("""CREATE TABLE medicines (
                    medicine_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    unit TEXT
                );""")

    cur.execute("""CREATE TABLE import_items (
                    import_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    import_id INTEGER,
                    medicine_id INTEGER,
                    batch_code TEXT,
                    quantity INTEGER,
                    expiry_date TEXT,
                    import_price INTEGER,
                    FOREIGN KEY (import_id) REFERENCES imports(import_id),
                    FOREIGN KEY (medicine_id) REFERENCES medicines(medicine_id)
                );""")

    cur.execute("""CREATE TABLE inventory (
                    inventory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    import_id INTEGER,
                    medicine_id INTEGER,
                    batch_code TEXT,
                    expired_date TEXT,
                    import_price INTEGER,
                    selling_price INTEGER,
                    quantity INTEGER,
                    FOREIGN KEY (import_id) REFERENCES imports(import_id),
                    FOREIGN KEY (medicine_id) REFERENCES medicines(medicine_id),
                    UNIQUE (medicine_id, batch_code)
                );""")

def import_suppliers(conn: Connection):
    
    df = pd.read_csv("../data/suppliers.csv")

    df.to_sql("suppliers", conn, if_exists="append", index=False)

def import_medicines(conn: Connection):

    df = pd.read_csv("../data/medicines.csv")
    
    df.to_sql("medicines", conn, if_exists="append", index=False)

def import_imports(conn: Connection):

    df = pd.read_csv("../data/imports.csv")

    df.to_sql("imports", conn, if_exists="append", index=False)

def import_import_items(conn: Connection):

    df = pd.read_csv("../data/import_items.csv")

    df.to_sql("import_items", conn, if_exists="append", index=False)

def import_inventory(conn: Connection):

    df = pd.read_csv("../data/inventory.csv")

    df.to_sql("inventory", conn, if_exists="append", index=False)

def test(conn: Connection, sql: str):
    cur = conn.cursor()
    cur.execute(sql)

    res = cur.fetchmany(size=5)
    return res
