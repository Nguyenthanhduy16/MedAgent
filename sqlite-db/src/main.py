from init import (import_suppliers,
                  import_medicines,
                  import_imports,
                  import_inventory,
                  import_import_items,
                  _init_db,
                  test)
from pprint import pprint
import sqlite3

conn = sqlite3.connect("../database/drug-warehouse.db")

_init_db(conn=conn)
import_suppliers(conn=conn)
import_medicines(conn=conn)
import_imports(conn=conn)
import_import_items(conn=conn)
import_inventory(conn=conn)
pprint(test(conn, "select * from inventory"))