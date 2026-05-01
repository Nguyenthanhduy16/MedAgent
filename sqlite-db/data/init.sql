CREAT SCHEMA drug_warehouse;

CREATE TABLE drug_warehouse.suppliers (
	supplier_id SERIAL PRIMARY KEY,
	name VARCHAR(255),
	contact VARCHAR(50),
	address VARCHAR(50)
);

CREATE TABLE drug_warehouse.Imports(
	import_id SERIAL PRIMARY KEY,
	import_date VARCHAR(50),
	total_amount int4,
	supplier_id int4 REFERENCES drug_warehouse.suppliers(supplier_id)
);

CREATE TABLE drug_warehouse.Medicines (
	medicine_id SERIAL PRIMARY KEY,
	name VARCHAR(255),
	unit VARCHAR(50)
);

CREATE TABLE drug_warehouse.Import_items (
	import_item_id SERIAL PRIMARY KEY,
	import_id INT4 REFERENCES drug_warehouse.imports(import_id),
	medicine_id INT4 REFERENCES drug_warehouse.medicines(medicine_id),
	batch_code VARCHAR(50),
	quantity int4,
	expiry_date VARCHAR(50),
	import_price int4
);

CREATE TABLE drug_warehouse.inventory (
    inventory_id SERIAL PRIMARY KEY,
    import_id INT4 REFERENCES drug_warehouse.imports(import_id),
    medicine_id INT4 REFERENCES drug_warehouse.medicines(medicine_id),
    batch_code VARCHAR(50),
    expired_date VARCHAR(50),
    import_price INT4,
    selling_price INT4,
    quantity INT4,
    UNIQUE (medicine_id, batch_code)
);

COPY drug_warehouse.suppliers(supplier_id, name, contact, address)
FROM 'D:\work-space\drug\data\database\suppliers.csv'
DELIMITER ','
CSV HEADER;

COPY drug_warehouse.medicines(medicine_id, name, unit)
FROM 'D:\work-space\drug\data\database\medicines.csv'
DELIMITER ','
CSV HEADER;

COPY drug_warehouse.imports(import_id, import_date, total_amount, supplier_id)
FROM 'D:\work-space\drug\data\database\imports.csv'
DELIMITER ','
CSV HEADER;

COPY drug_warehouse.import_items(import_item_id, import_id, medicine_id, batch_code, quantity, expiry_date, import_price)
FROM 'D:\work-space\drug\data\database\import_items.csv'
DELIMITER ','
CSV HEADER;

COPY drug_warehouse.inventory(inventory_id, import_id, medicine_id, batch_code, expired_date, import_price, selling_price, quantity)
FROM 'D:\work-space\drug\data\database\inventory.csv'
DELIMITER ','
CSV HEADER;

SELECT *
FROM drug_warehouse.suppliers as s, drug_warehouse.imports as i
WHERE s.supplier_id = i.supplier_id;