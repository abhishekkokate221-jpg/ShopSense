SELECT USER FROM DUAL;
CREATE TABLE customers (
    customer_id VARCHAR2(50) PRIMARY KEY,
    customer_unique_id VARCHAR2(50),
    customer_zip_code_prefix VARCHAR2(10),
    customer_city VARCHAR2(100),
    customer_state VARCHAR2(10)
);
CREATE TABLE orders (
    order_id VARCHAR2(50) PRIMARY KEY,
    customer_id VARCHAR2(50),
    order_status VARCHAR2(20),
    order_purchase_timestamp TIMESTAMP,
    order_approved_at TIMESTAMP,
    order_delivered_carrier_date TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP,

    CONSTRAINT fk_orders_customers
    FOREIGN KEY (customer_id)
    REFERENCES customers(customer_id)
);
CREATE TABLE products (
    product_id VARCHAR2(50) PRIMARY KEY,
    product_category_name VARCHAR2(100),
    product_name_length NUMBER,
    product_description_length NUMBER,
    product_photos_qty NUMBER,
    product_weight_g NUMBER,
    product_length_cm NUMBER,
    product_height_cm NUMBER,
    product_width_cm NUMBER
);
CREATE TABLE order_items (
    order_id VARCHAR2(50),
    order_item_id NUMBER,
    product_id VARCHAR2(50),
    seller_id VARCHAR2(50),
    shipping_limit_date TIMESTAMP,
    price NUMBER(10,2),
    freight_value NUMBER(10,2),

    CONSTRAINT pk_order_items
    PRIMARY KEY (order_id, order_item_id),

    CONSTRAINT fk_items_orders
    FOREIGN KEY (order_id)
    REFERENCES orders(order_id),

    CONSTRAINT fk_items_products
    FOREIGN KEY (product_id)
    REFERENCES products(product_id)
);
CREATE TABLE sellers (
    seller_id VARCHAR2(50) PRIMARY KEY,
    seller_zip_code_prefix VARCHAR2(10),
    seller_city VARCHAR2(100),
    seller_state VARCHAR2(10)
);
CREATE TABLE payments (
    order_id VARCHAR2(50),
    payment_sequential NUMBER,
    payment_type VARCHAR2(30),
    payment_installments NUMBER,
    payment_value NUMBER(10,2),

    CONSTRAINT pk_payments
    PRIMARY KEY (order_id, payment_sequential),

    CONSTRAINT fk_payments_orders
    FOREIGN KEY (order_id)
    REFERENCES orders(order_id)
);
CREATE TABLE reviews (
    review_id VARCHAR2(50) PRIMARY KEY,
    order_id VARCHAR2(50),
    review_score NUMBER,
    review_comment_title VARCHAR2(500),
    review_comment_message VARCHAR2(4000),
    review_creation_date TIMESTAMP,
    review_answer_timestamp TIMESTAMP,

    CONSTRAINT fk_reviews_orders
    FOREIGN KEY (order_id)
    REFERENCES orders(order_id)
);
ALTER TABLE order_items
ADD CONSTRAINT fk_items_sellers
FOREIGN KEY (seller_id)
REFERENCES sellers(seller_id);
CREATE TABLE product_category_translation (
    product_category_name VARCHAR2(100) PRIMARY KEY,
    product_category_name_english VARCHAR2(100)
);
SELECT table_name
FROM user_tables
ORDER BY table_name;

select
table_name,
constraint_name,
constraint_type,
r_constraint_name
from user_constraints
where constraint_type in('P','R')
order by table_name,constraint_type;

select 'customers' as table_name,count(*) as TOTAL_ROWS from customers
union all
select 'ORDERS' ,count(*) from orders
union all
select 'PRODUCTS',count(*) from products
union all
select 'order_items',count(*) from order_items
union all
SELECT 'SELLERS',COUNT(*) FROM SELLERS
UNION ALL
SELECT 'PAYMENTS',COUNT(*) FROM PAYMENTS
UNION ALL
SELECT 'REVIEWS',COUNT (*) FROM REVIEWS
UNION ALL
SELECT ' PRODUCT CATEGORY_TRANSLATION', COUNT(*) FROM PRODUCT_CATEGORY_TRANSALATION;
SELECT COUNT(*) AS total_customers
FROM customers;
SELECT COUNT(*) AS total_orders
FROM orders;
SELECT
    column_name,
    data_type,
    data_length,
    data_precision,
    data_scale
FROM user_tab_columns
WHERE table_name = 'PRODUCTS'
ORDER BY column_id;


SELECT COUNT(*) AS total_products
FROM products;

SELECT COUNT(*) AS total_sellers
FROM sellers;

SELECT COUNT(*) AS total_order_items
FROM order_items;

SELECT COUNT(*) AS total_payments
FROM payments;


SELECT COUNT(*) AS total_reviews
FROM reviews;

SELECT COUNT(*) AS total_categories
FROM product_category_translation;



SELECT 'CUSTOMERS' AS table_name, COUNT(*) AS total_rows FROM customers
UNION ALL
SELECT 'ORDERS', COUNT(*) FROM orders
UNION ALL
SELECT 'PRODUCTS', COUNT(*) FROM products
UNION ALL
SELECT 'ORDER_ITEMS', COUNT(*) FROM order_items
UNION ALL
SELECT 'SELLERS', COUNT(*) FROM sellers
UNION ALL
SELECT 'PAYMENTS', COUNT(*) FROM payments
UNION ALL
SELECT 'REVIEWS', COUNT(*) FROM reviews
UNION ALL
SELECT 'CATEGORY_TRANSLATION', COUNT(*)
FROM product_category_translation;
