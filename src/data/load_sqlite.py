import oracledb

connection = oracledb.connect(
    user="SYSTEM",
    password="system",
    dsn="localhost:1521/xepdb1"
)

print("Oracle Database connected successfully")

connection.close()