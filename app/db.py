import os
from urllib.parse import quote_plus
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASS = quote_plus(os.getenv("MYSQL_PASS", ""))
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_DB = os.getenv("MYSQL_DB", "audiometer_qc_db")

DB_URI = (
    f"mysql+mysqlconnector://{MYSQL_USER}:{MYSQL_PASS}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

engine = create_engine(
    DB_URI,
    pool_pre_ping=True,
    pool_recycle=3600,
)

if __name__ == "__main__":
    with engine.connect() as conn:
        db_name = conn.execute(text("SELECT DATABASE();")).scalar()
        print(f"Connected successfully to MySQL database: {db_name}")