import pandas as pd
from app.db import engine

df = pd.read_csv("audiometer_raw_proforma_Piano01.csv")
df["check_date"] = pd.to_datetime(df["check_date"]).dt.date
df.to_sql("raw_data", engine, if_exists="append", index=False)
print(f"Successfully loaded {len(df)} rows into raw_data.")