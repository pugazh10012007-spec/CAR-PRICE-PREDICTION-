"""Load a CarDekho CSV and turn it into one clean, standard table."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Different Kaggle versions use different column names; map them to one set.
RENAME = {
    "car_name": "name",
    "kms_driven": "km_driven",
    "driven_kms": "km_driven",
    "fuel_type": "fuel",
    "selling_type": "seller_type",
    "transmission_type": "transmission",
}
NUMERIC = ["car_age", "km_driven", "mileage", "engine", "max_power", "seats", "present_price"]
CATEGORICAL = ["brand", "fuel", "seller_type", "transmission", "owner"]
TARGET = "selling_price"


def find_dataset() -> Path:
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV found. Copy the CarDekho CSV into: {DATA_DIR}")
    # Prefer the richest version (v3) when several files are present.
    return next((f for f in files if "v3" in f.name.lower()), files[0])


def first_number(column: pd.Series) -> pd.Series:
    """'1248 CC' -> 1248.0, '23.4 kmpl' -> 23.4, blank -> NaN."""
    text = column.astype(str).str.replace(",", "", regex=False)
    return pd.to_numeric(text.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def clean(raw: pd.DataFrame):
    """Return (clean table, reference year used to compute car age)."""
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=RENAME).drop(columns=["unnamed: 0"], errors="ignore")
    df = df.drop_duplicates()

    missing = {TARGET, "km_driven"} - set(df.columns)
    if missing:
        raise ValueError(f"This does not look like a CarDekho file. Missing: {sorted(missing)}")

    if "brand" not in df.columns:
        if "name" not in df.columns:
            raise ValueError("Need a 'name' or 'brand' column.")
        df["brand"] = df["name"].astype(str).str.split().str[0].str.title()

    if "year" in df.columns:
        reference_year = int(df["year"].max())
        df["car_age"] = reference_year - df["year"]
    elif "vehicle_age" in df.columns:
        reference_year = None
        df["car_age"] = df["vehicle_age"]
    else:
        raise ValueError("Need a 'year' or 'vehicle_age' column.")

    for col in ["mileage", "engine", "max_power", "seats"]:
        if col in df.columns:
            df[col] = first_number(df[col]).replace(0, np.nan)

    # 'car data.csv' stores prices in lakhs; convert to rupees.
    if df[TARGET].max() < 1000:
        df[TARGET] = df[TARGET] * 100_000
        if "present_price" in df.columns:
            df["present_price"] = df["present_price"] * 100_000

    if "owner" in df.columns:
        df["owner"] = df["owner"].astype(str)

    df = df[df[TARGET] > 0]
    keep = [c for c in NUMERIC + CATEGORICAL if c in df.columns]
    return df[keep + [TARGET]].reset_index(drop=True), reference_year
