"""
Task 1: Data Cleaning and Preprocessing
=======================================
A beginner-friendly, end-to-end data cleaning pipeline built with Python,
Pandas, and NumPy using a synthetic Customer Personality Analysis dataset.

Usage (from the project root folder):
    python src/data_cleaning.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# Supported date formats found in the raw CSV file.
# Listing formats explicitly avoids day/month ambiguity (e.g., 11/12/2022).
DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%b %d %Y",
    "%d %b %Y",
    "%b %d, %Y",
)


def parse_mixed_date(value):
    """Parse a date string written in one of several common formats."""
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue

    # Return NaT (Not a Time) if a value does not match any expected format.
    return pd.NaT


def standardize_column_names(df):
    """Rename columns to lowercase with underscores and no leading/trailing spaces."""
    # .str.strip() removes accidental spaces around column names.
    # .str.lower() makes every column name lowercase for consistency.
    # .str.replace() replaces spaces with underscores so columns are easy to access.
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return df


def standardize_text_columns(df):
    """Clean whitespace, letter case, and inconsistent abbreviations in text fields."""
    df = df.copy()

    # Clean customer names using .str.strip() and .str.title() (e.g., "alice johnson" -> "Alice Johnson").
    df["full_name"] = df["full_name"].astype("string").str.strip().str.title()

    # Standardize gender values into consistent categories.
    gender_map = {
        "m": "Male",
        "male": "Male",
        "f": "Female",
        "female": "Female",
        "other": "Other",
        "non-binary": "Other",
    }
    df["gender"] = (
        df["gender"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(gender_map)
    )

    # Standardize education levels to match Customer Personality Analysis categories.
    education_map = {
        "grad": "Graduation",
        "graduation": "Graduation",
        "bachelor": "Graduation",
        "bachelors": "Graduation",
        "phd": "PhD",
        "doctorate": "PhD",
        "master": "Master",
        "masters": "Master",
        "2n cycle": "2n Cycle",
        "second cycle": "2n Cycle",
        "basic": "Basic",
        "high school": "Basic",
    }
    df["education_level"] = (
        df["education_level"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(education_map)
    )

    # Standardize marital status values.
    marital_map = {
        "single": "Single",
        "married": "Married",
        "together": "Together",
        "divorced": "Divorced",
        "widow": "Widow",
    }
    df["marital_status"] = (
        df["marital_status"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(marital_map)
    )

    # Standardize country codes and abbreviations into full country names.
    country_map = {
        "in": "India",
        "ind": "India",
        "india": "India",
        "us": "United States",
        "usa": "United States",
        "u.s.a.": "United States",
        "united states": "United States",
        "uk": "United Kingdom",
        "u.k.": "United Kingdom",
        "united kingdom": "United Kingdom",
        "ca": "Canada",
        "canada": "Canada",
        "de": "Germany",
        "germany": "Germany",
    }
    df["country"] = (
        df["country"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(country_map)
    )

    return df


def detect_iqr_bounds(series):
    """Calculate lower and upper outlier bounds using the Interquartile Range (IQR) method."""
    # quantile(0.25) and quantile(0.75) find the 25th and 75th percentiles.
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return lower_bound, upper_bound


def main():
    # Build paths relative to the project root so the script works from any directory.
    project_root = Path(__file__).resolve().parent.parent
    raw_data_path = project_root / "data" / "raw_customer_data.csv"
    cleaned_data_path = project_root / "data" / "cleaned_customer_data.csv"
    report_path = project_root / "reports" / "cleaning_summary.txt"

    # Make sure output directories exist before saving files.
    cleaned_data_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load the raw CSV dataset using Pandas
    # -------------------------------------------------------------------------
    # pd.read_csv() reads a comma-separated file into a Pandas DataFrame table.
    df = pd.read_csv(raw_data_path)
    original_rows = len(df)
    original_columns = list(df.columns)

    # -------------------------------------------------------------------------
    # 2. Display the first five rows
    # -------------------------------------------------------------------------
    # .head() previews the top 5 rows so we can quickly inspect values and formats.
    print("=== 1. FIRST 5 ROWS OF RAW DATA ===")
    print(df.head())
    print()

    # -------------------------------------------------------------------------
    # 3. Check dataset shape and column information
    # -------------------------------------------------------------------------
    # .shape returns (rows, columns); .info() prints column names, non-null counts, and dtypes.
    print("=== 2. DATASET SHAPE & COLUMN INFO (RAW) ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    df.info()
    print()

    # -------------------------------------------------------------------------
    # 4. Identify missing values using isnull()
    # -------------------------------------------------------------------------
    # .isnull() marks every missing cell as True; .sum() counts missing values per column.
    raw_missing_per_col = df.isnull().sum()
    total_missing_before = int(raw_missing_per_col.sum())
    print("=== 3. MISSING VALUES BEFORE CLEANING ===")
    print(raw_missing_per_col)
    print(f"Total missing cells: {total_missing_before}\n")

    # -------------------------------------------------------------------------
    # 5. Rename column headers (lowercase, underscores, no spaces)
    # -------------------------------------------------------------------------
    df = standardize_column_names(df)
    renamed_columns = list(df.columns)

    # -------------------------------------------------------------------------
    # 6. Identify and remove duplicate rows using drop_duplicates()
    # -------------------------------------------------------------------------
    # .duplicated() flags exact repeated rows; .drop_duplicates() removes them.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"=== 4. DUPLICATE ROWS REMOVED: {duplicate_count} ===\n")

    # -------------------------------------------------------------------------
    # 7. Handle missing values appropriately using dropna() and fillna()
    # -------------------------------------------------------------------------
    # dropna() removes rows where customer_id is missing because a record without
    # an ID cannot be uniquely identified or joined with other tables.
    rows_before_id_drop = len(df)
    df = df.dropna(subset=["customer_id"]).reset_index(drop=True)
    missing_id_rows_dropped = rows_before_id_drop - len(df)

    # Clean currency symbols ("$" and ",") in annual_income before converting to numeric.
    # .str.replace() removes formatting characters so pd.to_numeric() can parse numbers.
    df["annual_income"] = (
        df["annual_income"]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    # Convert numeric columns before computing medians for imputation.
    numeric_cols = ["customer_id", "age", "annual_income", "total_spending", "web_purchases"]
    for col in numeric_cols:
        # pd.to_numeric(..., errors="coerce") safely turns numeric text into numbers.
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Standardize text columns before filling missing categorical values.
    df = standardize_text_columns(df)

    # fillna() replaces missing values without deleting useful customer records.
    # For numeric columns, we use the median because it is robust against outliers.
    for col in ["age", "annual_income", "total_spending", "web_purchases"]:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    # For categorical columns, we fill missing entries with "Unknown" instead of
    # guessing a demographic value and biasing analysis.
    for col in ["full_name", "gender", "education_level", "marital_status", "country"]:
        df[col] = df[col].fillna("Unknown")

    # -------------------------------------------------------------------------
    # 8. Parse and convert dates to datetime (exported as dd-mm-yyyy)
    # -------------------------------------------------------------------------
    # pd.to_datetime() converts parsed dates into a true datetime64[ns] column
    # so date filtering, sorting, and time calculations work properly.
    df["signup_date"] = pd.to_datetime(df["signup_date"].apply(parse_mixed_date))

    # -------------------------------------------------------------------------
    # 9. Check for outliers and handle them carefully
    # -------------------------------------------------------------------------
    # Check age using both IQR bounds and domain knowledge (valid adult age: 18-100).
    age_lower, age_upper = detect_iqr_bounds(df["age"])
    invalid_age_mask = (df["age"] < 18) | (df["age"] > 100)
    invalid_age_count = int(invalid_age_mask.sum())

    invalid_age_values = []
    if invalid_age_count > 0:
        # Replace impossible ages (e.g., 145) with the median of valid ages so we
        # fix the typo without discarding the customer's spending and purchase history.
        invalid_age_values = df.loc[invalid_age_mask, "age"].tolist()
        valid_age_median = df.loc[~invalid_age_mask, "age"].median()
        df.loc[invalid_age_mask, "age"] = valid_age_median
    else:
        valid_age_median = df["age"].median()

    # Check annual_income with IQR bounds, but keep valid high-income records.
    income_lower, income_upper = detect_iqr_bounds(df["annual_income"])
    income_outliers = df[
        (df["annual_income"] < income_lower) | (df["annual_income"] > income_upper)
    ]
    income_outlier_count = len(income_outliers)
    # Justification: High-income customers (e.g., $225,000) are realistic and valuable
    # for personality/spending analysis, so we retain them rather than deleting valid data.

    # -------------------------------------------------------------------------
    # 10. Correct final data types
    # -------------------------------------------------------------------------
    # .astype() explicitly sets the right storage type for each numeric column.
    df["customer_id"] = df["customer_id"].astype("int64")
    df["age"] = df["age"].astype("int64")
    df["annual_income"] = df["annual_income"].astype("float64")
    df["total_spending"] = df["total_spending"].astype("float64")
    df["web_purchases"] = df["web_purchases"].astype("int64")
    for col in ["full_name", "gender", "education_level", "marital_status", "country"]:
        df[col] = df[col].astype("string")

    # Sort cleanly by customer_id after cleaning.
    df = df.sort_values("customer_id").reset_index(drop=True)

    # Verify missing values after cleaning.
    missing_after_per_col = df.isnull().sum()
    total_missing_after = int(missing_after_per_col.sum())
    final_rows = len(df)

    # -------------------------------------------------------------------------
    # 11. Export cleaned dataset with dd-mm-yyyy date format
    # -------------------------------------------------------------------------
    # .to_csv(..., index=False) saves the DataFrame without an extra row-index column.
    # date_format="%d-%m-%Y" writes datetime values consistently as dd-mm-yyyy.
    df.to_csv(cleaned_data_path, index=False, date_format="%d-%m-%Y")

    # -------------------------------------------------------------------------
    # 12. Generate and save the cleaning summary report
    # -------------------------------------------------------------------------
    summary_lines = [
        "DATA CLEANING SUMMARY REPORT",
        "============================",
        "Project: Task 1 - Data Cleaning and Preprocessing",
        "Dataset: Synthetic Customer Personality Analysis (raw_customer_data.csv)",
        "",
        f"Original number of rows       : {original_rows}",
        f"Duplicate rows removed        : {duplicate_count}",
        f"Rows dropped (missing ID)     : {missing_id_rows_dropped}",
        f"Final number of rows          : {final_rows}",
        f"Total missing values (before) : {total_missing_before}",
        f"Total missing values (after)  : {total_missing_after}",
        "",
        "Missing Values Before Cleaning (by raw column):",
    ]
    for col, count in raw_missing_per_col.items():
        summary_lines.append(f"  - {col}: {int(count)}")

    summary_lines.extend(
        [
            "",
            "Columns Standardized (Header Rename):",
        ]
    )
    for old_col, new_col in zip(original_columns, renamed_columns):
        summary_lines.append(f"  - {old_col} -> {new_col}")

    age_outlier_note = (
        f"    -> Impossible age values corrected with valid median ({int(valid_age_median)}): "
        f"{invalid_age_count} (replaced: {[int(v) for v in invalid_age_values]})"
        if invalid_age_count > 0
        else "    -> Impossible age values corrected with valid median: 0"
    )

    summary_lines.extend(
        [
            "",
            "Text Columns Standardized (Whitespace, Case & Abbreviations):",
            "  - full_name       : Trimmed whitespace and converted to Title Case",
            "  - gender          : Mapped variants (m/male/f/female) -> Male, Female, Unknown",
            "  - education_level : Mapped variants (grad/bachelor/phd/masters) -> Graduation, PhD, Master, 2n Cycle, Basic",
            "  - marital_status  : Normalized case -> Single, Married, Together, Divorced, Widow, Unknown",
            "  - country         : Mapped codes/abbreviations (in/ind/us/usa/uk/ca/de) -> Full country names, Unknown",
            "",
            "Date Standardization:",
            "  - signup_date     : Parsed mixed formats into datetime64[ns] and exported as dd-mm-yyyy",
            "",
            "Data Types Corrected:",
            "  - customer_id     : float64 -> int64",
            "  - age             : object/float64 -> int64",
            "  - annual_income   : object (currency strings) -> float64",
            "  - signup_date     : object -> datetime64[ns]",
            "  - total_spending  : float64 -> float64",
            "  - web_purchases   : float64 -> int64",
            "",
            "Outlier Analysis & Treatment:",
            f"  - age IQR bounds  : [{age_lower:.2f}, {age_upper:.2f}] | Domain range: [18, 100]",
            age_outlier_note,
            f"  - annual_income IQR bounds: [{income_lower:.2f}, {income_upper:.2f}]",
            f"    -> Statistical outliers detected: {income_outlier_count} (retained as valid high-income customer record)",
            "",
            f"Cleaned dataset saved to : {cleaned_data_path}",
            f"Summary report saved to  : {report_path}",
        ]
    )

    summary_text = "\n".join(summary_lines) + "\n"
    report_path.write_text(summary_text, encoding="utf-8")

    print("=== 5. CLEANED DATASET PREVIEW (FIRST 5 ROWS) ===")
    preview_df = df.copy()
    preview_df["signup_date"] = preview_df["signup_date"].dt.strftime("%d-%m-%Y")
    print(preview_df.head())
    print()

    print("=== 6. CLEANED DATA TYPES ===")
    print(df.dtypes)
    print()

    print("=== 7. NUMERIC SUMMARY STATISTICS ===")
    print(df.select_dtypes(include=[np.number]).describe().round(2))
    print()

    print(summary_text)


if __name__ == "__main__":
    main()
