# Task 1 – Data Cleaning and Preprocessing

A beginner-friendly Data Analyst Internship project demonstrating an end-to-end data cleaning and preprocessing workflow in Python using **Pandas** and **NumPy**.

> **Dataset Note:** Because the Kaggle *Customer Personality Analysis* CSV is not bundled locally, this project uses a **synthetic** sample dataset (`data/raw_customer_data.csv`) modeled on Customer Personality Analysis with realistic data quality issues: missing values, exact duplicate rows, inconsistent text formatting, currency symbols in numeric fields, mixed date formats, messy column headers, and outliers.

---

## Tools & Technologies
- **Python 3.9+**
- **Pandas** – loading, inspecting, cleaning, transforming, and exporting tabular data
- **NumPy** – numeric dtype selection and statistical summaries
- **VS Code** – code editor and integrated terminal (100% free and open-source tools)

---

## Project Structure

```text
data-cleaning-project/
├── data/
│   ├── raw_customer_data.csv        # Raw messy synthetic dataset (25 rows)
│   └── cleaned_customer_data.csv    # Final cleaned dataset (22 rows)
├── src/
│   └── data_cleaning.py             # Modular, commented cleaning script
├── reports/
│   └── cleaning_summary.txt         # Automated cleaning summary report
├── README.md                        # Project documentation & run guide
└── requirements.txt                 # Python dependencies
```

---

## Data Cleaning Process & Pandas Functions Used

1. **Load & Inspect Raw Data**
   - `pd.read_csv()` loads the CSV file into a Pandas DataFrame.
   - `.head()` displays the first 5 rows for quick visual inspection.
   - `.shape` and `.info()` check row/column counts, non-null counts, and raw data types.
2. **Identify Missing Values**
   - `.isnull().sum()` counts missing (`NaN`) cells in every column (`8` missing cells found across `25` rows).
3. **Standardize Column Headers**
   - `.str.strip()`, `.str.lower()`, and `.str.replace(" ", "_")` convert headers such as `Customer ID` and `Annual Income` into clean `snake_case` names (`customer_id`, `annual_income`).
4. **Remove Duplicate Rows**
   - `.duplicated().sum()` identifies exact repeated records, and `.drop_duplicates()` removes `2` duplicate rows (`1002` Bob Smith and `1007` George Miller).
5. **Handle Missing Values (`dropna()` vs `fillna()`)**
   - `dropna(subset=["customer_id"])` drops `1` row without a `customer_id`, because an unidentifiable record cannot be reliably linked or imputed.
   - `fillna()` imputes remaining missing numeric fields (`age`, `annual_income`, `total_spending`, `web_purchases`) with their **median** (robust to skewed values) and missing text fields (`gender`, `marital_status`, `country`) with `"Unknown"` to preserve valid records without fabricating demographics.
6. **Standardize Text Values**
   - `.str.strip()`, `.str.lower()`, `.str.title()`, and `.replace(mapping_dict)` unify messy text values:
     - `gender`: `m`, `male`, `f`, `female`, `FEMALE` -> `Male`, `Female`
     - `education_level`: `grad`, `bachelor`, `phd`, `masters` -> `Graduation`, `PhD`, `Master`, `2n Cycle`, `Basic`
     - `marital_status`: `single`, `married` -> `Single`, `Married`, `Together`, `Divorced`, `Widow`
     - `country`: `in`, `ind`, `us`, `usa`, `u.s.a.`, `uk`, `u.k.`, `ca`, `de` -> full country names (`India`, `United States`, `United Kingdom`, `Canada`, `Germany`)
7. **Standardize Dates (`dd-mm-yyyy`)**
   - Mixed formats (`2022-05-14`, `14/06/2021`, `20-01-2023`, `2022/11/05`, `Aug 03 2021`, `03 Dec 2023`) are parsed into `datetime64[ns]` via `pd.to_datetime()` and exported consistently as `dd-mm-yyyy` using `date_format="%d-%m-%Y"`.
8. **Correct Data Types**
   - Currency symbols (`$`, `,`) are stripped from `annual_income` before numeric conversion with `pd.to_numeric()`.
   - `.astype()` casts `customer_id`, `age`, and `web_purchases` to `int64`, and `annual_income` / `total_spending` to `float64`.
9. **Outlier Detection & Justification**
   - Using the **IQR (Interquartile Range)** method (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`) plus domain checks:
     - **Impossible Age (`145`)**: Flagged outside both IQR bounds `[0.62, 87.62]` and valid adult range `[18, 100]`. Replaced with the valid median age (`42`) instead of deleting the whole customer record.
     - **High Annual Income (`$225,000`)**: Flagged by IQR (`upper bound = 133,750.00`), but **retained** because high-income customers are valid real-world records that should not be removed without business justification.
10. **Export Outputs**
    - `.to_csv(..., index=False, date_format="%d-%m-%Y")` writes `data/cleaned_customer_data.csv`.
    - Writes a complete audit summary to `reports/cleaning_summary.txt`.

---

## Results Summary

| Metric | Value |
| :--- | :--- |
| Original Rows | 25 |
| Duplicate Rows Removed | 2 |
| Rows Dropped (Missing `customer_id`) | 1 |
| Final Cleaned Rows | 22 |
| Missing Values (Before -> After) | 8 -> 0 |
| Columns Standardized | All 11 headers + 5 text columns + `signup_date` |
| Data Types Corrected | `customer_id` (`int64`), `age` (`int64`), `annual_income` (`float64`), `signup_date` (`datetime64[ns]`), `web_purchases` (`int64`) |

---

## How to Run This Project in VS Code (Step by Step)

1. **Open the Project Folder in VS Code**
   - Open VS Code -> **File** -> **Open Folder...** -> select `data-cleaning-project`.
2. **Open the Integrated Terminal**
   - Press ``Ctrl + ` `` (or go to **Terminal** -> **New Terminal**).
3. **Create and Activate a Virtual Environment (Recommended)**
   - Windows (PowerShell or Command Prompt):
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. **Install Required Libraries**
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the Cleaning Script**
   ```bash
   python src/data_cleaning.py
   ```
6. **Verify the Outputs**
   - Check the terminal output for raw preview, missing-value counts, data types, numeric stats, and the cleaning summary.
   - Open `data/cleaned_customer_data.csv` and `reports/cleaning_summary.txt` in VS Code to inspect the final files.
