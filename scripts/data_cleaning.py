"""
============================================================
PHASE 3 — DATA CLEANING PIPELINE
Online Retail II Dataset
============================================================
PURPOSE:
    Transform raw transactional data into a clean, analysis-ready
    dataset. Every cleaning decision is justified from both a data
    science and business perspective.

BUSINESS CONTEXT:
    Dirty data produces misleading analytics. Cancelled invoices
    inflate churn signals. Missing CustomerIDs make customer-level
    analysis impossible. Invalid prices corrupt revenue metrics.
    This pipeline ensures every downstream analysis is trustworthy.

DATA SCIENCE RATIONALE:
    Garbage in → garbage out. Models trained on dirty data learn
    noise, not signal. Cleaning is the highest-ROI step in any
    analytics project — fixing a bug here saves hours of debugging
    in modelling scripts.

OUTPUTS:
    data/processed/cleaned_data.csv       ← primary clean dataset
    data/processed/cancelled_invoices.csv ← returns for separate study
    outputs/reports/data_cleaning_report.txt
    logs/data_cleaning.log
============================================================
"""

import os
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


# ─── PATH CONFIGURATION ──────────────────────────────────────────────────────
BASE_DIR            = Path(__file__).parent.parent
RAW_DATA_DIR        = BASE_DIR / "data"  / "raw"
PROCESSED_DATA_DIR  = BASE_DIR / "data"  / "processed"
REPORTS_DIR         = BASE_DIR / "outputs" / "reports"
LOGS_DIR            = BASE_DIR / "logs"

for _dir in [PROCESSED_DATA_DIR, REPORTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "data_cleaning.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ─── CONSTANTS ───────────────────────────────────────────────────────────────
# Administrative StockCodes — represent operational overhead, not product sales.
# Including them would inflate transaction counts and distort basket analysis.
ADMIN_STOCK_CODES = {"POST", "D", "M", "BANK CHARGES", "PADS", "DOT", "CRUK", "S", "AMAZONFEE"}

# Churn / segmentation threshold used downstream
CHURN_DAYS_THRESHOLD = 90


# ─────────────────────────────────────────────────────────────────────────────
class DataCleaner:
    """
    End-to-end data cleaning pipeline for the Online Retail II dataset.

    The pipeline follows a sequential, auditable approach: each step
    logs the records affected so a business stakeholder can trace
    exactly how many transactions were removed and why.
    """

    def __init__(self, filepath: str = None):
        self.filepath = filepath or str(RAW_DATA_DIR / "online_retail_II.xlsx")
        self.raw_df   = None
        self.clean_df = None
        self.stats    = {}          # audit trail for cleaning decisions

    # ── 1. LOAD DATA ─────────────────────────────────────────────────────────
    def load_data(self) -> pd.DataFrame:
        """
        Load both Excel sheets and concatenate into one DataFrame.

        WHY TWO SHEETS?
            Online Retail II splits data across two fiscal years
            (2009-2010 and 2010-2011). We unify them so all analyses
            cover the full 25-month window.
        """
        logger.info("─" * 60)
        logger.info("STEP 1: LOADING DATA")
        logger.info("─" * 60)

        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"\n\nDataset not found at:\n  {self.filepath}\n\n"
                "ACTION REQUIRED:\n"
                "  1. Go to https://archive.ics.uci.edu/dataset/502/online+retail+ii\n"
                "  2. Download 'online_retail_II.xlsx'\n"
                "  3. Place it in:  data/raw/online_retail_II.xlsx\n"
            )

        logger.info("Loading sheet: Year 2009-2010 …")
        df_a = pd.read_excel(self.filepath, sheet_name="Year 2009-2010", engine="openpyxl")

        logger.info("Loading sheet: Year 2010-2011 …")
        df_b = pd.read_excel(self.filepath, sheet_name="Year 2010-2011", engine="openpyxl")

        df = pd.concat([df_a, df_b], ignore_index=True)

        self.raw_df = df.copy()
        self.stats["initial_records"] = len(df)

        logger.info("Loaded %d total records (Sheet A: %d  |  Sheet B: %d)",
                    len(df), len(df_a), len(df_b))
        return df

    # ── 2. INSPECT ───────────────────────────────────────────────────────────
    def inspect_data(self, df: pd.DataFrame) -> None:
        """
        Log a comprehensive structural snapshot of the raw dataset.

        BUSINESS VALUE:
            Before cleaning, a stakeholder needs to understand the
            scale of quality issues to estimate effort and risk.
        """
        logger.info("─" * 60)
        logger.info("STEP 2: DATASET INSPECTION")
        logger.info("─" * 60)
        logger.info("Shape          : %d rows  ×  %d columns", *df.shape)
        logger.info("Memory         : %.2f MB", df.memory_usage(deep=True).sum() / 1024 ** 2)
        logger.info("Duplicate rows : %d", df.duplicated().sum())

        logger.info("Missing values per column:")
        missing = df.isnull().sum()
        pct     = (missing / len(df) * 100).round(2)
        for col in df.columns:
            if missing[col] > 0:
                logger.info("  %-20s %8d  (%5.2f%%)", col, missing[col], pct[col])

        logger.info("Column dtypes:")
        for col, dtype in df.dtypes.items():
            logger.info("  %-20s %s", col, dtype)

    # ── 3. STANDARDIZE COLUMN NAMES ──────────────────────────────────────────
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize column names for consistent downstream access.

        NOTE: The UCI file uses 'Customer ID' (with space) which is
        awkward as a Python attribute. We rename to 'CustomerID'.
        """
        logger.info("─" * 60)
        logger.info("STEP 3: STANDARDIZING COLUMN NAMES")
        logger.info("─" * 60)

        df.columns = df.columns.str.strip()
        rename_map = {"Customer ID": "CustomerID"}
        df = df.rename(columns=rename_map)

        logger.info("Columns after renaming: %s", list(df.columns))
        return df

    # ── 4. HANDLE MISSING VALUES ─────────────────────────────────────────────
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove or impute missing values with justified decisions.

        DECISION 1 — CustomerID (missing ~25%):
            DROP. There is no way to link anonymous transactions to
            a customer profile. Every downstream module (RFM, CLV,
            churn) requires a CustomerID. Imputing a fake ID would
            corrupt segmentation results.

        DECISION 2 — Description (missing <1%):
            FILL with 'Unknown'. The StockCode still uniquely
            identifies the product; the missing label is cosmetic
            and should not discard revenue-generating records.
        """
        logger.info("─" * 60)
        logger.info("STEP 4: HANDLING MISSING VALUES")
        logger.info("─" * 60)

        n_before = len(df)

        # Drop rows where CustomerID is null
        null_cid = df["CustomerID"].isnull().sum()
        df = df.dropna(subset=["CustomerID"])
        logger.info("Dropped %d rows with missing CustomerID (%.1f%% of total)",
                    null_cid, null_cid / n_before * 100)

        # Fill missing Description
        null_desc = df["Description"].isnull().sum()
        df["Description"] = df["Description"].fillna("Unknown")
        logger.info("Filled %d missing Description values with 'Unknown'", null_desc)

        self.stats["removed_missing_customerid"] = null_cid
        return df

    # ── 5. REMOVE DUPLICATES ─────────────────────────────────────────────────
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove exact row duplicates.

        CAUSE IN RETAIL DATA: ERP system retries on timeout often
        insert the same transaction twice. Keeping duplicates inflates
        revenue and purchase frequency metrics.
        """
        logger.info("─" * 60)
        logger.info("STEP 5: REMOVING DUPLICATES")
        logger.info("─" * 60)

        n_before = len(df)
        df = df.drop_duplicates()
        removed = n_before - len(df)
        logger.info("Removed %d duplicate rows", removed)

        self.stats["removed_duplicates"] = removed
        return df

    # ── 6. HANDLE CANCELLED INVOICES ─────────────────────────────────────────
    def handle_cancelled_invoices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Separate cancelled invoices (Invoice prefix = 'C').

        BUSINESS CONTEXT:
            Cancellations = returns or order reversals. Including them
            in sales analysis would undercount true revenue. However,
            they are VALUABLE for returns analysis and customer satisfaction
            scoring, so we save them separately rather than discarding.

        DATA SCIENCE NOTE:
            In some analyses (e.g., churn detection) a customer who
            exclusively cancels is a strong churn signal. The saved
            file enables that pattern to be studied.
        """
        logger.info("─" * 60)
        logger.info("STEP 6: HANDLING CANCELLED INVOICES")
        logger.info("─" * 60)

        mask_cancelled = df["Invoice"].astype(str).str.startswith("C")
        cancelled_df   = df[mask_cancelled].copy()
        df             = df[~mask_cancelled].copy()

        cancelled_path = PROCESSED_DATA_DIR / "cancelled_invoices.csv"
        cancelled_df.to_csv(cancelled_path, index=False)

        logger.info("Separated %d cancelled invoices → saved to %s",
                    len(cancelled_df), cancelled_path.name)
        logger.info("Remaining sales transactions: %d", len(df))

        self.stats["cancelled_invoices"] = len(cancelled_df)
        return df

    # ── 7. VALIDATE QUANTITIES ───────────────────────────────────────────────
    def validate_quantities(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove records with Quantity ≤ 0.

        After separating cancellations, any remaining negative or zero
        quantity is a data entry error with no business meaning.
        Zero-quantity line items could have been system-generated
        placeholders or test records.
        """
        logger.info("─" * 60)
        logger.info("STEP 7: VALIDATING QUANTITIES")
        logger.info("─" * 60)

        n_before = len(df)
        df = df[df["Quantity"] > 0]
        removed = n_before - len(df)
        logger.info("Removed %d rows with Quantity ≤ 0", removed)
        logger.info("Quantity stats after cleaning: min=%.0f  max=%.0f  mean=%.1f",
                    df["Quantity"].min(), df["Quantity"].max(), df["Quantity"].mean())

        self.stats["removed_invalid_quantity"] = removed
        return df

    # ── 8. VALIDATE PRICES ───────────────────────────────────────────────────
    def validate_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove records with Price ≤ 0.

        Zero-price records represent complimentary items or system entries
        that carry no revenue. Including them in AOV calculations would
        deflate the metric and misrepresent the basket value.
        """
        logger.info("─" * 60)
        logger.info("STEP 8: VALIDATING PRICES")
        logger.info("─" * 60)

        n_before = len(df)
        df = df[df["Price"] > 0]
        removed = n_before - len(df)
        logger.info("Removed %d rows with Price ≤ 0", removed)
        logger.info("Price stats after cleaning: min=£%.2f  max=£%.2f  mean=£%.2f",
                    df["Price"].min(), df["Price"].max(), df["Price"].mean())

        self.stats["removed_invalid_price"] = removed
        return df

    # ── 9. REMOVE ADMINISTRATIVE RECORDS ─────────────────────────────────────
    def remove_admin_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove non-product operational records.

        Certain StockCodes (POST = postage, D = discount, M = manual,
        BANK CHARGES, etc.) represent overhead entries, not merchandise.
        They distort basket analysis (no one 'buys' postage with a vase)
        and skew product-level revenue stats.
        """
        logger.info("─" * 60)
        logger.info("STEP 9: REMOVING ADMINISTRATIVE RECORDS")
        logger.info("─" * 60)

        n_before = len(df)
        upper_codes = df["StockCode"].astype(str).str.strip().str.upper()
        df = df[~upper_codes.isin(ADMIN_STOCK_CODES)]
        removed = n_before - len(df)
        logger.info("Removed %d administrative / non-product records", removed)
        logger.info("Admin StockCodes excluded: %s", ADMIN_STOCK_CODES)

        self.stats["removed_admin_records"] = removed
        return df

    # ── 10. CONVERT DATETIMES & EXTRACT FEATURES ─────────────────────────────
    def convert_datetime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert InvoiceDate to datetime and extract temporal features.

        WHY EXTRACT FEATURES HERE?
            Storing Year, Month, Quarter, DayOfWeek in the clean CSV
            avoids re-parsing in every downstream script and makes
            SQL-style GROUP BY operations trivial in pandas.
        """
        logger.info("─" * 60)
        logger.info("STEP 10: DATETIME CONVERSION AND FEATURE EXTRACTION")
        logger.info("─" * 60)

        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

        df["Year"]       = df["InvoiceDate"].dt.year
        df["Month"]      = df["InvoiceDate"].dt.month
        df["Quarter"]    = df["InvoiceDate"].dt.quarter
        df["Day"]        = df["InvoiceDate"].dt.day
        df["DayOfWeek"]  = df["InvoiceDate"].dt.dayofweek   # 0 = Monday
        df["DayName"]    = df["InvoiceDate"].dt.day_name()
        df["WeekOfYear"] = df["InvoiceDate"].dt.isocalendar().week.astype(int)
        df["Hour"]       = df["InvoiceDate"].dt.hour

        logger.info("Date range: %s  →  %s",
                    df["InvoiceDate"].min().date(),
                    df["InvoiceDate"].max().date())
        logger.info("Temporal features added: Year, Month, Quarter, Day, "
                    "DayOfWeek, DayName, WeekOfYear, Hour")
        return df

    # ── 11. ENGINEER BUSINESS FEATURES ───────────────────────────────────────
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived business metrics.

        TotalRevenue = Quantity × Price
            The single most important metric. All revenue KPIs flow
            from this column.

        Type standardisation ensures consistent joins across scripts:
            CustomerID as int, StockCode/Country as string.
        """
        logger.info("─" * 60)
        logger.info("STEP 11: FEATURE ENGINEERING")
        logger.info("─" * 60)

        df["TotalRevenue"] = (df["Quantity"] * df["Price"]).round(2)

        df["CustomerID"]  = df["CustomerID"].astype(int)
        df["StockCode"]   = df["StockCode"].astype(str).str.strip().str.upper()
        df["Description"] = df["Description"].astype(str).str.strip().str.title()
        df["Invoice"]     = df["Invoice"].astype(str).str.strip()
        df["Country"]     = df["Country"].astype(str).str.strip()

        logger.info("TotalRevenue engineered:  £%,.2f total across all transactions",
                    df["TotalRevenue"].sum())
        logger.info("Unique customers  : %d", df["CustomerID"].nunique())
        logger.info("Unique products   : %d", df["StockCode"].nunique())
        logger.info("Unique invoices   : %d", df["Invoice"].nunique())
        logger.info("Countries covered : %d", df["Country"].nunique())
        return df

    # ── 12. OUTLIER ANALYSIS ─────────────────────────────────────────────────
    def detect_outliers(self, df: pd.DataFrame) -> dict:
        """
        Detect extreme outliers using the 3×IQR fence method.

        APPROACH — DETECT, DON'T REMOVE:
            In retail, genuine bulk orders (e.g., a wholesaler ordering
            10,000 units) are REAL transactions worth keeping. We log
            the outlier counts so a human can decide whether to cap
            them for specific models (churn_prediction.py clips at
            the 99th percentile for ML stability).
        """
        logger.info("─" * 60)
        logger.info("STEP 12: OUTLIER ANALYSIS (detect only, no removal)")
        logger.info("─" * 60)

        outlier_report = {}
        for col in ["Quantity", "Price", "TotalRevenue"]:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr     = q3 - q1
            fence_upper = q3 + 3 * iqr
            fence_lower = max(0, q1 - 3 * iqr)
            n_outliers  = ((df[col] < fence_lower) | (df[col] > fence_upper)).sum()
            outlier_report[col] = {
                "n_outliers"   : int(n_outliers),
                "pct_outliers" : round(n_outliers / len(df) * 100, 3),
                "fence_upper"  : round(fence_upper, 2),
                "fence_lower"  : round(fence_lower, 2),
                "p99"          : round(df[col].quantile(0.99), 2),
            }
            logger.info("%-15s  outliers=%d (%.2f%%)  upper_fence=%.2f",
                        col, n_outliers, n_outliers / len(df) * 100, fence_upper)

        self.stats["outliers"] = outlier_report
        return df

    # ── 13. OPTIMIZE DTYPES ──────────────────────────────────────────────────
    def optimize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert low-cardinality string columns to 'category' dtype.

        IMPACT: Typically reduces memory footprint by 40–70% for
        columns like Country (< 50 unique values across millions of rows).
        Faster groupby operations are a secondary benefit.
        """
        logger.info("─" * 60)
        logger.info("STEP 13: DTYPE OPTIMIZATION")
        logger.info("─" * 60)

        mem_before = df.memory_usage(deep=True).sum() / 1024 ** 2

        for col in ["Country", "DayName", "StockCode", "Description"]:
            if col in df.columns:
                df[col] = df[col].astype("category")

        mem_after = df.memory_usage(deep=True).sum() / 1024 ** 2
        logger.info("Memory: %.2f MB  →  %.2f MB  (saved %.2f MB)",
                    mem_before, mem_after, mem_before - mem_after)
        return df

    # ── 14. SAVE & REPORT ────────────────────────────────────────────────────
    def save_cleaned_data(self, df: pd.DataFrame) -> str:
        """
        Persist the clean dataset and write a human-readable audit report.

        Category dtype is converted back to string for CSV compatibility.
        """
        logger.info("─" * 60)
        logger.info("STEP 14: SAVING CLEANED DATA")
        logger.info("─" * 60)

        # Materialise categories before CSV export
        save_df = df.copy()
        for col in save_df.select_dtypes("category").columns:
            save_df[col] = save_df[col].astype(str)

        output_path = PROCESSED_DATA_DIR / "cleaned_data.csv"
        save_df.to_csv(output_path, index=False)
        logger.info("Saved: %s  (%d rows × %d cols)", output_path.name, *save_df.shape)

        # ── Write audit report ──────────────────────────────────────────────
        self.stats["final_records"]    = len(df)
        self.stats["records_removed"]  = self.stats["initial_records"] - len(df)
        self.stats["retention_rate"]   = round(len(df) / self.stats["initial_records"] * 100, 2)

        report_lines = [
            "=" * 56,
            "       DATA CLEANING AUDIT REPORT",
            f"       Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 56,
            "",
            f"  Initial records              : {self.stats['initial_records']:>12,}",
            f"  Removed — missing CustomerID : {self.stats.get('removed_missing_customerid', 0):>12,}",
            f"  Removed — duplicates         : {self.stats.get('removed_duplicates', 0):>12,}",
            f"  Separated — cancellations    : {self.stats.get('cancelled_invoices', 0):>12,}",
            f"  Removed — invalid Quantity   : {self.stats.get('removed_invalid_quantity', 0):>12,}",
            f"  Removed — invalid Price      : {self.stats.get('removed_invalid_price', 0):>12,}",
            f"  Removed — admin records      : {self.stats.get('removed_admin_records', 0):>12,}",
            "",
            f"  Final clean records          : {self.stats['final_records']:>12,}",
            f"  Records removed (total)      : {self.stats['records_removed']:>12,}",
            f"  Data retention rate          : {self.stats['retention_rate']:>11.1f}%",
            "",
            "  Outlier Summary (3×IQR fence, no removal):",
        ]
        for col, info in self.stats.get("outliers", {}).items():
            report_lines.append(
                f"    {col:<18}: {info['n_outliers']:>6} rows "
                f"({info['pct_outliers']:.2f}%)  upper fence = {info['fence_upper']}"
            )
        report_lines.append("=" * 56)

        report_path = REPORTS_DIR / "data_cleaning_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(report_lines))

        logger.info("Audit report saved: %s", report_path.name)
        return str(output_path)

    # ── MAIN PIPELINE ────────────────────────────────────────────────────────
    def run_pipeline(self) -> pd.DataFrame:
        """
        Execute all cleaning steps in the correct order.
        Returns the fully cleaned DataFrame.
        """
        logger.info("=" * 60)
        logger.info("  DATA CLEANING PIPELINE — START")
        logger.info("=" * 60)

        df = self.load_data()
        self.inspect_data(df)
        df = self.standardize_columns(df)
        df = self.handle_missing_values(df)
        df = self.remove_duplicates(df)
        df = self.handle_cancelled_invoices(df)
        df = self.validate_quantities(df)
        df = self.validate_prices(df)
        df = self.remove_admin_records(df)
        df = self.convert_datetime(df)
        df = self.engineer_features(df)
        df = self.detect_outliers(df)
        df = self.optimize_dtypes(df)
        self.save_cleaned_data(df)

        self.clean_df = df

        logger.info("=" * 60)
        logger.info("  DATA CLEANING PIPELINE — COMPLETE")
        logger.info("  Final shape: %d rows × %d columns", *df.shape)
        logger.info("=" * 60)
        return df


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> pd.DataFrame:
    cleaner = DataCleaner()
    return cleaner.run_pipeline()


if __name__ == "__main__":
    main()
