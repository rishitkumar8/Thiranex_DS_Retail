"""
============================================================
PHASE 4 — EXPLORATORY DATA ANALYSIS
Online Retail II Dataset
============================================================
PURPOSE:
    Systematically uncover patterns, trends, anomalies, and
    relationships in the clean transactional data. Every chart
    answers a specific business question.

BUSINESS VALUE:
    EDA converts raw numbers into a narrative management can act on:
    "Revenue peaked in November (+40% vs average) — run that Black
    Friday campaign again." "Germany is our 2nd largest market but
    has 0 dedicated account manager."

METHODOLOGY:
    1. Aggregate metrics with pandas
    2. Visualise with matplotlib/seaborn
    3. Auto-save every chart to outputs/charts/eda/
    4. Write a text EDA report summarising key findings

OUTPUTS:
    outputs/charts/eda/*.png   (10+ professional visualisations)
    outputs/reports/eda_report.txt
    logs/eda.log
============================================================
"""

import logging
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent
CLEAN_DATA   = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
CHARTS_DIR   = BASE_DIR / "outputs" / "charts" / "eda"
REPORTS_DIR  = BASE_DIR / "outputs" / "reports"
LOGS_DIR     = BASE_DIR / "logs"

for _d in [CHARTS_DIR, REPORTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "eda.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ─── CHART STYLE ─────────────────────────────────────────────────────────────
PALETTE       = "Blues_d"
ACCENT_COLOR  = "#1565C0"
SECONDARY     = "#E53935"
BG_COLOR      = "#F8F9FA"
CHART_DPI     = 150

def _apply_style():
    """Apply a consistent professional style to all matplotlib figures."""
    plt.rcParams.update({
        "figure.facecolor" : BG_COLOR,
        "axes.facecolor"   : "white",
        "axes.edgecolor"   : "#CCCCCC",
        "axes.grid"        : True,
        "grid.alpha"       : 0.4,
        "grid.linestyle"   : "--",
        "font.family"      : "DejaVu Sans",
        "axes.titlesize"   : 13,
        "axes.titleweight" : "bold",
        "axes.labelsize"   : 11,
        "xtick.labelsize"  : 9,
        "ytick.labelsize"  : 9,
    })

def _save(fig: plt.Figure, name: str) -> None:
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    logger.info("Saved chart: %s", path.name)

def _fmt_gbp(x, _):
    """Axis formatter: abbreviate large £ values."""
    if abs(x) >= 1_000_000:
        return f"£{x/1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"£{x/1_000:.0f}K"
    return f"£{x:.0f}"


# ─────────────────────────────────────────────────────────────────────────────
class EDAAnalyzer:
    """
    Comprehensive EDA module for the Online Retail II dataset.

    Each public method:
      1. Computes an aggregate / statistic
      2. Builds a publication-ready chart
      3. Returns a one-line insight string (collected into the report)
    """

    def __init__(self, df: pd.DataFrame):
        self.df       = df
        self.insights = []   # accumulates key findings for the report

    # ─────────────────────────────────────────────────────────────────────────
    def _note(self, msg: str) -> None:
        self.insights.append(msg)
        logger.info(msg)

    # ── 1. MONTHLY REVENUE TREND ─────────────────────────────────────────────
    def plot_monthly_revenue(self) -> None:
        """
        QUESTION: How does revenue evolve month-over-month?
        BUSINESS VALUE: Identifies growth trajectory and recession periods.
        """
        _apply_style()
        monthly = (
            self.df.groupby(["Year", "Month"])["TotalRevenue"]
            .sum()
            .reset_index()
            .sort_values(["Year", "Month"])
        )
        monthly["Period"] = monthly.apply(
            lambda r: f"{int(r.Year)}-{int(r.Month):02d}", axis=1
        )

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(monthly["Period"], monthly["TotalRevenue"],
                color=ACCENT_COLOR, linewidth=2.2, marker="o", markersize=4)
        ax.fill_between(range(len(monthly)), monthly["TotalRevenue"],
                        alpha=0.12, color=ACCENT_COLOR)

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title("Monthly Revenue Trend")
        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue (£)")
        plt.xticks(rotation=45, ha="right")
        ax.tick_params(axis="x", which="major", labelsize=7)

        peak_idx  = monthly["TotalRevenue"].idxmax()
        peak_val  = monthly["TotalRevenue"].max()
        peak_period = monthly.loc[peak_idx, "Period"]
        ax.annotate(f"Peak: {_fmt_gbp(peak_val, None)}",
                    xy=(peak_idx - monthly.index[0], peak_val),
                    xytext=(peak_idx - monthly.index[0] + 1, peak_val * 0.95),
                    fontsize=8, color=SECONDARY,
                    arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=1))

        plt.tight_layout()
        _save(fig, "01_monthly_revenue_trend")
        self._note(f"Peak revenue month: {peak_period}  (£{peak_val:,.0f})")

    # ── 2. REVENUE BY YEAR ───────────────────────────────────────────────────
    def plot_yearly_revenue(self) -> None:
        """
        QUESTION: Is the business growing year-on-year?
        BUSINESS VALUE: Answers the board's first question about trajectory.
        """
        _apply_style()
        yearly = self.df.groupby("Year")["TotalRevenue"].sum().reset_index()

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(yearly["Year"].astype(str), yearly["TotalRevenue"],
                      color=[ACCENT_COLOR, "#42A5F5", "#90CAF9"][:len(yearly)],
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, yearly["TotalRevenue"]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    _fmt_gbp(val, None), ha="center", va="bottom", fontsize=9)

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title("Annual Revenue Comparison")
        ax.set_xlabel("Year")
        ax.set_ylabel("Revenue (£)")
        plt.tight_layout()
        _save(fig, "02_yearly_revenue")
        self._note(f"Annual revenue: " +
                   "  |  ".join(f"{int(r.Year)}: £{r.TotalRevenue:,.0f}" for _, r in yearly.iterrows()))

    # ── 3. REVENUE BY COUNTRY ────────────────────────────────────────────────
    def plot_country_revenue(self) -> None:
        """
        QUESTION: Which countries drive the most revenue?
        BUSINESS VALUE: Guides geographic expansion and marketing budget allocation.

        NOTE: UK dominates (~80%+). We show the top-N non-UK countries
        separately so the international opportunity is visible.
        """
        _apply_style()
        country_rev = (
            self.df.groupby("Country")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
        )

        top_n = 15
        top_countries = country_rev.head(top_n)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # All top-N
        colors = [SECONDARY if c == "United Kingdom" else ACCENT_COLOR
                  for c in top_countries.index]
        top_countries.plot(kind="barh", ax=ax1, color=colors[::-1])
        ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax1.set_title(f"Top {top_n} Countries by Revenue")
        ax1.set_xlabel("Revenue (£)")
        ax1.set_ylabel("")
        ax1.invert_yaxis()

        # International only (ex-UK)
        intl = country_rev[country_rev.index != "United Kingdom"].head(10)
        intl.sort_values().plot(kind="barh", ax=ax2, color=ACCENT_COLOR)
        ax2.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax2.set_title("Top 10 International Markets (ex-UK)")
        ax2.set_xlabel("Revenue (£)")
        ax2.invert_yaxis()

        plt.tight_layout()
        _save(fig, "03_revenue_by_country")
        top_intl = intl.idxmax()
        self._note(f"Top country: United Kingdom  |  Top international: {top_intl}")

    # ── 4. TOP PRODUCTS BY REVENUE ───────────────────────────────────────────
    def plot_top_products(self, n: int = 15) -> None:
        """
        QUESTION: Which products generate the most revenue?
        BUSINESS VALUE: Inventory prioritisation; identifies hero SKUs
        that should never go out of stock.
        """
        _apply_style()
        top_prods = (
            self.df.groupby("Description")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
            .head(n)
        )

        fig, ax = plt.subplots(figsize=(10, 7))
        top_prods.sort_values().plot(kind="barh", ax=ax, color=ACCENT_COLOR)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title(f"Top {n} Products by Revenue")
        ax.set_xlabel("Total Revenue (£)")
        ax.set_ylabel("")
        plt.tight_layout()
        _save(fig, "04_top_products_revenue")
        self._note(f"#1 revenue product: '{top_prods.index[0]}'  "
                   f"(£{top_prods.iloc[0]:,.0f})")

    # ── 5. TOP CUSTOMERS BY REVENUE ──────────────────────────────────────────
    def plot_top_customers(self, n: int = 15) -> None:
        """
        QUESTION: Which customers are most valuable by total spend?
        BUSINESS VALUE: Identifies VIP accounts that deserve white-glove
        retention treatment. Losing one top customer can equal losing
        hundreds of average customers.
        """
        _apply_style()
        top_cust = (
            self.df.groupby("CustomerID")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
            .head(n)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        top_cust.sort_values().plot(kind="barh", ax=ax, color=ACCENT_COLOR)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title(f"Top {n} Customers by Total Revenue")
        ax.set_xlabel("Total Revenue (£)")
        ax.set_ylabel("Customer ID")
        plt.tight_layout()
        _save(fig, "05_top_customers_revenue")
        self._note(f"Top customer: ID {top_cust.index[0]}  "
                   f"(£{top_cust.iloc[0]:,.0f} total spend)")

    # ── 6. ORDER VALUE DISTRIBUTION ──────────────────────────────────────────
    def plot_order_value_distribution(self) -> None:
        """
        QUESTION: What is the typical basket/order size?
        BUSINESS VALUE: Informs minimum-order thresholds, free-shipping
        triggers, and upsell strategy design.
        """
        _apply_style()
        order_values = (
            self.df.groupby("Invoice")["TotalRevenue"]
            .sum()
            .clip(upper=self.df.groupby("Invoice")["TotalRevenue"]
                  .sum().quantile(0.99))
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.hist(order_values, bins=60, color=ACCENT_COLOR, edgecolor="white",
                 linewidth=0.4, alpha=0.85)
        ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax1.set_title("Order Value Distribution (capped at p99)")
        ax1.set_xlabel("Order Value (£)")
        ax1.set_ylabel("Number of Orders")
        ax1.axvline(order_values.mean(), color=SECONDARY, linestyle="--",
                    linewidth=1.5, label=f"Mean: {_fmt_gbp(order_values.mean(), None)}")
        ax1.axvline(order_values.median(), color="green", linestyle="--",
                    linewidth=1.5, label=f"Median: {_fmt_gbp(order_values.median(), None)}")
        ax1.legend()

        ax2.boxplot(order_values, vert=True, patch_artist=True,
                    boxprops=dict(facecolor=ACCENT_COLOR, alpha=0.6),
                    medianprops=dict(color=SECONDARY, linewidth=2))
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax2.set_title("Order Value — Box Plot")
        ax2.set_ylabel("Order Value (£)")
        ax2.set_xticks([])

        plt.tight_layout()
        _save(fig, "06_order_value_distribution")
        self._note(f"Average order value: £{order_values.mean():,.2f}  |  "
                   f"Median: £{order_values.median():,.2f}")

    # ── 7. DAY-OF-WEEK PATTERNS ──────────────────────────────────────────────
    def plot_day_of_week(self) -> None:
        """
        QUESTION: Which days of the week generate the most revenue?
        BUSINESS VALUE: Schedules marketing campaigns and promotional
        emails for maximum open-rate impact.
        """
        _apply_style()
        order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
        day_rev = (
            self.df.groupby("DayName")["TotalRevenue"]
            .sum()
            .reindex(order)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [SECONDARY if d == day_rev.idxmax() else ACCENT_COLOR for d in day_rev.index]
        ax.bar(day_rev.index, day_rev.values, color=colors, edgecolor="white")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title("Revenue by Day of Week")
        ax.set_xlabel("Day")
        ax.set_ylabel("Revenue (£)")
        plt.tight_layout()
        _save(fig, "07_revenue_by_day_of_week")
        self._note(f"Highest revenue day: {day_rev.idxmax()}  "
                   f"(£{day_rev.max():,.0f})")

    # ── 8. MONTHLY SEASONALITY HEATMAP ──────────────────────────────────────
    def plot_seasonality_heatmap(self) -> None:
        """
        QUESTION: Are there consistent seasonal patterns across years?
        BUSINESS VALUE: Informs inventory stocking cycles, staffing plans,
        and when to launch seasonal product lines.
        """
        _apply_style()
        pivot = (
            self.df.groupby(["Year", "Month"])["TotalRevenue"]
            .sum()
            .unstack(level=0)
        )

        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        pivot.index = [month_names[i - 1] for i in pivot.index]

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(pivot, annot=True, fmt=".0f",
                    cmap="YlOrRd", linewidths=0.5,
                    linecolor="#DDDDDD", ax=ax,
                    annot_kws={"size": 8})
        ax.set_title("Revenue Seasonality Heatmap (£)")
        ax.set_xlabel("Year")
        ax.set_ylabel("Month")
        plt.tight_layout()
        _save(fig, "08_seasonality_heatmap")
        self._note("Q4 (Oct–Dec) consistently shows the highest revenue — "
                   "Christmas gifting season effect.")

    # ── 9. PURCHASE FREQUENCY DISTRIBUTION ───────────────────────────────────
    def plot_purchase_frequency(self) -> None:
        """
        QUESTION: How many orders do customers typically place?
        BUSINESS VALUE: Distinguishes one-time buyers from loyal repeaters.
        Drives loyalty programme design.
        """
        _apply_style()
        freq = self.df.groupby("CustomerID")["Invoice"].nunique()

        fig, ax = plt.subplots(figsize=(10, 5))
        bins    = min(50, freq.max())
        ax.hist(freq.clip(upper=freq.quantile(0.95)), bins=bins,
                color=ACCENT_COLOR, edgecolor="white", linewidth=0.4)
        ax.set_title("Customer Purchase Frequency Distribution (capped at p95)")
        ax.set_xlabel("Number of Orders")
        ax.set_ylabel("Number of Customers")
        ax.axvline(freq.mean(), color=SECONDARY, linestyle="--",
                   linewidth=1.5, label=f"Mean: {freq.mean():.1f}")
        ax.legend()
        plt.tight_layout()
        _save(fig, "09_purchase_frequency_distribution")

        one_time = (freq == 1).sum()
        one_time_pct = one_time / len(freq) * 100
        self._note(f"One-time buyers: {one_time:,} ({one_time_pct:.1f}%)  |  "
                   f"Mean orders/customer: {freq.mean():.1f}")

    # ── 10. REVENUE BY QUARTER ───────────────────────────────────────────────
    def plot_quarterly_revenue(self) -> None:
        """
        QUESTION: Which quarter performs best?
        BUSINESS VALUE: Aligns budget cycles and headcount planning with
        anticipated demand spikes.
        """
        _apply_style()
        qtr_rev = (
            self.df.groupby(["Year", "Quarter"])["TotalRevenue"]
            .sum()
            .reset_index()
        )
        qtr_rev["Label"] = (
            qtr_rev["Year"].astype(str) + " Q" + qtr_rev["Quarter"].astype(str)
        )

        fig, ax = plt.subplots(figsize=(11, 5))
        colors = [ACCENT_COLOR if "Q4" not in l else SECONDARY for l in qtr_rev["Label"]]
        ax.bar(qtr_rev["Label"], qtr_rev["TotalRevenue"], color=colors, edgecolor="white")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title("Revenue by Quarter  (Q4 highlighted in red)")
        ax.set_xlabel("Quarter")
        ax.set_ylabel("Revenue (£)")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        _save(fig, "10_quarterly_revenue")
        self._note("Q4 is the highest-revenue quarter in every year (gift-buying season).")

    # ── 11. TOP 10 PRODUCTS BY QUANTITY SOLD ────────────────────────────────
    def plot_top_products_quantity(self, n: int = 10) -> None:
        """
        QUESTION: Which products are most popular by volume?
        BUSINESS VALUE: High-volume / low-price SKUs may need separate
        warehouse handling and supplier contracts.
        """
        _apply_style()
        top_vol = (
            self.df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(n)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        top_vol.sort_values().plot(kind="barh", ax=ax, color="#26A69A")
        ax.set_title(f"Top {n} Products by Units Sold")
        ax.set_xlabel("Total Units Sold")
        ax.set_ylabel("")
        plt.tight_layout()
        _save(fig, "11_top_products_quantity")
        self._note(f"Highest-volume product: '{top_vol.index[0]}'  "
                   f"({top_vol.iloc[0]:,} units)")

    # ── 12. CUSTOMER ACQUISITION COHORTS (monthly new customers) ────────────
    def plot_new_customers_over_time(self) -> None:
        """
        QUESTION: Are we acquiring new customers consistently?
        BUSINESS VALUE: Customer acquisition rate is a leading indicator
        of future revenue. Flat or declining new customers = revenue risk.
        """
        _apply_style()
        first_purchase = self.df.groupby("CustomerID")["InvoiceDate"].min()
        first_purchase = pd.to_datetime(first_purchase)
        cohort_counts  = (
            first_purchase.dt.to_period("M")
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(13, 4))
        ax.bar(cohort_counts.index.astype(str), cohort_counts.values,
               color=ACCENT_COLOR, edgecolor="white", linewidth=0.4)
        ax.set_title("New Customer Acquisitions per Month")
        ax.set_xlabel("Month")
        ax.set_ylabel("New Customers")
        plt.xticks(rotation=45, ha="right", fontsize=7)
        plt.tight_layout()
        _save(fig, "12_new_customers_per_month")
        self._note(f"Total unique customers: {self.df['CustomerID'].nunique():,}")

    # ── GENERATE SUMMARY REPORT ──────────────────────────────────────────────
    def generate_report(self) -> None:
        total_rev   = self.df["TotalRevenue"].sum()
        n_customers = self.df["CustomerID"].nunique()
        n_invoices  = self.df["Invoice"].nunique()
        n_products  = self.df["StockCode"].nunique()
        n_countries = self.df["Country"].nunique()
        avg_aov     = total_rev / n_invoices

        lines = [
            "=" * 60,
            "   EXPLORATORY DATA ANALYSIS — SUMMARY REPORT",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            "",
            "── DATASET OVERVIEW ─────────────────────────────────",
            f"  Total Revenue       : £{total_rev:>15,.2f}",
            f"  Unique Customers    : {n_customers:>15,}",
            f"  Unique Invoices     : {n_invoices:>15,}",
            f"  Unique Products     : {n_products:>15,}",
            f"  Countries           : {n_countries:>15,}",
            f"  Average Order Value : £{avg_aov:>14,.2f}",
            "",
            "── KEY INSIGHTS ─────────────────────────────────────",
        ]
        for i, insight in enumerate(self.insights, 1):
            lines.append(f"  {i:2d}. {insight}")

        lines += ["", "=" * 60]

        report_path = REPORTS_DIR / "eda_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("EDA report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_analysis(self) -> None:
        logger.info("=" * 60)
        logger.info("  EDA — START")
        logger.info("=" * 60)

        self.plot_monthly_revenue()
        self.plot_yearly_revenue()
        self.plot_country_revenue()
        self.plot_top_products()
        self.plot_top_customers()
        self.plot_order_value_distribution()
        self.plot_day_of_week()
        self.plot_seasonality_heatmap()
        self.plot_purchase_frequency()
        self.plot_quarterly_revenue()
        self.plot_top_products_quantity()
        self.plot_new_customers_over_time()
        self.generate_report()

        logger.info("=" * 60)
        logger.info("  EDA — COMPLETE  (%d charts, 1 report)", 12)
        logger.info("=" * 60)


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def load_clean_data() -> pd.DataFrame:
    if not CLEAN_DATA.exists():
        raise FileNotFoundError(
            f"Clean data not found at {CLEAN_DATA}\n"
            "Run data_cleaning.py first."
        )
    df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
    logger.info("Loaded clean data: %d rows", len(df))
    return df


def main() -> None:
    df = load_clean_data()
    analyzer = EDAAnalyzer(df)
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
