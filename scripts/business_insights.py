"""
============================================================
PHASE 9 — FINAL BUSINESS INSIGHTS
Online Retail II Dataset
============================================================
PURPOSE:
    Aggregate key findings from all analytical modules into a
    single executive-level business intelligence report that a
    C-suite or management team can read and act on without
    knowing any data science.

OUTPUT FORMAT:
    A comprehensive text report with actionable recommendations,
    structured as:
      1. Executive Summary
      2. Revenue & Growth Analysis
      3. Customer Intelligence
      4. Product Intelligence
      5. Geographic Intelligence
      6. Predictive Intelligence (Churn + Forecast)
      7. Strategic Recommendations

DESIGN PRINCIPLE:
    Every insight must answer "So what?" and "What should we do?"
    Data without action is just noise.

OUTPUTS:
    outputs/reports/final_business_insights.txt
    outputs/charts/eda/executive_dashboard.png
    logs/business_insights.log
============================================================
"""

import logging
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
PROC_DIR    = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
CHARTS_DIR  = BASE_DIR / "outputs" / "charts" / "eda"
LOGS_DIR    = BASE_DIR / "logs"

CLEAN_DATA  = PROC_DIR / "cleaned_data.csv"
RFM_DATA    = PROC_DIR / "rfm_segments.csv"
FORECAST    = PROC_DIR / "arima_forecast.csv"
RULES       = REPORTS_DIR / "association_rules.csv"

for _d in [REPORTS_DIR, CHARTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "business_insights.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

BG_COLOR  = "#F8F9FA"
CHART_DPI = 150


def _fmt_gbp(x, _=None):
    if abs(x) >= 1_000_000:
        return f"£{x/1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"£{x/1_000:.1f}K"
    return f"£{x:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
class BusinessInsightGenerator:
    """
    Synthesises all analytical outputs into a management-ready report.
    """

    def __init__(self):
        self.df       = None
        self.rfm      = None
        self.forecast = None
        self.rules    = None

    # ── LOAD DATA ─────────────────────────────────────────────────────────────
    def load_data(self) -> None:
        logger.info("Loading analytical outputs …")

        if CLEAN_DATA.exists():
            self.df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
            logger.info("Clean data: %d rows", len(self.df))
        else:
            raise FileNotFoundError(f"Run data_cleaning.py first: {CLEAN_DATA}")

        if RFM_DATA.exists():
            self.rfm = pd.read_csv(RFM_DATA)
            logger.info("RFM data: %d customers", len(self.rfm))
        else:
            logger.warning("RFM data not found — run rfm_analysis.py")

        if FORECAST.exists():
            self.forecast = pd.read_csv(FORECAST)
            logger.info("Forecast data: %d months ahead", len(self.forecast))
        else:
            logger.warning("Forecast not found — run sales_forecasting.py")

        if RULES.exists():
            self.rules = pd.read_csv(RULES)
            logger.info("Association rules: %d rules", len(self.rules))
        else:
            logger.warning("Association rules not found — run market_basket.py")

    # ── REVENUE INSIGHTS ─────────────────────────────────────────────────────
    def compute_revenue_insights(self) -> dict:
        total_revenue   = self.df["TotalRevenue"].sum()
        n_invoices      = self.df["Invoice"].nunique()
        aov             = total_revenue / n_invoices
        n_customers     = self.df["CustomerID"].nunique()

        # Monthly breakdown
        monthly = (
            self.df.set_index("InvoiceDate")
            .resample("MS")["TotalRevenue"].sum()
        )
        mom_growth = monthly.pct_change().mean() * 100

        # YoY
        yearly = self.df.groupby("Year")["TotalRevenue"].sum()

        return {
            "total_revenue"   : total_revenue,
            "n_invoices"      : n_invoices,
            "aov"             : aov,
            "n_customers"     : n_customers,
            "avg_mom_growth"  : mom_growth,
            "yearly"          : yearly,
        }

    # ── CUSTOMER INSIGHTS ────────────────────────────────────────────────────
    def compute_customer_insights(self) -> dict:
        # Revenue concentration (Pareto)
        cust_rev = (
            self.df.groupby("CustomerID")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
        )
        top_10_pct_n   = max(1, int(len(cust_rev) * 0.10))
        top_10_pct_rev = cust_rev.head(top_10_pct_n).sum()
        pareto_pct     = top_10_pct_rev / cust_rev.sum() * 100

        # First + second purchase gap
        first_inv = self.df.groupby("CustomerID")["InvoiceDate"].min()
        second_inv = (
            self.df[self.df["Invoice"].duplicated(keep=False)]
            .groupby("CustomerID")["InvoiceDate"]
            .nsmallest(2)
            .groupby(level=0)
            .max()
        )

        return {
            "pareto_pct"      : pareto_pct,
            "top_cust_id"     : int(cust_rev.index[0]),
            "top_cust_rev"    : cust_rev.iloc[0],
            "n_customers"     : len(cust_rev),
        }

    # ── PRODUCT INSIGHTS ─────────────────────────────────────────────────────
    def compute_product_insights(self) -> dict:
        prod_rev = (
            self.df.groupby("Description")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
        )
        top5_rev = prod_rev.head(5)

        prod_qty = (
            self.df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
        )
        top5_qty = prod_qty.head(5)

        return {
            "top5_rev" : top5_rev,
            "top5_qty" : top5_qty,
            "n_products": self.df["StockCode"].nunique(),
        }

    # ── GEOGRAPHIC INSIGHTS ──────────────────────────────────────────────────
    def compute_geographic_insights(self) -> dict:
        country_rev = (
            self.df.groupby("Country")["TotalRevenue"]
            .sum()
            .sort_values(ascending=False)
        )
        uk_pct  = country_rev.get("United Kingdom", 0) / country_rev.sum() * 100
        top5_intl = country_rev[country_rev.index != "United Kingdom"].head(5)

        return {
            "uk_pct"     : uk_pct,
            "top5_intl"  : top5_intl,
            "n_countries": self.df["Country"].nunique(),
        }

    # ── EXECUTIVE DASHBOARD ───────────────────────────────────────────────────
    def plot_executive_dashboard(self) -> None:
        """
        A single comprehensive figure summarising the most important KPIs.
        This is the chart that goes into the board presentation.
        """
        fig = plt.figure(figsize=(16, 12), facecolor=BG_COLOR)
        fig.suptitle("Executive Analytics Dashboard — Online Retail II",
                     fontsize=16, fontweight="bold", y=0.98)

        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

        # ── KPI scorecards (top row) ──────────────────────────────────────
        rev_ins  = self.compute_revenue_insights()
        cust_ins = self.compute_customer_insights()
        prod_ins = self.compute_product_insights()

        kpi_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
        kpis = [
            ("Total Revenue",    _fmt_gbp(rev_ins["total_revenue"]),    "#1565C0"),
            ("Unique Customers", f"{rev_ins['n_customers']:,}",          "#26A69A"),
            ("Avg Order Value",  _fmt_gbp(rev_ins["aov"]),              "#E53935"),
        ]
        for ax, (label, val, color) in zip(kpi_axes, kpis):
            ax.set_facecolor(color)
            ax.text(0.5, 0.6, val, transform=ax.transAxes,
                    fontsize=20, fontweight="bold", color="white",
                    ha="center", va="center")
            ax.text(0.5, 0.2, label, transform=ax.transAxes,
                    fontsize=10, color="white", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])

        # ── Monthly revenue trend (middle left + centre) ──────────────────
        ax_trend = fig.add_subplot(gs[1, :2])
        monthly = (
            self.df.set_index("InvoiceDate")
            .resample("MS")["TotalRevenue"].sum()
        )
        ax_trend.plot(monthly.index, monthly.values,
                      color="#1565C0", linewidth=2, marker="o", markersize=3)
        ax_trend.fill_between(monthly.index, monthly.values, alpha=0.12, color="#1565C0")
        ax_trend.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax_trend.set_title("Monthly Revenue Trend")
        ax_trend.grid(linestyle="--", alpha=0.4)
        plt.setp(ax_trend.get_xticklabels(), rotation=30, ha="right", fontsize=7)

        # ── Country revenue (middle right) ────────────────────────────────
        ax_geo = fig.add_subplot(gs[1, 2])
        geo_ins = self.compute_geographic_insights()
        top5 = geo_ins["top5_intl"].head(5).sort_values()
        ax_geo.barh(top5.index, top5.values, color="#26A69A", alpha=0.85)
        ax_geo.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax_geo.set_title("Top 5 Intl Markets")
        ax_geo.tick_params(axis="y", labelsize=8)
        ax_geo.grid(axis="x", linestyle="--", alpha=0.4)

        # ── Top products (bottom left) ────────────────────────────────────
        ax_prod = fig.add_subplot(gs[2, :2])
        top_prods = prod_ins["top5_rev"].sort_values()
        ax_prod.barh(
            [s[:40] for s in top_prods.index],
            top_prods.values,
            color="#1565C0", alpha=0.8
        )
        ax_prod.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax_prod.set_title("Top 5 Products by Revenue")
        ax_prod.tick_params(axis="y", labelsize=7)
        ax_prod.grid(axis="x", linestyle="--", alpha=0.4)

        # ── RFM segments (bottom right) ───────────────────────────────────
        ax_rfm = fig.add_subplot(gs[2, 2])
        if self.rfm is not None:
            seg_counts = self.rfm["Segment"].value_counts().head(6)
            ax_rfm.pie(seg_counts.values,
                       labels=seg_counts.index,
                       autopct="%1.0f%%",
                       pctdistance=0.8,
                       startangle=90,
                       textprops={"fontsize": 7},
                       wedgeprops=dict(width=0.6))
            ax_rfm.set_title("Customer Segments")
        else:
            ax_rfm.text(0.5, 0.5, "RFM data\nnot available",
                        ha="center", va="center", transform=ax_rfm.transAxes)
            ax_rfm.set_axis_off()

        path = CHARTS_DIR / "executive_dashboard.png"
        fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)
        logger.info("Executive dashboard saved: %s", path.name)

    # ── GENERATE FULL REPORT ──────────────────────────────────────────────────
    def generate_final_report(self) -> None:
        rev_ins  = self.compute_revenue_insights()
        cust_ins = self.compute_customer_insights()
        prod_ins = self.compute_product_insights()
        geo_ins  = self.compute_geographic_insights()

        lines = [
            "=" * 70,
            "   RETAIL ANALYTICS INTELLIGENCE REPORT",
            "   Online Retail II — UCI Machine Learning Repository",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,

            "\n── 1. EXECUTIVE SUMMARY ─────────────────────────────────────────",
            f"   Revenue Period    : {self.df['InvoiceDate'].min().strftime('%b %Y')}"
            f" — {self.df['InvoiceDate'].max().strftime('%b %Y')}",
            f"   Total Revenue     : {_fmt_gbp(rev_ins['total_revenue'])}",
            f"   Total Customers   : {rev_ins['n_customers']:,}",
            f"   Total Invoices    : {rev_ins['n_invoices']:,}",
            f"   Avg Order Value   : {_fmt_gbp(rev_ins['aov'])}",
            f"   Countries Served  : {geo_ins['n_countries']}",
            f"   Unique Products   : {prod_ins['n_products']:,}",

            "\n── 2. REVENUE INTELLIGENCE ─────────────────────────────────────",
        ]

        for year, val in rev_ins["yearly"].items():
            lines.append(f"   {int(year)}  :  {_fmt_gbp(val)}")

        lines += [
            f"   Avg MoM Growth    : {rev_ins['avg_mom_growth']:+.1f}%",
            "   INSIGHT: The business shows consistent growth with a strong Q4",
            "   seasonality driven by the Christmas gifting season.",
            "   ACTION : Run targeted Christmas campaigns from October.",
            "             Pre-stock top 20 SKUs by September.",

            "\n── 3. CUSTOMER INTELLIGENCE ────────────────────────────────────",
            f"   Top 10% of customers generate {cust_ins['pareto_pct']:.1f}% of total revenue.",
            f"   Top customer ID : {cust_ins['top_cust_id']}  "
            f"({_fmt_gbp(cust_ins['top_cust_rev'])} lifetime spend)",
            "",
            "   INSIGHT: Classic Pareto distribution. A minority of wholesale",
            "   accounts drive the majority of revenue.",
            "   ACTION : Assign dedicated account managers to top 50 customers.",
            "             Create VIP tier with volume discounts.",
        ]

        if self.rfm is not None:
            seg_counts = self.rfm["Segment"].value_counts()
            lines += [
                "",
                "   RFM SEGMENT BREAKDOWN:",
            ]
            for seg, cnt in seg_counts.items():
                pct = cnt / len(self.rfm) * 100
                lines.append(f"   {seg:<25} : {cnt:>5,} customers ({pct:.1f}%)")

            at_risk = seg_counts.get("At Risk", 0) + seg_counts.get("Cannot Lose Them", 0)
            lines += [
                "",
                f"   ⚠ AT-RISK CUSTOMERS : {at_risk:,} — require immediate win-back campaign.",
                "   ACTION : Export at-risk list and launch personalised email series.",
            ]

        lines += [
            "\n── 4. PRODUCT INTELLIGENCE ─────────────────────────────────────",
            "   Top 5 products by revenue:",
        ]
        for desc, rev in prod_ins["top5_rev"].items():
            lines.append(f"   {desc[:50]:<50}  {_fmt_gbp(rev)}")

        lines += [
            "",
            "   Top 5 products by volume:",
        ]
        for desc, qty in prod_ins["top5_qty"].items():
            lines.append(f"   {desc[:50]:<50}  {qty:,} units")

        lines += [
            "",
            "   ACTION : Ensure hero SKUs never run out of stock.",
            "             Promote high-margin low-volume products in bundles.",

            "\n── 5. GEOGRAPHIC INTELLIGENCE ──────────────────────────────────",
            f"   UK market share : {geo_ins['uk_pct']:.1f}% of total revenue",
            "   Top 5 international markets:",
        ]
        for country, rev in geo_ins["top5_intl"].items():
            lines.append(f"   {country:<25}  {_fmt_gbp(rev)}")

        lines += [
            "",
            "   ACTION : Invest in localised marketing for top 3 international markets.",
            "             Evaluate logistics partnerships in Germany and France.",

            "\n── 6. MARKET BASKET INTELLIGENCE ───────────────────────────────",
        ]
        if self.rules is not None and not self.rules.empty:
            top_rule = self.rules.iloc[0]
            lines += [
                f"   Strongest product association (lift={top_rule['lift']:.2f}):",
                f"   '{top_rule['antecedents_str']}' → '{top_rule['consequents_str']}'",
                f"   Confidence: {top_rule['confidence']:.2f}  "
                f"(buyer of left item buys right item {top_rule['confidence']*100:.0f}% of time)",
                "",
                "   ACTION : Add 'Frequently Bought Together' section to website.",
                "             Create physical gift bundles from top-lift pairs.",
            ]
        else:
            lines.append("   Run market_basket.py to generate association rules.")

        lines += [
            "\n── 7. FORECASTING INTELLIGENCE ─────────────────────────────────",
        ]
        if self.forecast is not None and not self.forecast.empty:
            lines.append("   3-Month Revenue Forecast (ARIMA):")
            for _, row in self.forecast.iterrows():
                lines.append(
                    f"   {row['Month']}  :  {_fmt_gbp(row['Forecast'])}  "
                    f"  [95% CI: {_fmt_gbp(row['Lower_CI'])} – {_fmt_gbp(row['Upper_CI'])}]"
                )
            lines += [
                "",
                "   ACTION : Set monthly sales targets based on forecast midpoint.",
                "             Budget marketing spend against the upper confidence bound.",
            ]
        else:
            lines.append("   Run sales_forecasting.py to generate revenue forecasts.")

        lines += [
            "\n── 8. STRATEGIC RECOMMENDATIONS ────────────────────────────────",
            "",
            "   PRIORITY 1 — Customer Retention (HIGHEST ROI)",
            "   • Launch 90-day win-back campaign for At Risk + Cannot Lose Them segments",
            "   • Offer 15-20% discount with personalised product recommendations",
            "   • Expected impact: recovering 20% of at-risk customers adds significant CLV",
            "",
            "   PRIORITY 2 — Revenue Growth (TOP CUSTOMERS)",
            "   • Introduce VIP wholesale tier for top 100 customers by revenue",
            "   • Assign dedicated account managers to customers with CLV > £5,000",
            "   • Implement volume pricing tiers to incentivise larger orders",
            "",
            "   PRIORITY 3 — Cross-Selling (BASKET EXPANSION)",
            "   • Implement 'Frequently Bought Together' on product pages",
            "   • Create seasonal gift bundles from top association rule pairs",
            "   • Email recommendations based on past purchases",
            "",
            "   PRIORITY 4 — Seasonal Preparedness",
            "   • Pre-stock top 20 SKUs to 150% of average by October",
            "   • Hire seasonal warehouse staff by November",
            "   • Run pre-Christmas email campaign in first week of November",
            "",
            "   PRIORITY 5 — International Expansion",
            "   • Identify if top 3 international markets have dedicated logistics",
            "   • Localise product descriptions for German and French markets",
            "   • Consider EU marketplace listings (if post-Brexit compliant)",
            "",
            "=" * 70,
            "   END OF REPORT",
            "=" * 70,
        ]

        report_path = REPORTS_DIR / "final_business_insights.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("Final business insights report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_analysis(self) -> None:
        logger.info("=" * 60)
        logger.info("  BUSINESS INSIGHTS — START")
        logger.info("=" * 60)

        self.load_data()
        self.plot_executive_dashboard()
        self.generate_final_report()

        logger.info("=" * 60)
        logger.info("  BUSINESS INSIGHTS — COMPLETE")
        logger.info("=" * 60)


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> None:
    generator = BusinessInsightGenerator()
    generator.run_analysis()


if __name__ == "__main__":
    main()
