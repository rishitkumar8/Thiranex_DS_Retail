"""
============================================================
PHASE 5 — RFM CUSTOMER SEGMENTATION
Online Retail II Dataset
============================================================
PURPOSE:
    Segment customers into actionable groups based on their
    purchasing behaviour using the RFM (Recency, Frequency,
    Monetary) framework.

WHAT IS RFM?
    Recency  (R): How recently did the customer buy?
                  → Lower days = higher engagement
    Frequency (F): How many times has the customer bought?
                  → More invoices = stronger relationship
    Monetary  (M): How much total revenue has the customer generated?
                  → Higher spend = higher business value

WHY RFM?
    It is the industry-standard first-pass customer segmentation
    tool because it requires NO machine learning, is explainable to
    non-technical stakeholders, and produces segments that map
    directly to marketing playbooks.

BUSINESS VALUE:
    Different segments need different treatments:
      Champions      → Reward, up-sell, ask for reviews
      At Risk        → Win-back campaign, personalised discount
      Lost           → Large incentive or write-off decision
      New Customers  → Onboarding sequence, nurture to 2nd purchase

OUTPUTS:
    data/processed/rfm_segments.csv
    outputs/charts/rfm/*.png
    outputs/reports/rfm_report.txt
    logs/rfm_analysis.log
============================================================
"""

import logging
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
CLEAN_DATA  = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
PROC_DIR    = BASE_DIR / "data" / "processed"
CHARTS_DIR  = BASE_DIR / "outputs" / "charts" / "rfm"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
LOGS_DIR    = BASE_DIR / "logs"

for _d in [CHARTS_DIR, REPORTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "rfm_analysis.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─── CHART STYLE ─────────────────────────────────────────────────────────────
BG_COLOR  = "#F8F9FA"
CHART_DPI = 150


def _save(fig, name: str) -> None:
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    logger.info("Saved chart: %s", path.name)


# ─── SEGMENT DEFINITIONS ─────────────────────────────────────────────────────
# Each segment is defined by:
#   label      : display name
#   r_range    : acceptable Recency score range   (higher = more recent)
#   f_range    : acceptable Frequency score range
#   m_range    : acceptable Monetary score range
#   color      : for visualisations
#   strategy   : recommended marketing action

SEGMENTS = [
    {
        "label"    : "Champions",
        "r_range"  : (4, 5), "f_range": (4, 5), "m_range": (4, 5),
        "color"    : "#1565C0",
        "strategy" : "Reward loyalty. Up-sell premium products. Ask for referrals.",
    },
    {
        "label"    : "Loyal Customers",
        "r_range"  : (2, 5), "f_range": (3, 5), "m_range": (3, 5),
        "color"    : "#42A5F5",
        "strategy" : "Offer loyalty programme. Upsell. Solicit product reviews.",
    },
    {
        "label"    : "Potential Loyalists",
        "r_range"  : (3, 5), "f_range": (1, 3), "m_range": (1, 3),
        "color"    : "#26A69A",
        "strategy" : "Membership or loyalty programme. Recommend related products.",
    },
    {
        "label"    : "New Customers",
        "r_range"  : (4, 5), "f_range": (1, 1), "m_range": (1, 1),
        "color"    : "#66BB6A",
        "strategy" : "Onboarding series. Showcase product range. Aim for 2nd purchase.",
    },
    {
        "label"    : "Promising",
        "r_range"  : (3, 4), "f_range": (1, 1), "m_range": (1, 1),
        "color"    : "#FFCA28",
        "strategy" : "Brand awareness. Free trial offer. Targeted email campaign.",
    },
    {
        "label"    : "Need Attention",
        "r_range"  : (2, 3), "f_range": (2, 3), "m_range": (2, 3),
        "color"    : "#FFA726",
        "strategy" : "Limited-time offer. Personalised recommendation. Re-engage now.",
    },
    {
        "label"    : "About To Sleep",
        "r_range"  : (2, 3), "f_range": (1, 2), "m_range": (1, 2),
        "color"    : "#FF7043",
        "strategy" : "Share valuable resources. Recommend trending products.",
    },
    {
        "label"    : "At Risk",
        "r_range"  : (1, 2), "f_range": (2, 5), "m_range": (2, 5),
        "color"    : "#E53935",
        "strategy" : "Personalised win-back email. Heavy discount. Call high-value ones.",
    },
    {
        "label"    : "Cannot Lose Them",
        "r_range"  : (1, 1), "f_range": (4, 5), "m_range": (4, 5),
        "color"    : "#B71C1C",
        "strategy" : "Win back ASAP. Talk to them. Do not let them go to a competitor.",
    },
    {
        "label"    : "Hibernating",
        "r_range"  : (1, 2), "f_range": (1, 2), "m_range": (1, 2),
        "color"    : "#9E9E9E",
        "strategy" : "Offer relevant product. Revisit value proposition.",
    },
    {
        "label"    : "Lost",
        "r_range"  : (1, 1), "f_range": (1, 2), "m_range": (1, 2),
        "color"    : "#616161",
        "strategy" : "Revive with strong incentive. If no response — accept as lost.",
    },
]


def _segment_label(r: int, f: int, m: int) -> str:
    """Map individual R/F/M scores to a segment label."""
    for seg in SEGMENTS:
        if (seg["r_range"][0] <= r <= seg["r_range"][1] and
                seg["f_range"][0] <= f <= seg["f_range"][1] and
                seg["m_range"][0] <= m <= seg["m_range"][1]):
            return seg["label"]
    return "Other"


# ─────────────────────────────────────────────────────────────────────────────
class RFMAnalyzer:
    """
    Full RFM segmentation pipeline.

    Steps:
      1. Calculate raw R, F, M values per customer
      2. Score each dimension into quintiles (1–5)
      3. Map score combinations to business segments
      4. Visualise distribution and profiles
      5. Export enriched customer table
    """

    def __init__(self, df: pd.DataFrame):
        self.df    = df
        self.rfm   = None

    # ── 1. CALCULATE RFM VALUES ───────────────────────────────────────────────
    def calculate_rfm(self) -> pd.DataFrame:
        """
        Compute raw R, F, M metrics per customer.

        REFERENCE DATE:
            We use max(InvoiceDate) + 1 day so that the most active
            customer on the last day has Recency = 1 (not 0).

        FREQUENCY:
            Count of UNIQUE invoices (not line items) because one
            shopping trip = one visit regardless of items bought.

        MONETARY:
            Sum of TotalRevenue — the lifetime value contributed.
        """
        logger.info("─" * 60)
        logger.info("STEP 1: CALCULATING RAW RFM VALUES")
        logger.info("─" * 60)

        reference_date = self.df["InvoiceDate"].max() + pd.Timedelta(days=1)
        logger.info("Reference date: %s", reference_date.date())

        rfm = (
            self.df
            .groupby("CustomerID")
            .agg(
                Recency=("InvoiceDate",   lambda x: (reference_date - x.max()).days),
                Frequency=("Invoice",     "nunique"),
                Monetary=("TotalRevenue", "sum"),
            )
            .reset_index()
        )

        rfm["Monetary"] = rfm["Monetary"].round(2)

        logger.info("RFM computed for %d customers", len(rfm))
        logger.info("Recency  — min: %d days  max: %d days  mean: %.0f days",
                    rfm["Recency"].min(), rfm["Recency"].max(), rfm["Recency"].mean())
        logger.info("Frequency— min: %d      max: %d      mean: %.1f",
                    rfm["Frequency"].min(), rfm["Frequency"].max(), rfm["Frequency"].mean())
        logger.info("Monetary — min: £%.0f  max: £%.0f  mean: £%.0f",
                    rfm["Monetary"].min(), rfm["Monetary"].max(), rfm["Monetary"].mean())

        self.rfm = rfm
        return rfm

    # ── 2. SCORE RFM DIMENSIONS ───────────────────────────────────────────────
    def score_rfm(self) -> pd.DataFrame:
        """
        Convert raw values to quintile scores 1–5.

        SCORING RULES:
          R: Lower recency = better → score 5 for most recent
          F: Higher frequency = better → score 5 for most frequent
          M: Higher monetary = better → score 5 for highest spend

        DUPLICATE HANDLING:
            pd.qcut with duplicates="drop" gracefully handles ties.
        """
        logger.info("─" * 60)
        logger.info("STEP 2: SCORING RFM INTO QUINTILES (1–5)")
        logger.info("─" * 60)

        rfm = self.rfm.copy()

        rfm["R_Score"] = pd.qcut(rfm["Recency"],   q=5,
                                  labels=[5, 4, 3, 2, 1],
                                  duplicates="drop").astype(int)
        rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"),
                                  q=5, labels=[1, 2, 3, 4, 5],
                                  duplicates="drop").astype(int)
        rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"),
                                  q=5, labels=[1, 2, 3, 4, 5],
                                  duplicates="drop").astype(int)

        rfm["RFM_Score"]  = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
        rfm["RFM_Segment_Code"] = (
            rfm["R_Score"].astype(str)
            + rfm["F_Score"].astype(str)
            + rfm["M_Score"].astype(str)
        )

        logger.info("RFM composite scores — min: %d  max: %d  mean: %.1f",
                    rfm["RFM_Score"].min(), rfm["RFM_Score"].max(),
                    rfm["RFM_Score"].mean())

        self.rfm = rfm
        return rfm

    # ── 3. ASSIGN SEGMENTS ────────────────────────────────────────────────────
    def assign_segments(self) -> pd.DataFrame:
        """
        Map each customer's R/F/M score triple to a named segment.
        """
        logger.info("─" * 60)
        logger.info("STEP 3: ASSIGNING CUSTOMER SEGMENTS")
        logger.info("─" * 60)

        self.rfm["Segment"] = self.rfm.apply(
            lambda row: _segment_label(row["R_Score"], row["F_Score"], row["M_Score"]),
            axis=1,
        )

        seg_counts = self.rfm["Segment"].value_counts()
        logger.info("Segment distribution:")
        for seg, cnt in seg_counts.items():
            pct = cnt / len(self.rfm) * 100
            logger.info("  %-25s : %5d customers  (%5.1f%%)", seg, cnt, pct)

        return self.rfm

    # ── 4. VISUALISE SEGMENT DISTRIBUTION ────────────────────────────────────
    def plot_segment_distribution(self) -> None:
        """
        Bar chart: how many customers fall in each segment.
        """
        seg_counts = self.rfm["Segment"].value_counts()
        seg_color  = {s["label"]: s["color"] for s in SEGMENTS}
        colors     = [seg_color.get(s, "#90A4AE") for s in seg_counts.index]

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
        seg_counts.plot(kind="barh", ax=ax, color=colors[::-1])
        ax.set_title("Customer Segments — Count", fontsize=13, fontweight="bold")
        ax.set_xlabel("Number of Customers")
        ax.set_ylabel("Segment")
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "01_segment_distribution")

    # ── 5. VISUALISE SEGMENT REVENUE ─────────────────────────────────────────
    def plot_segment_revenue(self) -> None:
        """
        Bar chart: total revenue contribution per segment.
        """
        seg_rev   = self.rfm.groupby("Segment")["Monetary"].sum().sort_values()
        seg_color = {s["label"]: s["color"] for s in SEGMENTS}
        colors    = [seg_color.get(s, "#90A4AE") for s in seg_rev.index]

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
        seg_rev.plot(kind="barh", ax=ax, color=colors)
        ax.set_title("Revenue by Customer Segment", fontsize=13, fontweight="bold")
        ax.set_xlabel("Total Revenue (£)")
        ax.set_ylabel("Segment")
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"£{x/1_000:.0f}K" if x < 1e6 else f"£{x/1e6:.1f}M")
        )
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "02_segment_revenue")

    # ── 6. RFM SCORE DISTRIBUTION ─────────────────────────────────────────────
    def plot_rfm_distributions(self) -> None:
        """
        Histograms for R, F, M raw values and composite score.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=BG_COLOR)
        fig.suptitle("RFM Raw Value Distributions", fontsize=14, fontweight="bold")

        config = [
            (axes[0][0], "Recency",   "Days Since Last Purchase", "#1565C0"),
            (axes[0][1], "Frequency", "Number of Orders",         "#26A69A"),
            (axes[1][0], "Monetary",  "Total Spend (£)",          "#FF7043"),
            (axes[1][1], "RFM_Score", "Composite RFM Score",      "#7B1FA2"),
        ]
        for ax, col, xlabel, color in config:
            data = self.rfm[col].clip(
                upper=self.rfm[col].quantile(0.99)
            )
            ax.hist(data, bins=40, color=color, edgecolor="white",
                    linewidth=0.3, alpha=0.85)
            ax.set_title(col)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Count")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.axvline(self.rfm[col].mean(), color="black", linestyle="--",
                       linewidth=1.2, label=f"Mean={self.rfm[col].mean():.1f}")
            ax.legend(fontsize=8)

        plt.tight_layout()
        _save(fig, "03_rfm_distributions")

    # ── 7. SEGMENT PROFILE HEATMAP ────────────────────────────────────────────
    def plot_segment_profile_heatmap(self) -> None:
        """
        Heatmap showing average R, F, M score per segment.
        Useful for understanding what differentiates each segment.
        """
        profile = (
            self.rfm.groupby("Segment")[["R_Score", "F_Score", "M_Score"]]
            .mean()
            .round(2)
        )

        fig, ax = plt.subplots(figsize=(7, 7), facecolor=BG_COLOR)
        sns.heatmap(profile, annot=True, fmt=".1f",
                    cmap="RdYlGn", linewidths=0.5,
                    linecolor="#DDDDDD", vmin=1, vmax=5, ax=ax,
                    annot_kws={"size": 10})
        ax.set_title("Segment RFM Score Profile\n(1=low, 5=high)",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("RFM Dimension")
        ax.set_ylabel("Segment")
        plt.tight_layout()
        _save(fig, "04_segment_profile_heatmap")

    # ── 8. TREEMAP-STYLE PIE ─────────────────────────────────────────────────
    def plot_segment_pie(self) -> None:
        """
        Donut chart showing customer count share per segment.
        """
        seg_counts = self.rfm["Segment"].value_counts()
        seg_color  = {s["label"]: s["color"] for s in SEGMENTS}
        colors     = [seg_color.get(s, "#90A4AE") for s in seg_counts.index]

        fig, ax = plt.subplots(figsize=(9, 9), facecolor=BG_COLOR)
        wedges, texts, autotexts = ax.pie(
            seg_counts,
            labels=seg_counts.index,
            colors=colors,
            autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
            pctdistance=0.82,
            startangle=140,
            wedgeprops=dict(width=0.55, edgecolor="white"),
        )
        for t in texts:
            t.set_fontsize(8)
        for at in autotexts:
            at.set_fontsize(8)
        ax.set_title("Customer Segment Share", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "05_segment_pie_chart")

    # ── 9. SAVE RFM DATA ─────────────────────────────────────────────────────
    def save_rfm_data(self) -> str:
        out_path = PROC_DIR / "rfm_segments.csv"
        self.rfm.to_csv(out_path, index=False)
        logger.info("RFM segments saved: %s  (%d customers)", out_path.name, len(self.rfm))
        return str(out_path)

    # ── 10. GENERATE REPORT ──────────────────────────────────────────────────
    def generate_report(self) -> None:
        seg_summary = (
            self.rfm.groupby("Segment")
            .agg(
                CustomerCount=("CustomerID",  "count"),
                AvgRecency=   ("Recency",     "mean"),
                AvgFrequency= ("Frequency",   "mean"),
                AvgMonetary=  ("Monetary",    "mean"),
                TotalRevenue= ("Monetary",    "sum"),
            )
            .round(1)
            .sort_values("TotalRevenue", ascending=False)
        )

        seg_strategy = {s["label"]: s["strategy"] for s in SEGMENTS}

        lines = [
            "=" * 70,
            "   RFM CUSTOMER SEGMENTATION REPORT",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
            f"  Total Customers Segmented : {len(self.rfm):,}",
            "",
            "─" * 70,
            f"  {'Segment':<25} {'Customers':>10} {'Avg R':>7} "
            f"{'Avg F':>7} {'Avg M (£)':>10} {'Revenue (£)':>14}",
            "─" * 70,
        ]
        for seg, row in seg_summary.iterrows():
            lines.append(
                f"  {seg:<25} {int(row.CustomerCount):>10,} "
                f"{row.AvgRecency:>7.0f} {row.AvgFrequency:>7.1f} "
                f"{row.AvgMonetary:>10,.0f} {row.TotalRevenue:>14,.0f}"
            )

        lines += ["", "─" * 70, "  RECOMMENDED ACTIONS PER SEGMENT", "─" * 70]
        for seg, row in seg_summary.iterrows():
            strategy = seg_strategy.get(seg, "Review individually.")
            lines.append(f"\n  [{seg}]")
            lines.append(f"    {strategy}")

        lines += ["", "=" * 70]

        report_path = REPORTS_DIR / "rfm_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("RFM report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_analysis(self) -> pd.DataFrame:
        logger.info("=" * 60)
        logger.info("  RFM ANALYSIS — START")
        logger.info("=" * 60)

        self.calculate_rfm()
        self.score_rfm()
        self.assign_segments()
        self.plot_segment_distribution()
        self.plot_segment_revenue()
        self.plot_rfm_distributions()
        self.plot_segment_profile_heatmap()
        self.plot_segment_pie()
        self.save_rfm_data()
        self.generate_report()

        logger.info("=" * 60)
        logger.info("  RFM ANALYSIS — COMPLETE")
        logger.info("=" * 60)
        return self.rfm


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> pd.DataFrame:
    if not CLEAN_DATA.exists():
        raise FileNotFoundError(f"Run data_cleaning.py first. Expected: {CLEAN_DATA}")
    df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
    analyzer = RFMAnalyzer(df)
    return analyzer.run_analysis()


if __name__ == "__main__":
    main()
