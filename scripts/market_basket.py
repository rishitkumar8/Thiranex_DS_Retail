"""
============================================================
PHASE 6 — MARKET BASKET ANALYSIS
Online Retail II Dataset
============================================================
PURPOSE:
    Discover which products are frequently purchased together
    using the Apriori algorithm and Association Rule Mining.

KEY CONCEPTS:
    Support    = P(A ∩ B)
                 How often the itemset appears in all transactions.
                 Business meaning: "This combination is common."

    Confidence = P(B | A) = P(A ∩ B) / P(A)
                 Given A is in the basket, how likely is B?
                 Business meaning: "Reliability of the rule."

    Lift       = Confidence / P(B)
                 How much more likely B is bought with A vs alone.
                 Lift > 1 → positive association (products attract)
                 Lift < 1 → negative association (products substitute)
                 Lift = 1 → independent (no useful rule)

BUSINESS APPLICATIONS:
    Cross-selling  : "Customers who bought X also bought Y"
    Product bundling: Create physical gift sets from top pairs
    Store layout   : Place associated items near each other
    Email campaigns: Recommend Y to buyers of X who haven't yet

IMPORTANT NOTE ON DATA:
    Online Retail II has many very small transactions (1 item).
    We apply the Apriori algorithm only to transactions with
    ≥ 2 distinct products to avoid trivial single-item rules.

OUTPUTS:
    outputs/reports/association_rules.csv
    outputs/charts/basket/*.png
    outputs/reports/market_basket_report.txt
    logs/market_basket.log
============================================================
"""

import logging
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    MLXTEND_AVAILABLE = True
except ImportError:
    MLXTEND_AVAILABLE = False
    print("WARNING: mlxtend not installed. Install with: pip install mlxtend")


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
CLEAN_DATA  = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
PROC_DIR    = BASE_DIR / "data" / "processed"
CHARTS_DIR  = BASE_DIR / "outputs" / "charts" / "basket"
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
        logging.FileHandler(LOGS_DIR / "market_basket.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

BG_COLOR  = "#F8F9FA"
CHART_DPI = 150


def _save(fig, name: str) -> None:
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    logger.info("Saved chart: %s", path.name)


# ─────────────────────────────────────────────────────────────────────────────
class MarketBasketAnalyzer:
    """
    Apriori-based association rule mining pipeline.

    Workflow:
      1. Filter to UK transactions (largest market; most basket diversity)
      2. Build binary transaction matrix (invoice × product)
      3. Run Apriori to find frequent itemsets
      4. Generate association rules (support, confidence, lift)
      5. Rank by lift for the most actionable recommendations
      6. Visualise and export
    """

    def __init__(self, df: pd.DataFrame):
        self.df    = df
        self.rules = None

    # ── 1. PREPARE TRANSACTION MATRIX ────────────────────────────────────────
    def prepare_transactions(self,
                              country: str = "United Kingdom",
                              min_products_per_invoice: int = 2,
                              max_invoices: int = 20_000) -> pd.DataFrame:
        """
        Build the boolean invoice × product matrix required by Apriori.

        COUNTRY FILTER:
            UK has the most transactions. Running Apriori on the full
            multi-country dataset would merge buying habits that differ
            by region and dilute support scores.

        MAX_INVOICES:
            Apriori is computationally expensive. We cap at 20k invoices
            to keep runtime under 5 minutes on standard hardware.
            A production system would use batching or FP-Growth instead.

        PRODUCT LIMIT:
            We keep only the top-500 products by frequency.
            Rare products cannot reach meaningful support thresholds and
            create a very sparse matrix (bad for Apriori performance).
        """
        logger.info("─" * 60)
        logger.info("STEP 1: PREPARING TRANSACTION MATRIX")
        logger.info("─" * 60)

        # Filter country
        df_country = self.df[self.df["Country"] == country].copy()
        logger.info("Country filter '%s': %d records", country, len(df_country))

        # Keep top-500 products by frequency
        top_products = (
            df_country.groupby("Description")["Invoice"]
            .nunique()
            .sort_values(ascending=False)
            .head(500)
            .index.tolist()
        )
        df_country = df_country[df_country["Description"].isin(top_products)]

        # Keep invoices with multiple distinct products
        invoice_sizes = df_country.groupby("Invoice")["Description"].nunique()
        multi_invoices = invoice_sizes[invoice_sizes >= min_products_per_invoice].index
        df_country = df_country[df_country["Invoice"].isin(multi_invoices)]

        logger.info("After multi-product filter: %d invoices", df_country["Invoice"].nunique())

        # Cap invoices for performance
        unique_invoices = df_country["Invoice"].unique()
        if len(unique_invoices) > max_invoices:
            unique_invoices = unique_invoices[:max_invoices]
            df_country = df_country[df_country["Invoice"].isin(unique_invoices)]
            logger.info("Capped to %d invoices for computational feasibility", max_invoices)

        # Build pivot table (invoice × product, True/False)
        basket = (
            df_country
            .groupby(["Invoice", "Description"])["Quantity"]
            .sum()
            .unstack(fill_value=0)
            .gt(0)           # convert quantities to boolean
        )

        logger.info("Transaction matrix shape: %d invoices × %d products", *basket.shape)
        self.basket = basket
        return basket

    # ── 2. RUN APRIORI ────────────────────────────────────────────────────────
    def run_apriori(self, min_support: float = 0.02) -> pd.DataFrame:
        """
        Find frequent itemsets using the Apriori algorithm.

        MIN_SUPPORT = 0.02:
            An item combination must appear in at least 2% of all
            baskets to be considered 'frequent'.

            Too low → thousands of trivial rules, slow computation
            Too high → miss valuable niche associations

            0.02 is a commonly used starting point for retail data.
            Adjust downward if fewer than 50 itemsets are found.
        """
        if not MLXTEND_AVAILABLE:
            logger.error("mlxtend not available. Skipping Apriori.")
            return pd.DataFrame()

        logger.info("─" * 60)
        logger.info("STEP 2: RUNNING APRIORI (min_support=%.3f)", min_support)
        logger.info("─" * 60)

        frequent_itemsets = apriori(
            self.basket,
            min_support=min_support,
            use_colnames=True,
            max_len=3,       # pairs + triplets only; quadruplets are rarely actionable
        )
        frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)

        logger.info("Frequent itemsets found: %d", len(frequent_itemsets))
        logger.info("  Length 1: %d  |  Length 2: %d  |  Length 3: %d",
                    (frequent_itemsets["length"] == 1).sum(),
                    (frequent_itemsets["length"] == 2).sum(),
                    (frequent_itemsets["length"] == 3).sum())

        if len(frequent_itemsets) == 0:
            logger.warning("No frequent itemsets found. Try lowering min_support.")
            return pd.DataFrame()

        self.frequent_itemsets = frequent_itemsets
        return frequent_itemsets

    # ── 3. GENERATE ASSOCIATION RULES ────────────────────────────────────────
    def generate_rules(self, min_confidence: float = 0.3) -> pd.DataFrame:
        """
        Derive association rules from frequent itemsets.

        MIN_CONFIDENCE = 0.3:
            A rule A → B must be correct at least 30% of the time.

        LIFT FILTER > 1.0:
            We only care about rules where products genuinely
            attract each other, not coincidental co-occurrence.
        """
        if not hasattr(self, "frequent_itemsets") or self.frequent_itemsets.empty:
            logger.warning("No frequent itemsets to generate rules from.")
            return pd.DataFrame()

        logger.info("─" * 60)
        logger.info("STEP 3: GENERATING ASSOCIATION RULES (min_confidence=%.2f)",
                    min_confidence)
        logger.info("─" * 60)

        rules = association_rules(
            self.frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )

        # Keep only rules where lift > 1 (actual association, not random co-occurrence)
        rules = rules[rules["lift"] > 1.0].copy()
        rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

        # Convert frozensets to readable strings for reporting
        rules["antecedents_str"] = rules["antecedents"].apply(
            lambda x: " + ".join(sorted(x))
        )
        rules["consequents_str"] = rules["consequents"].apply(
            lambda x: " + ".join(sorted(x))
        )

        logger.info("Association rules (lift > 1): %d", len(rules))
        if len(rules) > 0:
            logger.info("Top 5 rules by lift:")
            for _, row in rules.head(5).iterrows():
                logger.info(
                    "  [%.3f lift] %s → %s  (conf=%.2f, supp=%.3f)",
                    row["lift"], row["antecedents_str"],
                    row["consequents_str"], row["confidence"], row["support"]
                )

        self.rules = rules
        return rules

    # ── 4. PLOT SUPPORT vs CONFIDENCE ────────────────────────────────────────
    def plot_support_confidence(self) -> None:
        if self.rules is None or self.rules.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
        scatter = ax.scatter(
            self.rules["support"],
            self.rules["confidence"],
            c=self.rules["lift"],
            cmap="YlOrRd",
            alpha=0.7,
            s=40,
        )
        plt.colorbar(scatter, ax=ax, label="Lift")
        ax.set_xlabel("Support", fontsize=11)
        ax.set_ylabel("Confidence", fontsize=11)
        ax.set_title("Association Rules: Support vs Confidence\n(colour = Lift)",
                     fontsize=13, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "01_support_vs_confidence")

    # ── 5. TOP RULES BY LIFT ─────────────────────────────────────────────────
    def plot_top_rules_by_lift(self, n: int = 15) -> None:
        if self.rules is None or self.rules.empty:
            return

        top = self.rules.head(n).copy()
        top["Rule"] = top["antecedents_str"] + "  →  " + top["consequents_str"]
        # Truncate long labels
        top["Rule"] = top["Rule"].str[:65]

        fig, ax = plt.subplots(figsize=(11, 7), facecolor=BG_COLOR)
        ax.barh(top["Rule"][::-1], top["lift"][::-1], color="#1565C0", alpha=0.85)
        ax.axvline(1.0, color="#E53935", linestyle="--", linewidth=1.2,
                   label="Lift = 1 (no association)")
        ax.set_title(f"Top {n} Association Rules by Lift", fontsize=13, fontweight="bold")
        ax.set_xlabel("Lift")
        ax.set_ylabel("")
        ax.legend()
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "02_top_rules_by_lift")

    # ── 6. LIFT HEATMAP ───────────────────────────────────────────────────────
    def plot_lift_heatmap(self, n: int = 20) -> None:
        """
        Heatmap of lift between the most commonly co-occurring products.
        """
        if self.rules is None or self.rules.empty:
            return

        # Extract unique items from top rules
        top_rules = self.rules.head(50)
        items = set()
        for _, row in top_rules.iterrows():
            for item in row["antecedents"]:
                items.add(item[:30])
            for item in row["consequents"]:
                items.add(item[:30])
        items = sorted(list(items))[:n]

        matrix = pd.DataFrame(1.0, index=items, columns=items)
        for _, row in top_rules.iterrows():
            ants = [a[:30] for a in row["antecedents"] if a[:30] in items]
            cons = [c[:30] for c in row["consequents"] if c[:30] in items]
            for a in ants:
                for c in cons:
                    matrix.loc[a, c] = row["lift"]
                    matrix.loc[c, a] = row["lift"]

        fig, ax = plt.subplots(figsize=(12, 10), facecolor=BG_COLOR)
        import seaborn as sns
        sns.heatmap(matrix, annot=False, cmap="YlOrRd", linewidths=0.2,
                    linecolor="#EEEEEE", ax=ax, cbar_kws={"label": "Lift"})
        ax.set_title(f"Product Lift Heatmap (top {n} items)", fontsize=13, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=7)
        plt.yticks(fontsize=7)
        plt.tight_layout()
        _save(fig, "03_lift_heatmap")

    # ── 7. SAVE & REPORT ─────────────────────────────────────────────────────
    def save_and_report(self) -> None:
        if self.rules is None or self.rules.empty:
            logger.warning("No rules to save — check min_support / min_confidence settings.")
            return

        # Save full rules CSV
        out_path = REPORTS_DIR / "association_rules.csv"
        export_cols = ["antecedents_str", "consequents_str",
                       "support", "confidence", "lift", "leverage", "conviction"]
        save_cols = [c for c in export_cols if c in self.rules.columns]
        self.rules[save_cols].to_csv(out_path, index=False)
        logger.info("Association rules saved: %s  (%d rules)", out_path.name, len(self.rules))

        # Generate text report
        lines = [
            "=" * 70,
            "   MARKET BASKET ANALYSIS REPORT",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            "",
            f"  Total Rules Generated  : {len(self.rules):,}",
            f"  Unique Antecedents     : {self.rules['antecedents_str'].nunique():,}",
            f"  Avg Lift               : {self.rules['lift'].mean():.3f}",
            f"  Max Lift               : {self.rules['lift'].max():.3f}",
            "",
            "─" * 70,
            "  TOP 20 RULES BY LIFT",
            "─" * 70,
            f"  {'#':<3}  {'Antecedent':<32}  {'→ Consequent':<32}  "
            f"{'Lift':>6}  {'Conf':>6}  {'Supp':>7}",
            "─" * 70,
        ]
        for i, (_, row) in enumerate(self.rules.head(20).iterrows(), 1):
            ant = row["antecedents_str"][:30]
            con = row["consequents_str"][:30]
            lines.append(
                f"  {i:<3}  {ant:<32}  {con:<32}  "
                f"{row['lift']:>6.2f}  {row['confidence']:>6.2f}  {row['support']:>7.4f}"
            )

        lines += [
            "",
            "─" * 70,
            "  BUSINESS RECOMMENDATIONS",
            "─" * 70,
            "  1. Cross-sell: Recommend consequent products to buyers of antecedents.",
            "  2. Bundling: Package top pairs (lift > 3) as gift sets with a bundle price.",
            "  3. Email targeting: Send targeted emails recommending B to buyers of A.",
            "  4. Website: Implement 'Frequently bought together' widget using top rules.",
            "=" * 70,
        ]

        report_path = REPORTS_DIR / "market_basket_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("Market basket report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_analysis(self) -> pd.DataFrame:
        logger.info("=" * 60)
        logger.info("  MARKET BASKET ANALYSIS — START")
        logger.info("=" * 60)

        if not MLXTEND_AVAILABLE:
            logger.error("mlxtend is required. Run: pip install mlxtend")
            return pd.DataFrame()

        self.prepare_transactions()
        self.run_apriori(min_support=0.02)
        self.generate_rules(min_confidence=0.3)
        self.plot_support_confidence()
        self.plot_top_rules_by_lift()
        self.plot_lift_heatmap()
        self.save_and_report()

        logger.info("=" * 60)
        logger.info("  MARKET BASKET ANALYSIS — COMPLETE")
        logger.info("=" * 60)
        return self.rules if self.rules is not None else pd.DataFrame()


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> pd.DataFrame:
    if not CLEAN_DATA.exists():
        raise FileNotFoundError(f"Run data_cleaning.py first. Expected: {CLEAN_DATA}")
    df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
    analyzer = MarketBasketAnalyzer(df)
    return analyzer.run_analysis()


if __name__ == "__main__":
    main()
