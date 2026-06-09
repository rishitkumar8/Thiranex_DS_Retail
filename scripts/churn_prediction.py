"""
============================================================
PHASE 7 — CUSTOMER CHURN PREDICTION
Online Retail II Dataset
============================================================
PURPOSE:
    Build a machine learning model that predicts which customers
    are likely to churn (stop purchasing), so the business can
    intervene BEFORE the customer is lost.

CHURN DEFINITION:
    A customer is defined as CHURNED if they have NOT made a
    purchase in the final 90 days of the dataset observation period.

    WHY 90 DAYS?
        - The average inter-purchase interval for retail customers is
          30–60 days. 90 days of silence is a strong behavioural signal.
        - A customer who hasn't bought in 3 months is statistically
          unlikely to return without targeted re-engagement.
        - This threshold is common in subscription-adjacent e-commerce.

FEATURE ENGINEERING:
    We build customer-level features from transaction history:
    - Recency, Frequency, Monetary (from RFM)
    - Tenure (days as customer)
    - Average Order Value
    - Average Items per Order
    - Purchase Rate (frequency / tenure)
    - Country (UK vs international)

ML PIPELINE:
    1. Feature engineering
    2. Train / test split (80/20 stratified)
    3. Train three models: Logistic Regression, Decision Tree, Random Forest
    4. Evaluate all three with Accuracy, Precision, Recall, F1, AUC-ROC
    5. Save best model

BUSINESS VALUE:
    Each correctly identified at-risk customer who is won back
    represents retained CLV. If average CLV = £500 and the model
    saves even 10% of churners, the ROI on a personalised win-back
    campaign is typically 5–20×.

OUTPUTS:
    models/best_churn_model.pkl
    data/processed/churn_predictions.csv
    outputs/charts/churn/*.png
    outputs/reports/churn_report.txt
    logs/churn_prediction.log
============================================================
"""

import logging
import pickle
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
CLEAN_DATA  = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
PROC_DIR    = BASE_DIR / "data" / "processed"
MODELS_DIR  = BASE_DIR / "models"
CHARTS_DIR  = BASE_DIR / "outputs" / "charts" / "churn"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
LOGS_DIR    = BASE_DIR / "logs"

for _d in [MODELS_DIR, CHARTS_DIR, REPORTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "churn_prediction.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

BG_COLOR       = "#F8F9FA"
CHART_DPI      = 150
CHURN_DAYS     = 90
RANDOM_STATE   = 42


def _save(fig, name: str) -> None:
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    logger.info("Saved chart: %s", path.name)


# ─────────────────────────────────────────────────────────────────────────────
class ChurnPredictor:
    """
    End-to-end churn prediction ML pipeline.
    """

    def __init__(self, df: pd.DataFrame):
        self.df        = df
        self.features  = None
        self.X_train   = None
        self.X_test    = None
        self.y_train   = None
        self.y_test     = None
        self.models    = {}
        self.results   = {}
        self.best_model_name = None
        self.scaler    = StandardScaler()

    # ── 1. DEFINE CHURN LABEL ─────────────────────────────────────────────────
    def define_churn(self) -> pd.Series:
        """
        Label each customer as churned (1) or active (0).

        SPLIT POINT:
            We observe the customer's behaviour in the 'training window'
            (everything BEFORE the last 90 days) and label them based on
            whether they purchased in the final 90-day 'prediction window'.

            This simulates a real deployment scenario: "Given everything
            we know about this customer up to today, will they buy in
            the next 3 months?"
        """
        max_date    = self.df["InvoiceDate"].max()
        cutoff_date = max_date - pd.Timedelta(days=CHURN_DAYS)

        # Customers who purchased in the observation window (before cutoff)
        training_customers = self.df[self.df["InvoiceDate"] <= cutoff_date]["CustomerID"].unique()

        # Customers who also purchased in the prediction window (after cutoff)
        active_in_pred_window = self.df[self.df["InvoiceDate"] > cutoff_date]["CustomerID"].unique()

        # Map: churned = bought before cutoff but NOT after
        churn_labels = pd.Series(1, index=training_customers, name="Churned")
        churn_labels[churn_labels.index.isin(active_in_pred_window)] = 0

        churn_rate = churn_labels.mean() * 100
        logger.info("Churn definition: no purchase in final %d days", CHURN_DAYS)
        logger.info("Cutoff date: %s  |  Observation end: %s",
                    cutoff_date.date(), max_date.date())
        logger.info("Customers labelled: %d  |  Churn rate: %.1f%%",
                    len(churn_labels), churn_rate)

        return churn_labels

    # ── 2. ENGINEER FEATURES ─────────────────────────────────────────────────
    def engineer_features(self, churn_labels: pd.Series) -> pd.DataFrame:
        """
        Build a customer-level feature matrix using transaction history
        from BEFORE the churn cutoff (prevents data leakage).

        DATA LEAKAGE WARNING:
            We must compute features only from the training window.
            Using full-history recency for a customer who is labelled
            'churned' would cause the model to cheat — it would see
            the recency value AFTER the decision point.
        """
        max_date    = self.df["InvoiceDate"].max()
        cutoff_date = max_date - pd.Timedelta(days=CHURN_DAYS)

        # Use only pre-cutoff transactions for feature computation
        train_df = self.df[
            (self.df["InvoiceDate"] <= cutoff_date) &
            (self.df["CustomerID"].isin(churn_labels.index))
        ]

        reference_date = cutoff_date + pd.Timedelta(days=1)

        features = (
            train_df
            .groupby("CustomerID")
            .agg(
                Recency=("InvoiceDate",
                         lambda x: (reference_date - x.max()).days),
                Frequency=("Invoice",     "nunique"),
                Monetary=("TotalRevenue", "sum"),
                TotalItems=("Quantity",   "sum"),
                Tenure=("InvoiceDate",
                        lambda x: (x.max() - x.min()).days + 1),
                UniqueProducts=("StockCode", "nunique"),
                TotalOrders=("Invoice",   "nunique"),
                IsUK=("Country",
                      lambda x: int((x == "United Kingdom").any())),
            )
            .reset_index()
        )

        # Derived ratios
        features["AvgOrderValue"]   = (features["Monetary"] / features["Frequency"]).round(2)
        features["AvgItemsPerOrder"]= (features["TotalItems"] / features["Frequency"]).round(2)
        features["PurchaseRate"]    = (features["Frequency"] / features["Tenure"].clip(lower=1)).round(4)
        features["AvgUniqueProductsPerOrder"] = (
            features["UniqueProducts"] / features["Frequency"]
        ).round(2)

        # Clip extreme values at 99th percentile for ML stability
        for col in ["Monetary", "AvgOrderValue", "TotalItems", "Recency"]:
            cap = features[col].quantile(0.99)
            features[col] = features[col].clip(upper=cap)

        # Merge churn labels
        features["Churned"] = features["CustomerID"].map(churn_labels)
        features = features.dropna(subset=["Churned"])
        features["Churned"] = features["Churned"].astype(int)

        logger.info("Feature matrix: %d customers × %d features",
                    len(features), features.shape[1] - 2)  # -2 for CustomerID, Churned

        self.features = features
        return features

    # ── 3. PREPARE TRAIN / TEST SPLIT ────────────────────────────────────────
    def prepare_train_test(self) -> None:
        """
        Stratified 80/20 split preserving the churn class ratio.

        STRATIFIED SPLIT:
            Churn is typically a class-imbalanced problem (few churners
            vs many active customers). Stratification ensures both train
            and test sets have the same churn rate.
        """
        FEATURE_COLS = [
            "Recency", "Frequency", "Monetary",
            "Tenure", "AvgOrderValue", "AvgItemsPerOrder",
            "PurchaseRate", "UniqueProducts", "IsUK",
            "AvgUniqueProductsPerOrder",
        ]

        X = self.features[FEATURE_COLS].values
        y = self.features["Churned"].values

        self.feature_names = FEATURE_COLS

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        # Scale features (critical for Logistic Regression)
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled  = self.scaler.transform(self.X_test)

        logger.info("Train set: %d  |  Test set: %d", len(self.X_train), len(self.X_test))
        logger.info("Train churn rate: %.1f%%  |  Test churn rate: %.1f%%",
                    self.y_train.mean() * 100, self.y_test.mean() * 100)

    # ── 4. TRAIN MODELS ───────────────────────────────────────────────────────
    def train_models(self) -> None:
        """
        Train three classifiers and evaluate on the held-out test set.

        MODELS CHOSEN:
          Logistic Regression  — linear baseline, highly interpretable,
                                 requires feature scaling
          Decision Tree        — non-linear, fully interpretable via
                                 the tree structure, no scaling needed
          Random Forest        — ensemble of trees, typically best
                                 performance, feature importance available
        """
        logger.info("─" * 60)
        logger.info("STEP: TRAINING MODELS")
        logger.info("─" * 60)

        model_configs = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=20,
                random_state=RANDOM_STATE, class_weight="balanced"
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=10,
                random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
            ),
        }

        for name, model in model_configs.items():
            # Logistic Regression needs scaled data
            X_tr = self.X_train_scaled if "Logistic" in name else self.X_train
            X_te = self.X_test_scaled  if "Logistic" in name else self.X_test

            model.fit(X_tr, self.y_train)
            y_pred  = model.predict(X_te)
            y_proba = model.predict_proba(X_te)[:, 1]

            self.models[name] = model
            self.results[name] = {
                "accuracy"  : round(accuracy_score(self.y_test, y_pred), 4),
                "precision" : round(precision_score(self.y_test, y_pred, zero_division=0), 4),
                "recall"    : round(recall_score(self.y_test, y_pred, zero_division=0), 4),
                "f1"        : round(f1_score(self.y_test, y_pred, zero_division=0), 4),
                "roc_auc"   : round(roc_auc_score(self.y_test, y_proba), 4),
                "y_pred"    : y_pred,
                "y_proba"   : y_proba,
            }

            logger.info(
                "%-22s  Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f  AUC=%.4f",
                name,
                self.results[name]["accuracy"],
                self.results[name]["precision"],
                self.results[name]["recall"],
                self.results[name]["f1"],
                self.results[name]["roc_auc"],
            )

        # Determine best model by AUC-ROC
        self.best_model_name = max(self.results, key=lambda k: self.results[k]["roc_auc"])
        logger.info("Best model: %s (AUC=%.4f)",
                    self.best_model_name,
                    self.results[self.best_model_name]["roc_auc"])

    # ── 5. PLOT CONFUSION MATRICES ────────────────────────────────────────────
    def plot_confusion_matrices(self) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG_COLOR)
        for ax, (name, res) in zip(axes, self.results.items()):
            cm = confusion_matrix(self.y_test, res["y_pred"])
            disp = ConfusionMatrixDisplay(cm, display_labels=["Active", "Churned"])
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"{name}\nAUC={res['roc_auc']:.3f}",
                         fontsize=11, fontweight="bold")
        plt.suptitle("Confusion Matrices — All Models", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "01_confusion_matrices")

    # ── 6. PLOT ROC CURVES ────────────────────────────────────────────────────
    def plot_roc_curves(self) -> None:
        fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG_COLOR)
        colors = ["#1565C0", "#26A69A", "#E53935"]

        for (name, res), color in zip(self.results.items(), colors):
            X_te = (self.X_test_scaled if "Logistic" in name else self.X_test)
            model = self.models[name]
            RocCurveDisplay.from_predictions(
                self.y_test, res["y_proba"],
                name=f"{name} (AUC={res['roc_auc']:.3f})",
                ax=ax, color=color,
            )

        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.50)")
        ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "02_roc_curves")

    # ── 7. FEATURE IMPORTANCE ────────────────────────────────────────────────
    def plot_feature_importance(self) -> None:
        """
        Random Forest's mean impurity decrease gives the most robust
        feature importance estimate among our three models.

        INTERPRETATION:
            High importance = this feature strongly differentiates
            churners from non-churners.
        """
        rf_model = self.models.get("Random Forest")
        if rf_model is None:
            return

        importances = pd.Series(rf_model.feature_importances_,
                                index=self.feature_names).sort_values()

        fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG_COLOR)
        importances.plot(kind="barh", ax=ax, color="#1565C0", alpha=0.85)
        ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean Impurity Decrease")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "03_feature_importance")

        logger.info("Top 3 churn predictors: %s",
                    ", ".join(importances.sort_values(ascending=False).head(3).index.tolist()))

    # ── 8. MODEL METRICS COMPARISON ───────────────────────────────────────────
    def plot_metrics_comparison(self) -> None:
        metrics  = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        labels   = [m.capitalize().replace("_", " ") for m in metrics]
        n_models = len(self.results)
        x        = np.arange(len(metrics))
        width    = 0.25
        colors   = ["#1565C0", "#26A69A", "#E53935"]

        fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG_COLOR)
        for i, (name, res) in enumerate(self.results.items()):
            vals = [res[m] for m in metrics]
            bars = ax.bar(x + i * width, vals, width, label=name,
                          color=colors[i], alpha=0.85, edgecolor="white")

        ax.set_xticks(x + width)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.1)
        ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "04_model_metrics_comparison")

    # ── 9. SAVE MODEL & PREDICTIONS ──────────────────────────────────────────
    def save_model_and_predictions(self) -> None:
        # Save best model
        best_model = self.models[self.best_model_name]
        model_path = MODELS_DIR / "best_churn_model.pkl"
        with open(model_path, "wb") as fh:
            pickle.dump({"model": best_model, "scaler": self.scaler,
                         "feature_names": self.feature_names,
                         "model_name": self.best_model_name}, fh)
        logger.info("Best model saved: %s", model_path.name)

        # Save predictions
        res            = self.results[self.best_model_name]
        X_te           = (self.X_test_scaled
                          if "Logistic" in self.best_model_name
                          else self.X_test)
        test_customers = self.features.iloc[
            self.features.index[-len(self.y_test):]
        ]["CustomerID"].values if len(self.features) >= len(self.y_test) else np.arange(len(self.y_test))

        pred_df = pd.DataFrame({
            "y_true"      : self.y_test,
            "y_pred"      : res["y_pred"],
            "churn_proba" : res["y_proba"],
        })

        pred_path = PROC_DIR / "churn_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        logger.info("Churn predictions saved: %s", pred_path.name)

    # ── 10. GENERATE REPORT ───────────────────────────────────────────────────
    def generate_report(self) -> None:
        lines = [
            "=" * 65,
            "   CUSTOMER CHURN PREDICTION REPORT",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 65,
            "",
            f"  Churn Definition   : No purchase in final {CHURN_DAYS} days",
            f"  Total Customers    : {len(self.features):,}",
            f"  Churned            : {self.features['Churned'].sum():,}  "
            f"({self.features['Churned'].mean()*100:.1f}%)",
            f"  Active             : {(~self.features['Churned'].astype(bool)).sum():,}",
            f"  Train / Test Split : 80% / 20%",
            "",
            "─" * 65,
            f"  {'Model':<24} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}",
            "─" * 65,
        ]
        for name, res in self.results.items():
            marker = " ← BEST" if name == self.best_model_name else ""
            lines.append(
                f"  {name:<24} {res['accuracy']:>7.4f} {res['precision']:>7.4f} "
                f"{res['recall']:>7.4f} {res['f1']:>7.4f} {res['roc_auc']:>7.4f}{marker}"
            )

        lines += [
            "",
            "─" * 65,
            "  BUSINESS INTERPRETATION",
            "─" * 65,
            f"  Best Model         : {self.best_model_name}",
            f"  AUC-ROC            : {self.results[self.best_model_name]['roc_auc']:.4f}",
            "",
            "  AUC-ROC interpretation:",
            "    0.90–1.00 → Excellent  |  0.80–0.90 → Good",
            "    0.70–0.80 → Fair       |  0.60–0.70 → Poor",
            "",
            "  RECOMMENDED ACTIONS:",
            "  1. Export customers with churn_proba > 0.7 as the win-back target list.",
            "  2. For 'Cannot Lose Them' segment with high churn_proba: phone call.",
            "  3. For mid-tier customers: personalised email with 15–20% discount.",
            "  4. Retrain model monthly as purchasing patterns shift.",
            "=" * 65,
        ]

        report_path = REPORTS_DIR / "churn_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("Churn report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_pipeline(self) -> dict:
        logger.info("=" * 60)
        logger.info("  CHURN PREDICTION PIPELINE — START")
        logger.info("=" * 60)

        churn_labels = self.define_churn()
        self.engineer_features(churn_labels)
        self.prepare_train_test()
        self.train_models()
        self.plot_confusion_matrices()
        self.plot_roc_curves()
        self.plot_feature_importance()
        self.plot_metrics_comparison()
        self.save_model_and_predictions()
        self.generate_report()

        logger.info("=" * 60)
        logger.info("  CHURN PREDICTION PIPELINE — COMPLETE")
        logger.info("  Best model: %s  (AUC=%.4f)",
                    self.best_model_name,
                    self.results[self.best_model_name]["roc_auc"])
        logger.info("=" * 60)
        return self.results


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> dict:
    if not CLEAN_DATA.exists():
        raise FileNotFoundError(f"Run data_cleaning.py first. Expected: {CLEAN_DATA}")
    df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
    predictor = ChurnPredictor(df)
    return predictor.run_pipeline()


if __name__ == "__main__":
    main()
