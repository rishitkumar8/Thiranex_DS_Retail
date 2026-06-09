"""
============================================================
PHASE 8 — SALES FORECASTING
Online Retail II Dataset
============================================================
PURPOSE:
    Build time-series models to forecast monthly revenue for
    the next 3–6 months, enabling proactive business planning.

WHY FORECASTING MATTERS:
    - Inventory management: avoid stockouts and overstock
    - Staffing: scale warehouse/support teams in advance
    - Finance: set realistic revenue targets and cash flow plans
    - Marketing: pre-schedule campaigns before seasonal peaks

MODELS IMPLEMENTED:
    1. Moving Average (3-month rolling)
       - Simplest baseline; smooths short-term noise
       - No parameters to tune
       - Useful for communicating trends to non-technical audiences

    2. ARIMA (AutoRegressive Integrated Moving Average)
       - Captures trend, autocorrelation, and MA error correction
       - Standard production forecasting model for stationary series
       - p=1, d=1, q=1 is the typical starting point for retail

TIME SERIES CONCEPTS:
    Trend        : Long-run upward or downward direction
    Seasonality  : Repeating patterns (e.g., Christmas spike every Nov/Dec)
    Autocorrelation: Today's revenue correlates with last month's
    Stationarity : Mean/variance constant over time (required for ARIMA)

OUTPUTS:
    outputs/charts/forecast/*.png
    outputs/reports/forecasting_report.txt
    data/processed/monthly_revenue.csv
    data/processed/arima_forecast.csv
    logs/sales_forecasting.log
============================================================
"""

import logging
import warnings
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("WARNING: statsmodels not installed. Install with: pip install statsmodels")


# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
CLEAN_DATA  = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
PROC_DIR    = BASE_DIR / "data" / "processed"
CHARTS_DIR  = BASE_DIR / "outputs" / "charts" / "forecast"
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
        logging.FileHandler(LOGS_DIR / "sales_forecasting.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

BG_COLOR  = "#F8F9FA"
CHART_DPI = 150
ACCENT    = "#1565C0"
SECONDARY = "#E53935"


def _save(fig, name: str) -> None:
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    logger.info("Saved chart: %s", path.name)


def _fmt_gbp(x, _):
    if abs(x) >= 1_000_000:
        return f"£{x/1_000_000:.1f}M"
    return f"£{x/1_000:.0f}K"


# ─────────────────────────────────────────────────────────────────────────────
class SalesForecaster:
    """
    Monthly revenue forecasting pipeline.

    Workflow:
      1. Aggregate to monthly series
      2. Stationarity check (ADF test)
      3. Moving average forecast
      4. ARIMA forecast
      5. Visualise actuals + both forecasts
      6. Performance metrics on holdout set
    """

    def __init__(self, df: pd.DataFrame):
        self.df             = df
        self.monthly_series = None
        self.train_series   = None
        self.test_series    = None
        self.arima_result   = None

    # ── 1. BUILD MONTHLY TIME SERIES ─────────────────────────────────────────
    def build_monthly_series(self) -> pd.Series:
        """
        Aggregate transaction-level data to monthly revenue totals.

        WHY MONTHLY?
            Daily data is extremely noisy in retail (weekends differ
            from weekdays, payday effects, etc.). Monthly aggregation
            smooths this noise while preserving seasonal patterns.
        """
        logger.info("─" * 60)
        logger.info("STEP 1: BUILDING MONTHLY REVENUE SERIES")
        logger.info("─" * 60)

        monthly = (
            self.df
            .set_index("InvoiceDate")
            .resample("MS")["TotalRevenue"]   # MS = Month Start
            .sum()
        )

        # Drop first and last month if they are partial (< 15 days of data)
        monthly_counts = (
            self.df
            .set_index("InvoiceDate")
            .resample("MS")["Invoice"]
            .nunique()
        )
        full_months = monthly_counts[monthly_counts >= 3].index
        monthly     = monthly[monthly.index.isin(full_months)]

        logger.info("Monthly series: %d months  (%s to %s)",
                    len(monthly),
                    monthly.index.min().strftime("%Y-%m"),
                    monthly.index.max().strftime("%Y-%m"))
        logger.info("Revenue range: £%,.0f  –  £%,.0f  (mean: £%,.0f)",
                    monthly.min(), monthly.max(), monthly.mean())

        # Save series
        monthly_df = monthly.reset_index()
        monthly_df.columns = ["Month", "Revenue"]
        monthly_df.to_csv(PROC_DIR / "monthly_revenue.csv", index=False)

        self.monthly_series = monthly
        return monthly

    # ── 2. STATIONARITY CHECK ────────────────────────────────────────────────
    def check_stationarity(self, series: pd.Series) -> dict:
        """
        Augmented Dickey-Fuller test for stationarity.

        ARIMA REQUIREMENT:
            ARIMA(p,d,q) requires the series to be stationary
            (constant mean and variance). The 'd' parameter handles
            differencing: d=1 removes a linear trend; d=2 removes
            a quadratic trend.

        INTERPRETATION:
            p-value < 0.05 → series is stationary (reject unit root)
            p-value > 0.05 → series is NOT stationary → need differencing
        """
        if not STATSMODELS_AVAILABLE:
            return {}

        result = adfuller(series.dropna())
        adf_stat = result[0]
        p_value  = result[1]

        logger.info("Stationarity test (ADF):")
        logger.info("  ADF Statistic : %.4f", adf_stat)
        logger.info("  p-value       : %.4f", p_value)
        logger.info("  Stationary    : %s", "YES" if p_value < 0.05 else "NO")

        if p_value >= 0.05:
            logger.info("  → Differencing (d=1) will be applied in ARIMA")

        return {"adf_stat": adf_stat, "p_value": p_value,
                "stationary": p_value < 0.05}

    # ── 3. TRAIN / TEST SPLIT ────────────────────────────────────────────────
    def split_series(self, test_months: int = 3) -> None:
        """
        Hold out the last N months as a test set.

        TIME SERIES GOLDEN RULE:
            Never randomly shuffle time series data. Train on the past,
            test on the future. Random splitting causes data leakage
            (future information bleeds into training).
        """
        self.train_series = self.monthly_series.iloc[:-test_months]
        self.test_series  = self.monthly_series.iloc[-test_months:]
        logger.info("Train: %d months  |  Test (holdout): %d months",
                    len(self.train_series), len(self.test_series))

    # ── 4. MOVING AVERAGE ────────────────────────────────────────────────────
    def moving_average_forecast(self, window: int = 3) -> pd.Series:
        """
        Rolling mean over `window` months as a naive forecast.

        USE CASE:
            Moving average is used as a benchmark. If ARIMA cannot
            beat the moving average, the series is likely dominated
            by noise and complex modelling adds no value.

        FORECAST:
            We extend the MA by simply using the last MA value for
            all future periods (a 'flat' forecast beyond the window).
        """
        logger.info("─" * 60)
        logger.info("STEP: MOVING AVERAGE FORECAST (window=%d)", window)
        logger.info("─" * 60)

        rolling_ma = self.monthly_series.rolling(window=window, center=False).mean()

        # Forecast = flat extension of last known MA value
        last_ma_value = rolling_ma.iloc[-len(self.test_series) - 1: -len(self.test_series)].values[0]
        ma_forecast   = pd.Series(
            [last_ma_value] * len(self.test_series),
            index=self.test_series.index
        )

        mae = np.mean(np.abs(self.test_series.values - ma_forecast.values))
        mape = np.mean(np.abs(
            (self.test_series.values - ma_forecast.values) / self.test_series.values
        )) * 100

        logger.info("Moving Average — MAE: £%,.0f  |  MAPE: %.1f%%", mae, mape)

        self.rolling_ma   = rolling_ma
        self.ma_forecast  = ma_forecast
        self.ma_metrics   = {"MAE": mae, "MAPE": mape}
        return ma_forecast

    # ── 5. ARIMA FORECAST ────────────────────────────────────────────────────
    def arima_forecast(self,
                       p: int = 1, d: int = 1, q: int = 1,
                       forecast_steps: int = 3) -> pd.Series:
        """
        Fit ARIMA(p,d,q) on the training set and forecast.

        PARAMETER SELECTION:
            p=1 : One lag of autocorrelation (yesterday's revenue
                  influences today's)
            d=1 : One level of differencing (removes linear trend)
            q=1 : One lag of moving average error correction

            In production, use auto_arima (pmdarima library) or
            grid search over AIC to select optimal parameters.

        FORECAST INTERVAL:
            We generate both point forecasts and 95% confidence
            intervals to communicate uncertainty to management.
        """
        if not STATSMODELS_AVAILABLE:
            logger.warning("statsmodels not available — skipping ARIMA.")
            return pd.Series(dtype=float)

        logger.info("─" * 60)
        logger.info("STEP: ARIMA(%d,%d,%d) FORECAST", p, d, q)
        logger.info("─" * 60)

        try:
            model = ARIMA(self.train_series, order=(p, d, q))
            fitted = model.fit()

            logger.info("ARIMA fit complete:")
            logger.info("  AIC: %.2f  |  BIC: %.2f", fitted.aic, fitted.bic)

            # In-sample fit on test period
            arima_test_forecast = fitted.forecast(steps=len(self.test_series))
            arima_test_forecast.index = self.test_series.index

            mae  = np.mean(np.abs(self.test_series.values - arima_test_forecast.values))
            mape = np.mean(np.abs(
                (self.test_series.values - arima_test_forecast.values)
                / self.test_series.values
            )) * 100

            logger.info("ARIMA — MAE: £%,.0f  |  MAPE: %.1f%%", mae, mape)

            # Now retrain on FULL series for future forecast
            model_full = ARIMA(self.monthly_series, order=(p, d, q))
            fitted_full = model_full.fit()

            forecast_obj    = fitted_full.get_forecast(steps=forecast_steps)
            future_forecast = forecast_obj.predicted_mean
            future_ci       = forecast_obj.conf_int(alpha=0.05)

            # Build future date index
            last_date    = self.monthly_series.index[-1]
            future_index = pd.date_range(
                start=last_date + pd.offsets.MonthBegin(1),
                periods=forecast_steps,
                freq="MS",
            )
            future_forecast.index = future_index
            future_ci.index       = future_index

            logger.info("Future forecast (%d months):", forecast_steps)
            for dt, val in future_forecast.items():
                logger.info("  %s : £%,.0f", dt.strftime("%Y-%m"), val)

            self.arima_result       = fitted_full
            self.arima_test_pred    = arima_test_forecast
            self.arima_future       = future_forecast
            self.arima_ci           = future_ci
            self.arima_metrics      = {"MAE": mae, "MAPE": mape,
                                       "AIC": fitted.aic, "BIC": fitted.bic}
            return future_forecast

        except Exception as e:
            logger.error("ARIMA fitting failed: %s", e)
            return pd.Series(dtype=float)

    # ── 6. PLOT ACF / PACF ───────────────────────────────────────────────────
    def plot_acf_pacf(self) -> None:
        """
        ACF and PACF plots help determine ARIMA(p,d,q) parameters.

        ACF  → determines q (MA order): cut-off at lag q
        PACF → determines p (AR order): cut-off at lag p
        """
        if not STATSMODELS_AVAILABLE:
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), facecolor=BG_COLOR)

        diff_series = self.monthly_series.diff().dropna()

        try:
            plot_acf(diff_series,  ax=ax1, lags=min(20, len(diff_series) // 2 - 1),
                     title="Autocorrelation Function (ACF) — 1st Difference")
            plot_pacf(diff_series, ax=ax2, lags=min(20, len(diff_series) // 2 - 1),
                      title="Partial Autocorrelation Function (PACF) — 1st Difference",
                      method="ywm")
        except Exception as e:
            logger.warning("ACF/PACF plot failed: %s", e)
            plt.close(fig)
            return

        for ax in [ax1, ax2]:
            ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "01_acf_pacf")

    # ── 7. PLOT FORECAST ─────────────────────────────────────────────────────
    def plot_forecast(self) -> None:
        fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG_COLOR)

        # Historical actuals
        ax.plot(self.monthly_series.index, self.monthly_series.values,
                color=ACCENT, linewidth=2, marker="o", markersize=4,
                label="Actual Revenue")

        # Rolling Moving Average
        if hasattr(self, "rolling_ma"):
            ax.plot(self.rolling_ma.index, self.rolling_ma.values,
                    color="#FF8F00", linewidth=1.5, linestyle="--",
                    label="3-Month Moving Average")

        # ARIMA future forecast
        if hasattr(self, "arima_future") and not self.arima_future.empty:
            ax.plot(self.arima_future.index, self.arima_future.values,
                    color=SECONDARY, linewidth=2.5, linestyle="--",
                    marker="^", markersize=6, label="ARIMA Forecast")
            if hasattr(self, "arima_ci"):
                ax.fill_between(
                    self.arima_ci.index,
                    self.arima_ci.iloc[:, 0],
                    self.arima_ci.iloc[:, 1],
                    alpha=0.15, color=SECONDARY, label="95% Confidence Interval"
                )

        # Divider between known and forecast
        ax.axvline(self.monthly_series.index[-1], color="#757575",
                   linestyle=":", linewidth=1.2, label="Forecast Start")

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))
        ax.set_title("Monthly Revenue — Historical + ARIMA Forecast",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue (£)")
        ax.legend(fontsize=9)
        ax.grid(linestyle="--", alpha=0.4)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        _save(fig, "02_revenue_forecast")

    # ── 8. PLOT DECOMPOSITION ────────────────────────────────────────────────
    def plot_trend_decomposition(self) -> None:
        """
        Simple trend + residual decomposition using a centred moving average.
        Shows clearly that there is an upward trend and seasonal component.
        """
        if len(self.monthly_series) < 12:
            return

        trend     = self.monthly_series.rolling(window=12, center=True).mean()
        detrended = self.monthly_series - trend
        residual  = detrended - detrended.rolling(window=3, center=True).mean()

        fig, axes = plt.subplots(3, 1, figsize=(12, 9), facecolor=BG_COLOR,
                                  sharex=True)
        fig.suptitle("Revenue Decomposition: Trend + Seasonal + Residual",
                     fontsize=13, fontweight="bold")

        axes[0].plot(self.monthly_series, color=ACCENT, linewidth=1.8)
        axes[0].plot(trend, color=SECONDARY, linewidth=2, linestyle="--")
        axes[0].set_title("Observed + Trend (red dashed)")
        axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))

        axes[1].plot(detrended, color="#26A69A", linewidth=1.5)
        axes[1].axhline(0, color="#757575", linewidth=0.8, linestyle="--")
        axes[1].set_title("Seasonal Component (Detrended)")
        axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))

        axes[2].plot(residual.dropna(), color="#FF7043", linewidth=1.2)
        axes[2].axhline(0, color="#757575", linewidth=0.8, linestyle="--")
        axes[2].set_title("Residuals")
        axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_gbp))

        for ax in axes:
            ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        _save(fig, "03_trend_decomposition")

    # ── 9. SAVE & REPORT ─────────────────────────────────────────────────────
    def save_and_report(self) -> None:
        # Save forecast
        if hasattr(self, "arima_future") and not self.arima_future.empty:
            forecast_df = pd.DataFrame({
                "Month"   : self.arima_future.index.strftime("%Y-%m"),
                "Forecast": self.arima_future.values.round(2),
                "Lower_CI": self.arima_ci.iloc[:, 0].values.round(2),
                "Upper_CI": self.arima_ci.iloc[:, 1].values.round(2),
            })
            forecast_df.to_csv(PROC_DIR / "arima_forecast.csv", index=False)
            logger.info("ARIMA forecast saved.")

        lines = [
            "=" * 60,
            "   SALES FORECASTING REPORT",
            f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            "",
            f"  Historical data: {len(self.monthly_series)} months",
            f"  Total revenue observed: £{self.monthly_series.sum():,.0f}",
            f"  Average monthly revenue: £{self.monthly_series.mean():,.0f}",
            f"  Peak month: {self.monthly_series.idxmax().strftime('%Y-%m')} "
            f"(£{self.monthly_series.max():,.0f})",
            "",
            "─" * 60,
            "  MODEL PERFORMANCE ON HOLDOUT SET",
            "─" * 60,
        ]

        if hasattr(self, "ma_metrics"):
            lines.append(
                f"  Moving Average  — MAE: £{self.ma_metrics['MAE']:>10,.0f}  "
                f"MAPE: {self.ma_metrics['MAPE']:.1f}%"
            )
        if hasattr(self, "arima_metrics"):
            lines.append(
                f"  ARIMA(1,1,1)    — MAE: £{self.arima_metrics['MAE']:>10,.0f}  "
                f"MAPE: {self.arima_metrics['MAPE']:.1f}%  "
                f"AIC: {self.arima_metrics['AIC']:.1f}"
            )

        if hasattr(self, "arima_future") and not self.arima_future.empty:
            lines += ["", "─" * 60, "  FUTURE FORECAST (ARIMA)", "─" * 60]
            for dt, val in self.arima_future.items():
                lo = self.arima_ci.iloc[
                    list(self.arima_future.index).index(dt), 0
                ]
                hi = self.arima_ci.iloc[
                    list(self.arima_future.index).index(dt), 1
                ]
                lines.append(
                    f"  {dt.strftime('%Y-%m')}  :  £{val:>10,.0f}  "
                    f"[£{lo:,.0f} – £{hi:,.0f}]  (95% CI)"
                )

        lines += [
            "",
            "─" * 60,
            "  BUSINESS IMPLICATIONS",
            "─" * 60,
            "  • Q4 spike expected — pre-order inventory in September.",
            "  • Wide CI intervals reflect genuine demand uncertainty.",
            "  • Retrain monthly as new data arrives.",
            "  • Combine with promotional calendar for refined forecasts.",
            "=" * 60,
        ]

        report_path = REPORTS_DIR / "forecasting_report.txt"
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        logger.info("Forecasting report saved: %s", report_path.name)

    # ── MASTER METHOD ────────────────────────────────────────────────────────
    def run_analysis(self) -> None:
        logger.info("=" * 60)
        logger.info("  SALES FORECASTING — START")
        logger.info("=" * 60)

        self.build_monthly_series()
        self.check_stationarity(self.monthly_series)
        self.split_series(test_months=3)
        self.moving_average_forecast(window=3)

        if STATSMODELS_AVAILABLE:
            self.arima_forecast(p=1, d=1, q=1, forecast_steps=3)
            self.plot_acf_pacf()
        else:
            logger.warning("statsmodels not available — ARIMA skipped.")

        self.plot_forecast()
        self.plot_trend_decomposition()
        self.save_and_report()

        logger.info("=" * 60)
        logger.info("  SALES FORECASTING — COMPLETE")
        logger.info("=" * 60)


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main() -> None:
    if not CLEAN_DATA.exists():
        raise FileNotFoundError(f"Run data_cleaning.py first. Expected: {CLEAN_DATA}")
    df = pd.read_csv(CLEAN_DATA, parse_dates=["InvoiceDate"])
    forecaster = SalesForecaster(df)
    forecaster.run_analysis()


if __name__ == "__main__":
    main()
