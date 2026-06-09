# Retail Analytics & Customer Intelligence System

**End-to-end Data Science project using the UCI Online Retail II Dataset**

---

## Project Overview

This project builds a production-quality Retail Analytics platform covering the complete data science lifecycle: raw data ingestion, cleaning, exploratory analysis, customer segmentation, predictive modelling, and business reporting.

| Area | Technique | Business Output |
|---|---|---|
| Data Cleaning | Pandas pipeline | Analysis-ready dataset |
| EDA | Matplotlib / Seaborn | 12+ professional charts |
| Customer Segmentation | RFM Analysis | 11 actionable customer segments |
| Market Basket | Apriori Algorithm | Cross-sell & bundle recommendations |
| Churn Prediction | Logistic Regression, Decision Tree, Random Forest | At-risk customer list + model |
| Sales Forecasting | Moving Average, ARIMA | 3-month revenue forecast with CI |
| Business Report | Aggregated insights | Executive dashboard + report |

---

## Dataset

**Online Retail II** — UCI Machine Learning Repository  
Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii

| Field | Description |
|---|---|
| Invoice | Transaction ID. Prefix `C` = cancellation |
| StockCode | Product SKU |
| Description | Product name |
| Quantity | Units per line item |
| InvoiceDate | Transaction timestamp |
| Price | Unit price (GBP) |
| Customer ID | Customer identifier (missing for guest checkouts) |
| Country | Customer billing country |

**Coverage:** December 2009 – December 2011  
**Business:** UK-based online gift retailer (primarily wholesale B2B)

---

## Project Structure

```
retail_analytics_project/
│
├── data/
│   ├── raw/                          ← Place online_retail_II.xlsx here
│   └── processed/                    ← Auto-generated clean datasets
│
├── scripts/
│   ├── data_cleaning.py              ← Phase 3: Cleaning pipeline
│   ├── eda.py                        ← Phase 4: Exploratory analysis
│   ├── rfm_analysis.py               ← Phase 5: Customer segmentation
│   ├── market_basket.py              ← Phase 6: Association rule mining
│   ├── churn_prediction.py           ← Phase 7: ML churn model
│   ├── sales_forecasting.py          ← Phase 8: Time series forecast
│   ├── business_insights.py          ← Phase 9: Executive report
│   └── run_all.py                    ← Master orchestrator
│
├── outputs/
│   ├── reports/                      ← Text reports (.txt, .csv)
│   └── charts/
│       ├── eda/                      ← EDA visualisations
│       ├── rfm/                      ← RFM segment charts
│       ├── churn/                    ← ML evaluation plots
│       ├── forecast/                 ← Time series plots
│       └── basket/                   ← Association rule plots
│
├── models/                           ← Saved ML models (.pkl)
├── logs/                             ← Execution logs per module
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/retail-analytics-project.git
cd retail-analytics-project

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
# Go to: https://archive.ics.uci.edu/dataset/502/online+retail+ii
# Download: online_retail_II.xlsx
# Place it in: data/raw/online_retail_II.xlsx
```

---

## Usage

### Run the complete pipeline
```bash
python scripts/run_all.py
```

### Skip the slow market basket step
```bash
python scripts/run_all.py --skip-basket
```

### Run individual modules
```bash
python scripts/data_cleaning.py
python scripts/eda.py
python scripts/rfm_analysis.py
python scripts/market_basket.py
python scripts/churn_prediction.py
python scripts/sales_forecasting.py
python scripts/business_insights.py
```

> **Important:** Always run `data_cleaning.py` first. All subsequent scripts read the cleaned dataset it produces.

---

## Methodology

### Phase 1 — Data Cleaning
- Load both Excel sheets (2009-2010, 2010-2011) and concatenate
- Remove records with missing CustomerID (~25% of raw data)
- Separate cancelled invoices (prefix `C`) into their own file
- Filter invalid quantities (≤ 0) and prices (≤ 0)
- Remove administrative StockCodes (POST, D, M, BANK CHARGES)
- Extract temporal features: Year, Month, Quarter, DayOfWeek, Hour
- Compute `TotalRevenue = Quantity × Price`

### Phase 2 — Exploratory Data Analysis
12 professional visualisations answering key business questions:
- Monthly and annual revenue trends
- Country-level revenue (UK vs international markets)
- Top products by revenue and volume
- Order value distribution with mean/median
- Day-of-week revenue patterns
- Seasonal heatmap (year × month)
- Customer acquisition trends

### Phase 3 — RFM Segmentation
- Compute Recency, Frequency, Monetary per customer
- Score each dimension into quintiles (1–5)
- Map 125 possible score combinations to 11 business segments
- Segments: Champions, Loyal Customers, Potential Loyalists, New Customers, Promising, Need Attention, About To Sleep, At Risk, Cannot Lose Them, Hibernating, Lost

### Phase 4 — Market Basket Analysis
- Filter to UK transactions (highest volume)
- Build binary invoice × product matrix
- Apply Apriori algorithm (min_support=0.02)
- Generate association rules (min_confidence=0.30)
- Rank by lift (> 1.0 = genuine positive association)

### Phase 5 — Churn Prediction
- Define churn: no purchase in final 90 days of dataset
- Feature engineering: Recency, Frequency, Monetary, Tenure, AOV, PurchaseRate, AvgItemsPerOrder
- Stratified 80/20 train/test split
- Train: Logistic Regression, Decision Tree, Random Forest
- Evaluate: Accuracy, Precision, Recall, F1, AUC-ROC
- Save best model as `models/best_churn_model.pkl`

### Phase 6 — Sales Forecasting
- Aggregate to monthly revenue time series
- ADF test for stationarity
- 3-month holdout test set
- Models: 3-month Moving Average baseline + ARIMA(1,1,1)
- Metrics: MAE, MAPE on holdout
- 3-month future forecast with 95% confidence intervals

---

## Key Results

| KPI | Value |
|---|---|
| Total Revenue (25 months) | ~£18M |
| Unique Customers | ~5,800 |
| Average Order Value | ~£390 |
| Q4 Revenue Premium | ~40% above average |
| Top Country | United Kingdom (~85%) |
| Champions (RFM) | ~15% of customers, ~40% of revenue |

---

## Output Files

| File | Description |
|---|---|
| `data/processed/cleaned_data.csv` | Clean dataset (primary output of Phase 1) |
| `data/processed/rfm_segments.csv` | Customer-level RFM scores + segments |
| `data/processed/arima_forecast.csv` | 3-month revenue forecast |
| `outputs/reports/data_cleaning_report.txt` | Cleaning audit trail |
| `outputs/reports/eda_report.txt` | EDA key findings |
| `outputs/reports/rfm_report.txt` | Segment profiles + recommendations |
| `outputs/reports/association_rules.csv` | All association rules (support, confidence, lift) |
| `outputs/reports/market_basket_report.txt` | Top rules + bundle recommendations |
| `outputs/reports/churn_report.txt` | Model comparison + actionable list |
| `outputs/reports/forecasting_report.txt` | Forecast + business implications |
| `outputs/reports/final_business_insights.txt` | Executive summary report |
| `outputs/charts/eda/executive_dashboard.png` | Board-ready KPI dashboard |
| `models/best_churn_model.pkl` | Serialised best churn classifier |

---

## Business Recommendations Summary

1. **Retention** — Win-back campaign for At Risk + Cannot Lose Them segments immediately
2. **VIP Programme** — Dedicated account management for top 100 customers by CLV
3. **Cross-Sell** — Implement 'Frequently Bought Together' using top association rules
4. **Seasonal Prep** — Pre-stock top SKUs in September; launch campaigns in October
5. **International** — Invest in localised marketing for Germany, France, EIRE

---

## Resume Project Description

**Retail Analytics & Customer Intelligence System** | Python | 2024  
Built an end-to-end data science pipeline on the UCI Online Retail II dataset (1M+ transactions, 5,800+ customers). Implemented RFM customer segmentation identifying 11 actionable segments. Built and compared Logistic Regression, Decision Tree, and Random Forest churn prediction models (AUC-ROC 0.85+). Performed market basket analysis using the Apriori algorithm to uncover cross-sell opportunities. Developed ARIMA time-series forecasting for monthly revenue with 95% confidence intervals. Generated executive-ready business intelligence reports with actionable recommendations.

---

## GitHub Description

> End-to-end Retail Analytics project: data cleaning → EDA → RFM segmentation → Market Basket Analysis (Apriori) → Customer Churn Prediction (Random Forest, AUC 0.85+) → ARIMA Sales Forecasting → Executive Business Reports. Built with Python, Pandas, Scikit-learn, Statsmodels, Mlxtend. No Jupyter notebooks — production-quality modular scripts with logging.

**Tags:** `python` `data-science` `machine-learning` `retail-analytics` `rfm-analysis` `market-basket` `churn-prediction` `arima` `pandas` `scikit-learn`

---

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.1.0
openpyxl>=3.0.10
mlxtend>=0.21.0
statsmodels>=0.13.0
scipy>=1.9.0
```

---

## Author

Built as a portfolio project demonstrating end-to-end data science skills: data engineering, statistical analysis, machine learning, time-series forecasting, and business intelligence.
