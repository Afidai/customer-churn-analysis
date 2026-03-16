# 📉 Customer Churn Analysis

**Tools:** Python · Pandas · Matplotlib · Seaborn  
**Dataset:** 5,000 customer records with plan, usage, support, and payment data  
**Author:** Ayan Fidai

---

## 🎯 Project Objective

Identify which customers are most likely to churn, understand the key drivers, and define high-risk segments that a retention team can act on — using exploratory data analysis and feature engineering in Python.

---

## 🔍 Key Findings

| Finding | Detail |
|---|---|
| **Overall churn rate** | 44.9% of the customer base |
| **Highest-risk tenure group** | New customers (0–6 months) churn at **66.3%** — 1.5× the average |
| **Top churn driver** | `support_tickets` has the strongest correlation with churn (r = 0.60) |
| **High-risk segment** | Customers with tenure ≤6 months + 2+ tickets + <10 logins/month churn at **94.3%** |
| **Login activity** | Low-engagement customers (`monthly_logins` < 10) churn significantly more — negative correlation (r = -0.29) |

---

## 📁 Project Structure

```
customer-churn-analysis/
├── data/
│   └── customer_data.csv         # 5,000 row dataset
├── outputs/
│   ├── churn_by_plan.csv
│   ├── churn_by_tenure_band.csv
│   ├── churn_by_payment_method.csv
│   ├── high_risk_customers.csv   # 122 customers flagged for retention
│   ├── churn_correlations.csv
│   └── churn_analysis_charts.png # Visual summary (4 charts)
├── docs/
│   └── recommendations.md        # Business recommendations
├── churn_analysis.py             # Main analysis script
└── README.md
```

---

## 🚀 How to Run

**Requirements:** Python 3.8+, pandas, matplotlib, seaborn

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/customer-churn-analysis.git
cd customer-churn-analysis

# 2. Install dependencies
pip install pandas matplotlib seaborn

# 3. Run analysis
python churn_analysis.py
```

---

## 📊 Output Charts

The script generates a 4-panel visual summary saved to `outputs/churn_analysis_charts.png`:

1. **Churn Rate by Plan** — bar chart with overall average reference line
2. **Churn Rate by Tenure Band** — new customers vs. established customers
3. **Feature Correlation Heatmap** — which variables drive churn most
4. **Login Activity Distribution** — churned vs. retained customers overlaid

---

## 🐍 Python Techniques Used

- **Pandas** — `read_csv`, `groupby`, `agg`, `cut` (binning), `corr`, `clip`, `merge`
- **Feature engineering** — tenure bands, ticket rate, login rate normalisation
- **Segmentation** — multi-condition boolean filtering to isolate high-risk cohort
- **Matplotlib & Seaborn** — multi-panel figures, heatmap, overlaid histograms, bar labels
- **`pd.cut()`** — continuous-to-categorical bucketing for tenure analysis

---

## 💡 Business Recommendations

See `docs/recommendations.md` for the full strategic recommendations derived from this analysis.

**TL;DR:**
1. Trigger an onboarding engagement campaign for customers in months 1–6
2. Flag any customer raising 2+ support tickets within 6 months for proactive outreach
3. Monitor weekly login frequency as an early warning churn signal
