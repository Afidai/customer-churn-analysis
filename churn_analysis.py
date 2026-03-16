"""
Customer Churn Analysis
─────────────────────────────────────────────────────────────
Analyses a 5,000-row customer dataset to identify churn
drivers and high-risk segments using Python and Pandas.

Author : Ayan Fidai
Tools  : Python 3.x, Pandas, Matplotlib, Seaborn
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ── Setup ─────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 120})

print("=" * 60)
print("  Customer Churn Analysis — Ayan Fidai")
print("=" * 60)


# ── 1. LOAD & CLEAN ───────────────────────────────────────────────────────────
print("\n[1] Loading & cleaning data...")
df = pd.read_csv(DATA_DIR / "customer_data.csv")
print(f"    Shape  : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"    Nulls  : {df.isnull().sum().sum()}")

# standardise column types
df["churn"] = df["churn"].astype(int)
df["tenure_band"] = pd.cut(
    df["tenure_months"],
    bins=[0, 6, 12, 24, 60],
    labels=["0–6 mo", "7–12 mo", "13–24 mo", "25+ mo"]
)

overall_churn = df["churn"].mean() * 100
print(f"    Overall churn rate: {overall_churn:.1f}%")


# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────
print("\n[2] Engineering features...")
df["spend_per_month"] = df["monthly_charges"]
df["ticket_rate"]     = df["support_tickets"] / df["tenure_months"].clip(lower=1)
df["login_rate"]      = df["monthly_logins"]  / 30  # normalised to 0-1 scale


# ── 3. CHURN BY SEGMENT ───────────────────────────────────────────────────────
print("\n[3] Segment analysis...")

segments = {
    "plan"          : "Plan",
    "tenure_band"   : "Tenure Band",
    "payment_method": "Payment Method",
}

summary_tables = {}
for col, label in segments.items():
    tbl = (df.groupby(col)["churn"]
             .agg(customers="count", churned="sum")
             .assign(churn_rate=lambda x: (x["churned"]/x["customers"]*100).round(1))
             .sort_values("churn_rate", ascending=False))
    summary_tables[col] = tbl
    print(f"\n  Churn by {label}:")
    print(tbl.to_string())
    tbl.to_csv(OUTPUT_DIR / f"churn_by_{col}.csv")


# ── 4. HIGH-RISK SEGMENT DEFINITION ──────────────────────────────────────────
print("\n[4] Identifying high-risk segments...")

high_risk = df[
    (df["tenure_months"] <= 6) &
    (df["support_tickets"] >= 2) &
    (df["monthly_logins"] < 10)
].copy()

hr_churn = high_risk["churn"].mean() * 100
hr_size  = len(high_risk)
print(f"    High-risk segment: {hr_size:,} customers ({hr_size/len(df)*100:.1f}% of base)")
print(f"    Churn rate in segment: {hr_churn:.1f}%  (vs {overall_churn:.1f}% overall)")

high_risk.to_csv(OUTPUT_DIR / "high_risk_customers.csv", index=False)


# ── 5. CORRELATION ANALYSIS ───────────────────────────────────────────────────
print("\n[5] Computing churn correlations...")
num_cols = ["age","tenure_months","monthly_charges","support_calls",
            "monthly_logins","support_tickets","late_payments","churn"]
corr = df[num_cols].corr()["churn"].drop("churn").sort_values()
print(corr.round(3).to_string())
corr.to_csv(OUTPUT_DIR / "churn_correlations.csv", header=["correlation"])


# ── 6. VISUALISATIONS ────────────────────────────────────────────────────────
print("\n[6] Generating charts...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Customer Churn Analysis — Key Findings", fontsize=15, fontweight="bold", y=1.01)

# Chart A: Churn rate by plan
ax = axes[0, 0]
plan_data = summary_tables["plan"].reset_index()
bars = ax.bar(plan_data["plan"], plan_data["churn_rate"],
              color=["#3B82F6","#10B981","#F59E0B"], edgecolor="white", linewidth=1.5)
ax.axhline(overall_churn, color="red", linestyle="--", linewidth=1.2, label=f"Overall avg ({overall_churn:.1f}%)")
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)
ax.set_title("Churn Rate by Plan", fontweight="bold")
ax.set_ylabel("Churn Rate (%)")
ax.legend(fontsize=9)
ax.set_ylim(0, plan_data["churn_rate"].max() * 1.25)

# Chart B: Churn rate by tenure band
ax = axes[0, 1]
ten_data = summary_tables["tenure_band"].reset_index()
bars = ax.bar(ten_data["tenure_band"], ten_data["churn_rate"],
              color="#6366F1", edgecolor="white", linewidth=1.5)
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)
ax.set_title("Churn Rate by Tenure", fontweight="bold")
ax.set_ylabel("Churn Rate (%)")
ax.set_ylim(0, ten_data["churn_rate"].max() * 1.25)

# Chart C: Correlation heatmap
ax = axes[1, 0]
corr_plot = df[num_cols].corr()[["churn"]].drop("churn")
sns.heatmap(corr_plot, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation with Churn", fontweight="bold")
ax.set_ylabel("")

# Chart D: Monthly logins distribution — churned vs retained
ax = axes[1, 1]
df[df["churn"] == 0]["monthly_logins"].plot.hist(
    bins=20, alpha=0.6, color="#10B981", label="Retained", ax=ax)
df[df["churn"] == 1]["monthly_logins"].plot.hist(
    bins=20, alpha=0.6, color="#EF4444", label="Churned", ax=ax)
ax.set_title("Login Activity: Churned vs Retained", fontweight="bold")
ax.set_xlabel("Monthly Logins")
ax.set_ylabel("Customers")
ax.legend()

plt.tight_layout()
chart_path = OUTPUT_DIR / "churn_analysis_charts.png"
plt.savefig(chart_path, bbox_inches="tight", dpi=150)
plt.close()
print(f"    Charts saved → {chart_path}")


# ── 7. SUMMARY REPORT ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINDINGS SUMMARY")
print("=" * 60)
print(f"  Total customers analysed : {len(df):,}")
print(f"  Overall churn rate       : {overall_churn:.1f}%")
print(f"  Churned customers        : {df['churn'].sum():,}")
print()

for col, label in segments.items():
    top = summary_tables[col]["churn_rate"].idxmax()
    rate = summary_tables[col].loc[top, "churn_rate"]
    print(f"  Highest churn {label:<18}: {top} ({rate:.1f}%)")

print()
print(f"  High-risk segment size   : {hr_size:,} customers")
print(f"  High-risk churn rate     : {hr_churn:.1f}%")
print(f"  Top churn driver         : {corr.abs().idxmax()} (corr={corr.abs().max():.2f})")
print()
print("  All outputs saved to outputs/")
