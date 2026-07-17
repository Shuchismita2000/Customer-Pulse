"""
Customer Pulse - Dashboard Data Export
Produces compact aggregated JSON files consumed directly by the HTML/JS
dashboard (landing stats, EDA charts, console knowledge base). Nothing here
is customer-PII-identifiable beyond the synthetic customer_id.
"""
import json
import gc
import pandas as pd
import numpy as np
from pathlib import Path
import kagglehub
from kagglehub import KaggleDatasetAdapter


EXPORTS = Path("../data/exports")
DASH = Path("../data/dashboard/data")
DASH.mkdir(parents=True, exist_ok=True)

cols = ["customer_id", "week_seq", "week_start", "yw", "status", "segment", "state", "city",
        "n_orders", "net_spend", "gross_spend", "basket_size", "promo_share", "n_sessions",
        "avg_session_duration", "n_tickets", "avg_csat", "n_touches", "response_rate",
        "drift_score", "cpi_index", "trend_index", "holiday_share", "avg_temp_c",
        "weeks_since_last_order", "online_share"]
panel = pd.read_parquet("data/processed/customer_week_features.parquet", columns=cols)
week_cal = pd.read_parquet("data/processed/week_calendar.parquet")
customer = pd.read_parquet("data/processed/customer_dim.parquet")

# ---------------------------------------------------------------------------
# 1. Landing page hero stats
# ---------------------------------------------------------------------------
# ==========================================================
# 1. Build Dashboard Hero Statistics
# ==========================================================

print("Building hero stats...")

# Compute overall customer statistics
n_customers = customer["customer_id"].nunique()
n_active = (customer["status"] == "active").sum()
n_churned = (customer["status"] == "churned").sum()


# ==========================================================
# 2. Load Order Data
# ==========================================================

# Load the order dataset to calculate the total number of orders.
order = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "ORDER.csv"
)

# Total orders across the entire dataset
total_orders = order.shape[0]


# ==========================================================
# 3. Load Model Outputs
# ==========================================================

# Load customer risk scores and cross-validation metrics
scores = pd.read_parquet(EXPORTS / "latest_scores.parquet")
cv = pd.read_csv(EXPORTS / "cv_metrics.csv")


# 4. Compute Risk Monitoring Statistics

# Count customers classified as high risk and those with
# significant behavioral drift.
at_risk = (scores["risk_score"] >= 0.5).sum()
high_drift = (scores["drift_score"] >= 70).sum()

# Create Dashboard Summary Metrics

# Assemble all key metrics used by the dashboard's hero cards.
hero = {
    "n_customers": int(n_customers),
    "n_active": int(n_active),
    "n_churned": int(n_churned),
    "total_orders": int(total_orders),
    "at_risk_customers": int(at_risk),
    "high_drift_customers": int(high_drift),
    "avg_model_auc": round(float(cv["auc"].mean()), 3),
    "weeks_modeled": int(panel["week_seq"].nunique()),
    "horizon_start": str(week_cal["week_start"].min().date()),
    "horizon_end": str(week_cal["week_start"].max().date()),
}

# Export Hero Statistics

# Save the summary statistics for dashboard consumption.
json.dump(hero, open(DASH / "hero_stats.json", "w"))

# Display the generated statistics
print(hero)
# ==========================================================
# 2. Build Weekly Performance Trend
# ==========================================================

print("Building weekly trend series...")

# Aggregate weekly business and customer metrics for the
# dashboard trend visualizations.
weekly = (
    panel.groupby(["week_seq", "week_start"])
    .agg(
        orders=("n_orders", "sum"),
        revenue=("net_spend", "sum"),
        active_customers=(
            "customer_id",
            lambda s: s[panel.loc[s.index, "n_orders"] > 0].nunique()
        ),
        avg_drift_score=("drift_score", "mean"),
        avg_basket=("basket_size", lambda s: s[s > 0].mean()),
        promo_share=("promo_share", "mean"),
        sessions=("n_sessions", "sum"),
        cpi=("cpi_index", "mean"),
        trend_index=("trend_index", "mean"),
    )
    .reset_index()
    .sort_values("week_seq")
)

# Format and export weekly trend data
weekly["week_start"] = weekly["week_start"].astype(str)
weekly = weekly.round(2)
weekly.to_json(DASH / "weekly_trend.json", orient="records")


# ==========================================================
# 3. Build Segment-Level Weekly Trends
# ==========================================================

print("Building segment trend series...")

# Calculate weekly performance metrics for each customer segment.
seg_weekly = (
    panel.groupby(["week_seq", "segment"], observed=True)
    .agg(
        orders=("n_orders", "sum"),
        revenue=("net_spend", "sum"),
        avg_drift_score=("drift_score", "mean"),
    )
    .reset_index()
    .round(2)
)

seg_weekly.to_json(DASH / "segment_trend.json", orient="records")


# ==========================================================
# 4. Build Latest State Snapshot
# ==========================================================

print("Building state snapshot...")

# Summarize customer risk and drift by state for
# geographic dashboard visualizations.
state_snap = (
    scores.groupby("state")
    .agg(
        customers=("customer_id", "count"),
        avg_risk=("risk_score", "mean"),
        avg_drift=("drift_score", "mean"),
        high_risk=("risk_score", lambda s: (s >= 0.5).sum()),
    )
    .reset_index()
    .sort_values("avg_risk", ascending=False)
    .round(3)
)

state_snap.to_json(DASH / "state_snapshot.json", orient="records")


# ==========================================================
# 5. Build Product Category Revenue Mix
# ==========================================================

print("Building category mix...")

# Load transactional datasets required for category analysis.
order = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "ORDER.csv"
)
order["order_date"] = pd.to_datetime(
    order["order_date"],
    format="%d-%m-%Y"
)

oi = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "ORDER_ITEM.csv"
)
product = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "PRODUCT.csv"
)
category = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CATEGORY.csv"
)

# Enrich order items with order dates and product categories.
oi = oi.merge(
    order[["order_id", "order_date"]],
    on="order_id",
    how="left",
)

oi = oi.merge(
    product[["product_id", "category_id"]],
    on="product_id",
    how="left",
)

oi = oi.merge(category, on="category_id", how="left")

# Estimate net revenue using historical median prices.
oi["item_discount"] = oi["item_discount"].fillna(0)

price_change = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "PRICE_CHANGE.csv"
)

median_price = (
    price_change
    .groupby("product_id")["unit_price"]
    .median()
)

oi["unit_price"] = (
    oi["product_id"]
    .map(median_price)
    .fillna(median_price.median())
)

oi["net_amount"] = (
    oi["quantity"]
    * oi["unit_price"]
    * (1 - oi["item_discount"] / 100)
)

# Aggregate category-level sales metrics.
cat_mix = (
    oi.groupby("category_name")
    .agg(
        revenue=("net_amount", "sum"),
        units=("quantity", "sum"),
        orders=("order_id", "nunique"),
    )
    .reset_index()
    .sort_values("revenue", ascending=False)
    .round(0)
)

cat_mix.to_json(DASH / "category_mix.json", orient="records")

del oi
gc.collect()


# ==========================================================
# 6. Build Channel Mix Over Time
# ==========================================================

print("Building channel mix...")

# Merge channel information with orders and calculate
# weekly order distribution by sales channel.
channel = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CHANNEL.csv"
)

order = order.merge(
    channel,
    on="channel_id",
    how="left",
)

order["yw"] = (
    order["order_date"].dt.isocalendar().year.astype(int) * 100
    + order["order_date"].dt.isocalendar().week.astype(int)
)

chan_time = (
    order.groupby(["yw", "channel_name"])
    .size()
    .reset_index(name="orders")
)

chan_time.to_json(DASH / "channel_mix.json", orient="records")


# ==========================================================
# 7. Build Support and Campaign Summaries
# ==========================================================

print("Building support & campaign summaries...")

# Summarize customer support performance.
support = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "SUPPORT_TICKET.csv"
)
support_summary = (
    support.groupby("issue_type")
    .agg(
        tickets=("ticket_id", "count"),
        avg_resolution_hr=("resolution_time_hr", "mean"),
        avg_csat=("csat_score", "mean"),
    )
    .reset_index()
    .round(2)
)

support_summary.to_json(
    DASH / "support_summary.json",
    orient="records",
)

# Summarize campaign outcomes across marketing channels.
campaign = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CAMPAIGN_TOUCH.csv"
)

camp_summary = (
    campaign.groupby(["channel", "outcome"])
    .size()
    .reset_index(name="count")
)

camp_summary.to_json(
    DASH / "campaign_summary.json",
    orient="records",
)


# ==========================================================
# 8. Export Model Performance Metrics
# ==========================================================

print("Copying model metrics...")

# Load feature importance rankings and cross-validation metrics.
fi = pd.read_csv(EXPORTS / "feature_importance.csv")

fi.columns = ["feature", "importance"]

fi = (
    fi.sort_values("importance", ascending=False)
    .round(4)
)

fi.to_json(
    DASH / "feature_importance.json",
    orient="records",
)

cv.round(4).to_json(
    DASH / "cv_metrics.json",
    orient="records",
)


# ==========================================================
# 9. Export Customer Risk Knowledge Base
# ==========================================================

print("Copying customer explanations & risk roster...")

# Copy customer explanations generated using SHAP.
explanations = json.load(
    open(EXPORTS / "customer_explanations.json")
)

json.dump(
    explanations,
    open(DASH / "customer_explanations.json", "w"),
)

# Export the highest-risk customer roster.
roster = (
    scores.sort_values("risk_score", ascending=False)
    .head(300)
    .round(4)
)

roster.to_json(
    DASH / "risk_roster.json",
    orient="records",
)


# ==========================================================
# 10. Build Segment Summary Cards
# ==========================================================

print("Building segment summary...")

# Calculate summary statistics for each customer segment.
seg_summary = (
    scores.groupby("segment")
    .agg(
        customers=("customer_id", "count"),
        avg_risk=("risk_score", "mean"),
        avg_drift=("drift_score", "mean"),
        at_risk=("risk_score", lambda s: (s >= 0.5).sum()),
    )
    .reset_index()
    .round(3)
)

seg_summary.to_json(
    DASH / "segment_summary.json",
    orient="records",
)


# ==========================================================
# 11. Verify Dashboard Exports
# ==========================================================

print("\nAll dashboard data exported to", DASH)

# Display all generated dashboard JSON files.
for f in sorted(DASH.glob("*.json")):
    print(" -", f.name, f.stat().st_size, "bytes")