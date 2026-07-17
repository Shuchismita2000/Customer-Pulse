"""
Customer Pulse - Panel Builder
Builds a customer x ISO-week panel with weekly behavioral aggregates
from the raw FMCG ecosystem tables.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import kagglehub
from kagglehub import KaggleDatasetAdapter

RAW = Path("./data/raw")
OUT = Path("./data/processed")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading raw tables...")

# Load datasets
customer = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CUSTOMER.csv"
)

order = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "ORDER.csv"
)

order_item = kagglehub.load_dataset(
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

store = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "STORE.csv"
)

channel = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CHANNEL.csv"
)

promotion = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "PROMOTION.csv"
)

price_change = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "PRICE_CHANGE.csv"
)

session = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "SESSION.csv"
)

support = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "SUPPORT_TICKET.csv"
)

campaign = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "CAMPAIGN_TOUCH.csv"
)

external = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data",
    "EXTERNAL_FACTOR.csv"
)

# -----------------------------
# Convert date columns manually
# -----------------------------

customer["signup_date"] = pd.to_datetime(
    customer["signup_date"],
    errors="coerce"
)

order["order_date"] = pd.to_datetime(
    order["order_date"],
    format="%d-%m-%Y",   # Remove this line if dates are already YYYY-MM-DD
    errors="coerce"
)

session["session_start"] = pd.to_datetime(
    session["session_start"],
    errors="coerce"
)

support["created_date"] = pd.to_datetime(
    support["created_date"],
    errors="coerce"
)

campaign["touch_date"] = pd.to_datetime(
    campaign["touch_date"],
    errors="coerce"
)

external["factor_date"] = pd.to_datetime(
    external["factor_date"],
    errors="coerce"
)
# ---------------------------------------------------------------------------
# Global week calendar (ISO year-week keyed as a single sortable integer)
# ---------------------------------------------------------------------------
def yw(dt_series):
    iso = dt_series.dt.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)

MIN_DATE = order["order_date"].min()
MAX_DATE = order["order_date"].max()
print(f"Modeling horizon: {MIN_DATE.date()} -> {MAX_DATE.date()}")

all_weeks = pd.date_range(MIN_DATE, MAX_DATE, freq="W-SUN")
week_calendar = pd.DataFrame({"week_start": all_weeks})
week_calendar["yw"] = yw(week_calendar["week_start"])
week_calendar = week_calendar.drop_duplicates("yw").sort_values("yw").reset_index(drop=True)
week_calendar["week_seq"] = np.arange(len(week_calendar))  # 0..N sequential index
WEEK_SEQ_MAP = dict(zip(week_calendar["yw"], week_calendar["week_seq"]))
N_WEEKS = len(week_calendar)
print(f"Total ISO weeks in horizon: {N_WEEKS}")

# =============================================================================
# ORDER + ORDER_ITEM -> transaction-level spend, discounts, categories
# ---------------------------------------------------------------------------
# Summary:
# • Combines order, order_item, product, and channel data into a unified dataset.
# • Estimates the selling price of each item using historical price records,
#   with product/global median prices as fallbacks.
# • Computes transaction-level spending metrics such as gross amount, net amount,
#   discounts, and promotional purchases.
# • Aggregates customer purchases into weekly features including order frequency,
#   basket value, product diversity, and promotion usage.
# • Calculates the proportion of online purchases for each customer-week to
#   capture channel preference.
# Outputs:
# • Customer-week spending metrics
# • Basket size and purchase frequency
# • Product category and brand diversity
# • Promotion and discount statistics
# • Online vs. offline shopping preference
# =============================================================================
print("Building transaction facts...")

# Merge order-level information (customer, date, store, channel)
# into each order item record
oi = order_item.merge(
    order[["order_id", "customer_id", "order_date", "store_id", "channel_id"]],
    on="order_id",
    how="left"
)

# Attach product attributes (category and brand)
oi = oi.merge(
    product[["product_id", "category_id", "brand"]],
    on="product_id",
    how="left"
)

# ---------------------------------------------------------------------------
# Determine item unit price
# Priority:
#   1. Latest available price for the same product at or before order week
#   2. Median historical price of that product
#   3. Overall median price across all products
# ---------------------------------------------------------------------------

# Create Year-Week key for price history
price_change["pc_yw"] = price_change["year"] * 100 + price_change["week"]

# Create Year-Week key for each order
oi["order_yw"] = yw(oi["order_date"])

# Dictionary lookup: (product_id, year_week) -> unit_price
price_lookup = (
    price_change
    .set_index(["product_id", "pc_yw"])["unit_price"]
    .to_dict()
)

# Median price for each product
median_price = price_change.groupby("product_id")["unit_price"].median()

# Lookup matching price
oi["unit_price"] = oi.set_index(
    ["product_id", "order_yw"]
).index.map(price_lookup)

# Fill missing prices with product median, then global median
oi["unit_price"] = (
    oi["unit_price"]
    .fillna(oi["product_id"].map(median_price))
    .fillna(median_price.median())
)

# ---------------------------------------------------------------------------
# Calculate spending metrics
# ---------------------------------------------------------------------------

# Gross value before discount
oi["gross_amount"] = oi["quantity"] * oi["unit_price"]

# Replace missing discounts with 0%
oi["item_discount"] = oi["item_discount"].fillna(0)

# Net value after applying item discount
oi["net_amount"] = (
    oi["gross_amount"] * (1 - oi["item_discount"] / 100)
).clip(lower=0)

# Flag whether item was purchased under a promotion
oi["is_promo"] = oi["promo_id"].notna() & (oi["promo_id"] != "")

# Convert Year-Week to sequential week index
oi["week_seq"] = oi["order_yw"].map(WEEK_SEQ_MAP)

# ---------------------------------------------------------------------------
# Aggregate customer purchasing behaviour at weekly level
# ---------------------------------------------------------------------------

order_week = (
    oi.groupby(["customer_id", "week_seq"])
      .agg(
          # Purchase frequency
          n_orders=("order_id", "nunique"),

          # Basket characteristics
          n_items=("order_item_id", "count"),
          total_qty=("quantity", "sum"),

          # Spending
          gross_spend=("gross_amount", "sum"),
          net_spend=("net_amount", "sum"),

          # Product diversity
          distinct_categories=("category_id", "nunique"),
          distinct_brands=("brand", "nunique"),

          # Promotion statistics
          promo_items=("is_promo", "sum"),
          avg_discount_pct=("item_discount", "mean"),
      )
      .reset_index()
)

# Percentage of purchased items that were promotional
order_week["promo_share"] = (
    order_week["promo_items"] / order_week["n_items"]
).fillna(0)

# Average spend per order (basket value)
order_week["basket_size"] = (
    order_week["net_spend"] / order_week["n_orders"]
).replace([np.inf, -np.inf], 0)

# ---------------------------------------------------------------------------
# Compute online vs offline purchase mix
# ---------------------------------------------------------------------------

# Attach channel information to each order
ch = order.merge(channel, on="channel_id", how="left")

# Generate sequential week identifier
ch["order_yw"] = yw(ch["order_date"])
ch["week_seq"] = ch["order_yw"].map(WEEK_SEQ_MAP)

# Flag online purchase channels
ch["is_online"] = ch["channel_name"].isin(
    ["Online", "Quick Commerce", "E-commerce"]
)

# Weekly share of online purchases per customer
chan_week = (
    ch.groupby(["customer_id", "week_seq"])["is_online"]
      .mean()
      .reset_index()
)

chan_week.columns = [
    "customer_id",
    "week_seq",
    "online_share",
]

# Display summary
print(f"order_week rows: {len(order_week):,}")


# =============================================================================
# SESSION -> engagement facts
# ---------------------------------------------------------------------------
# Summary:
# • Converts session timestamps into sequential weekly periods.
# • Aggregates customer browsing activity at the customer-week level.
# • Computes key engagement metrics including:
#     - Number of sessions
#     - Average session duration
#     - Total pages viewed
# • These features capture customers' digital engagement and browsing behaviour.
# =============================================================================

print("Building session facts...")

# Convert session start date to Year-Week format
session["yw"] = yw(session["session_start"])

# Map Year-Week to sequential week index
session["week_seq"] = session["yw"].map(WEEK_SEQ_MAP)

# ---------------------------------------------------------------------------
# Aggregate customer browsing activity by week
# ---------------------------------------------------------------------------
session_week = (
    session.groupby(["customer_id", "week_seq"])
    .agg(
        # Number of sessions during the week
        n_sessions=("session_id", "count"),

        # Average duration of each session (seconds)
        avg_session_duration=("session_duration_sec", "mean"),

        # Total number of pages viewed across all sessions
        total_pages_viewed=("pages_viewed", "sum"),
    )
    .reset_index()
)

# Display summary
print(f"session_week rows: {len(session_week):,}")

# =============================================================================
# SUPPORT_TICKET -> service quality facts
# -----------------------------------------------------------------------------
# Summary:
# • Converts support ticket dates into sequential weekly periods.
# • Aggregates customer support interactions at the customer-week level.
# • Computes service quality metrics including:
#     - Number of support tickets raised
#     - Average ticket resolution time
#     - Average customer satisfaction (CSAT) score
# • These features capture customer service experience and issue frequency.
# =============================================================================

print("Building support facts...")

# Convert ticket creation date to Year-Week format
support["yw"] = yw(support["created_date"])

# Map Year-Week to sequential week index
support["week_seq"] = support["yw"].map(WEEK_SEQ_MAP)

# ---------------------------------------------------------------------------
# Aggregate customer support metrics by week
# ---------------------------------------------------------------------------
support_week = (
    support.groupby(["customer_id", "week_seq"])
    .agg(
        # Total number of support tickets
        n_tickets=("ticket_id", "count"),

        # Average resolution time (hours)
        avg_resolution_hr=("resolution_time_hr", "mean"),

        # Average customer satisfaction score
        avg_csat=("csat_score", "mean"),
    )
    .reset_index()
)

# Display summary
print(f"support_week rows: {len(support_week):,}")


# =============================================================================
# CAMPAIGN_TOUCH -> marketing exposure facts
# -----------------------------------------------------------------------------
# Summary:
# • Converts campaign interaction dates into sequential weekly periods.
# • Identifies successful campaign interactions (opened, clicked, or converted).
# • Aggregates marketing exposure at the customer-week level.
# • Computes campaign engagement metrics including:
#     - Number of campaign touches
#     - Number of positive responses
#     - Overall campaign response rate
# • These features measure customer responsiveness to marketing campaigns.
# =============================================================================
print("Building campaign facts...")

# Convert campaign touch date to Year-Week format
campaign["yw"] = yw(campaign["touch_date"])

# Map Year-Week to sequential week index
campaign["week_seq"] = campaign["yw"].map(WEEK_SEQ_MAP)

# Flag campaign interactions with a positive outcome
campaign["is_positive"] = campaign["outcome"].isin(
    ["Converted", "Clicked", "Opened"]
)

# ---------------------------------------------------------------------------
# Aggregate campaign engagement metrics by week
# ---------------------------------------------------------------------------
camp_week = (
    campaign.groupby(["customer_id", "week_seq"])
    .agg(
        # Total marketing touches
        n_touches=("touch_id", "count"),

        # Total positive campaign outcomes
        positive_outcomes=("is_positive", "sum"),
    )
    .reset_index()
)

# Calculate campaign response rate
camp_week["response_rate"] = (
    camp_week["positive_outcomes"] / camp_week["n_touches"]
).fillna(0)

# Display summary
print(f"camp_week rows: {len(camp_week):,}")


# =============================================================================
# EXTERNAL_FACTOR -> macro facts (store-level -> national weekly average)
# -----------------------------------------------------------------------------
# Summary:
# • Converts external factor dates into sequential weekly periods.
# • Aggregates store-level external indicators into national weekly averages.
# • Computes macroeconomic and environmental variables including:
#     - Consumer Price Index (CPI)
#     - Search/Trend Index
#     - Holiday proportion
#     - Average temperature
#     - Average rainfall
# • These features provide external context that may influence customer
#   purchasing behaviour.
# =============================================================================
print("Building external/macro facts...")

# Convert external factor date to Year-Week format
external["yw"] = yw(external["factor_date"])

# Map Year-Week to sequential week index
external["week_seq"] = external["yw"].map(WEEK_SEQ_MAP)

# ---------------------------------------------------------------------------
# Aggregate weekly macroeconomic and environmental indicators
# ---------------------------------------------------------------------------
macro_week = (
    external.groupby("week_seq")
    .agg(
        # Average Consumer Price Index
        cpi_index=("cpi_index", "mean"),

        # Average search/trend index
        trend_index=("trend_index", "mean"),

        # Proportion of holidays during the week
        holiday_share=("is_holiday", "mean"),

        # Average weekly temperature (°C)
        avg_temp_c=("temp_c", "mean"),

        # Average weekly rainfall (mm)
        avg_rainfall_mm=("rainfall_mm", "mean"),
    )
    .reset_index()
)

# Display summary
print(f"macro_week rows: {len(macro_week):,}")

# =============================================================================
# Assemble full customer x week panel (only weeks from signup week onward)
# -----------------------------------------------------------------------------
# Summary:
# • Creates a complete customer-week panel from each customer's signup week
#   until the end of the observation period.
# • Merges all engineered weekly feature tables into a single analytical dataset.
# • Fills activity-related missing values with zeros while preserving missing
#   service quality metrics (CSAT and resolution time) where no tickets exist.
# • Enriches the panel with customer demographics and calendar information.
# • Produces the final customer-week panel for downstream analysis and modeling.
# =============================================================================

print("Assembling full panel scaffold (customer x active week range)...")

# Convert customer signup date to Year-Week format
customer["signup_yw"] = yw(customer["signup_date"])

# Map signup week to sequential week index
customer["signup_week_seq"] = (
    customer["signup_yw"]
    .map(WEEK_SEQ_MAP)
    .fillna(0)
    .astype(int)
)

# Placeholder for iterative implementation (replaced by vectorized approach)
panel_frames = []
for _, row in customer[["customer_id", "signup_week_seq"]].iterrows():
    pass

# ---------------------------------------------------------------------------
# Create customer-week scaffold
# ---------------------------------------------------------------------------
# Generate every possible customer-week combination
cust_ids = customer["customer_id"].values
week_seqs = np.arange(N_WEEKS)

panel = (
    pd.MultiIndex.from_product(
        [cust_ids, week_seqs],
        names=["customer_id", "week_seq"]
    )
    .to_frame(index=False)
)

# Attach each customer's signup week
panel = panel.merge(
    customer[["customer_id", "signup_week_seq"]],
    on="customer_id",
    how="left"
)

# Keep only weeks occurring on or after customer signup
panel = (
    panel[panel["week_seq"] >= panel["signup_week_seq"]]
    .drop(columns=["signup_week_seq"])
)

print(f"Panel scaffold rows (post signup filter): {len(panel):,}")

# ---------------------------------------------------------------------------
# Merge all weekly feature tables
# ---------------------------------------------------------------------------

# Transaction and purchase behaviour
panel = panel.merge(order_week, on=["customer_id", "week_seq"], how="left")

# Online/offline purchase mix
panel = panel.merge(chan_week, on=["customer_id", "week_seq"], how="left")

# Website/app engagement
panel = panel.merge(session_week, on=["customer_id", "week_seq"], how="left")

# Customer support metrics
panel = panel.merge(support_week, on=["customer_id", "week_seq"], how="left")

# Marketing campaign interactions
panel = panel.merge(camp_week, on=["customer_id", "week_seq"], how="left")

# External macroeconomic and environmental variables
panel = panel.merge(macro_week, on="week_seq", how="left")

# Customer demographic attributes
panel = panel.merge(
    customer[
        ["customer_id", "signup_date", "city", "state", "segment", "status"]
    ],
    on="customer_id",
    how="left"
)

# Calendar reference information
panel = panel.merge(
    week_calendar[["week_seq", "week_start", "yw"]],
    on="week_seq",
    how="left"
)

# ---------------------------------------------------------------------------
# Handle missing values
# ---------------------------------------------------------------------------

# Features where missing implies no activity are replaced with zero
fill_zero_cols = [
    "n_orders",
    "n_items",
    "total_qty",
    "gross_spend",
    "net_spend",
    "distinct_categories",
    "distinct_brands",
    "promo_items",
    "promo_share",
    "basket_size",
    "avg_discount_pct",
    "online_share",
    "n_sessions",
    "avg_session_duration",
    "total_pages_viewed",
    "n_tickets",
    "n_touches",
    "positive_outcomes",
    "response_rate",
]

for c in fill_zero_cols:
    if c in panel.columns:
        panel[c] = panel[c].fillna(0)

# Preserve missing values for support metrics since
# NaN indicates that no support ticket was raised
panel["avg_csat"] = panel["avg_csat"]
panel["avg_resolution_hr"] = panel["avg_resolution_hr"]

# ---------------------------------------------------------------------------
# Finalize and save outputs
# ---------------------------------------------------------------------------

# Sort records for time-series consistency
panel = panel.sort_values(
    ["customer_id", "week_seq"]
).reset_index(drop=True)

print(f"Final panel shape: {panel.shape}")

# Save analytical datasets


# Save the complete dataset in Parquet format
panel.to_parquet(
    OUT / "customer_week_panel.parquet",
    index=False,
    compression="snappy"
)

# Save a small sample (first 5 customers) as CSV for inspection
sample_panel = panel[
    panel["customer_id"].isin(panel["customer_id"].drop_duplicates().head(5))
]

sample_panel.to_csv(
    OUT / "customer_week_panel_sample.csv",
    index=False
)

print("Saved full panel to:", OUT / "customer_week_panel.parquet")
print("Saved sample to:", OUT / "customer_week_panel_sample.csv")

# Save in Parquet (efficient storage)
week_calendar.to_parquet(
    OUT / "week_calendar.parquet",
    index=False,
    compression="snappy"
)

customer.to_parquet(
    OUT / "customer_dim.parquet",
    index=False,
    compression="snappy"
)

# Save CSV versions for easy inspection
week_calendar.to_csv(
    OUT / "week_calendar.csv",
    index=False
)

customer.to_csv(
    OUT / "customer_dim.csv",
    index=False
)