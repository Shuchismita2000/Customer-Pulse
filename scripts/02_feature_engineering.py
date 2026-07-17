"""
Customer Pulse - Feature Engineering
Turns the raw weekly panel into a model-ready feature table:
 - rolling engagement/transaction windows (4w, 8w, 12w)
 - drift ratios (recent vs baseline) -> the "early behavior shift" signal
 - forward-looking labels (inactivity in the next 6 weeks) for supervised risk scoring
"""


#| Feature family             | Examples                                                                                             | Purpose                                                                                                   |
#| -------------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
#| **Rolling windows**        | `n_orders_r4/r8/r12`, `net_spend_r4`, `basket_size_r8`, `n_sessions_r12`                             | Capture short-, medium-, and long-term customer behaviour while reducing weekly noise.                    |
#| **Behavioural drift**      | `n_orders_drift_ratio`, `net_spend_drift_ratio`, `basket_size_drift_ratio`, `n_sessions_drift_ratio` | Measure recent behavioural change relative to historical baseline to detect early signs of disengagement. |
#| **Recency**                | `weeks_since_last_order`, `weeks_since_last_session`                                                 | Quantify how long customers have been inactive in purchasing or browsing.                                 |
#| **Customer engagement**    | `tenure_weeks`, `online_share`, `response_rate`                                                      | Describe customer lifecycle stage and interaction across digital channels and marketing campaigns.        |
#| **Service quality**        | `csat_r8`, `support_tickets_r8`, `avg_resolution_hr`                                                 | Capture the impact of customer support experience on future retention.                                    |
#| **Marketing & promotions** | `promo_share`, `avg_discount_pct`, `n_touches`, `positive_outcomes`                                  | Measure customer responsiveness to promotions and marketing activities.                                   |
#| **Product & spending**     | `gross_spend`, `net_spend`, `basket_size`, `distinct_categories`, `distinct_brands`                  | Characterize purchasing behaviour, basket composition, and spending diversity.                            |
#| **Macro controls**         | `cpi_index`, `trend_index`, `holiday_share`, `avg_temp_c`, `avg_rainfall_mm`                         | Control for external economic, seasonal, and environmental influences affecting customer behaviour.       |
#| **Composite risk score**   | `drift_score` (0–100)                                                                                | Model-independent behavioural risk score combining drift, recency, and customer satisfaction.             |
#| **Prediction label**       | `label_future_inactive`                                                                              | Binary target indicating whether a customer remains inactive (zero orders) during the next 6 weeks.       |




# =============================================================================
# Customer-Week Feature Engineering
# -----------------------------------------------------------------------------
# Summary:
# • Loads the customer-week panel and prepares it for time-series feature
#   engineering.
# • Computes rolling historical averages to capture recent customer behaviour.
# • Measures behavioural drift by comparing recent activity against historical
#   baseline behaviour.
# • Generates recency, customer tenure, and support-related features.
# • Creates a forward-looking inactivity label for supervised learning.
# • Calculates a composite behavioural drift score for early warning analysis.
# • Saves the final feature dataset for model training and evaluation.
# =============================================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Load customer-week panel
# ---------------------------------------------------------------------------

DATA = Path("./data/processed")

# Load assembled customer-week panel
panel = pd.read_parquet(DATA / "customer_week_panel.parquet")

# Ensure records are ordered chronologically for rolling calculations
panel = panel.sort_values(
    ["customer_id", "week_seq"]
).reset_index(drop=True)

# Group data by customer for all time-series feature calculations
g = panel.groupby("customer_id", group_keys=False)


# ---------------------------------------------------------------------------
# Helper function for rolling window statistics
# ---------------------------------------------------------------------------
def roll(col, window, fn="mean"):
    """
    Compute rolling statistics for each customer.

    Parameters
    ----------
    col : str
        Column to aggregate.
    window : int
        Rolling window size (weeks).
    fn : {"mean", "sum"}
        Aggregation function.

    Returns
    -------
    pd.Series
        Rolling statistic aligned with the original panel.
    """
    r = g[col].rolling(window, min_periods=1)
    return (
        r.mean() if fn == "mean" else r.sum()
    ).reset_index(level=0, drop=True)


# =============================================================================
# Rolling Behaviour Features
# -----------------------------------------------------------------------------
# Summary:
# • Computes moving averages over 4-, 8-, and 12-week windows.
# • Captures short-, medium-, and long-term customer behaviour trends.
# =============================================================================

print("Computing rolling windows...")

for col in [
    "n_orders",
    "net_spend",
    "basket_size",
    "promo_share",
    "n_sessions",
    "avg_session_duration",
    "n_touches",
    "response_rate",
]:
    panel[f"{col}_r4"] = roll(col, 4, "mean")
    panel[f"{col}_r8"] = roll(col, 8, "mean")
    panel[f"{col}_r12"] = roll(col, 12, "mean")


# =============================================================================
# Behavioural Drift Features
# -----------------------------------------------------------------------------
# Summary:
# • Compares recent behaviour (last 4 weeks) against an earlier baseline
#   (weeks 5–12 in the past).
# • Quantifies behavioural changes as normalized drift ratios.
# • Large negative drift indicates declining engagement or purchasing activity.
# =============================================================================

print("Computing drift ratios (recent 4w vs prior 8-12w baseline)...")

for col in [
    "n_orders",
    "net_spend",
    "basket_size",
    "promo_share",
    "n_sessions",
    "avg_session_duration",
]:

    # Baseline excludes the most recent four weeks
    baseline = (
        g[col]
        .apply(lambda s: s.shift(4).rolling(8, min_periods=2).mean())
        .reset_index(level=0, drop=True)
    )

    # Recent behaviour
    recent = panel[f"{col}_r4"]

    panel[f"{col}_baseline"] = baseline

    # Relative change compared to baseline
    panel[f"{col}_drift_ratio"] = np.where(
        baseline.fillna(0) > 0,
        (recent - baseline) / baseline.replace(0, np.nan),
        np.nan,
    )

    # Replace missing values and clip extreme ratios
    panel[f"{col}_drift_ratio"] = (
        panel[f"{col}_drift_ratio"]
        .fillna(0)
        .clip(-3, 3)
    )


# =============================================================================
# Recency Features
# -----------------------------------------------------------------------------
# Summary:
# • Measures how many weeks have passed since the customer's most recent
#   purchase or browsing session.
# • Longer recency values typically indicate reduced engagement.
# =============================================================================

print("Computing recency features...")

# Binary indicators
panel["had_order"] = (panel["n_orders"] > 0).astype(int)
panel["had_session"] = (panel["n_sessions"] > 0).astype(int)


def weeks_since_last(flag_col):
    """
    Compute weeks since the last occurrence of an event.
    """
    def _f(s):
        out = np.zeros(len(s), dtype=int)
        last = None

        for i, v in enumerate(s.values):
            if v == 1:
                last = i
                out[i] = 0
            else:
                out[i] = (i - last) if last is not None else 99

        return pd.Series(out, index=s.index)

    return (
        g[flag_col]
        .apply(_f)
        .reset_index(level=0, drop=True)
    )


# Weeks since last purchase
panel["weeks_since_last_order"] = weeks_since_last("had_order")

# Weeks since last browsing session
panel["weeks_since_last_session"] = weeks_since_last("had_session")


# =============================================================================
# Support and Customer Tenure Features
# -----------------------------------------------------------------------------
# Summary:
# • Computes rolling customer satisfaction (CSAT).
# • Tracks cumulative support ticket volume.
# • Measures customer tenure as weeks since joining.
# =============================================================================

# Rolling average CSAT
panel["csat_r8"] = (
    g["avg_csat"]
    .apply(lambda s: s.rolling(8, min_periods=1).mean())
    .reset_index(level=0, drop=True)
)

# Total support tickets over previous 8 weeks
panel["support_tickets_r8"] = roll("n_tickets", 8, "sum")

# Customer tenure
panel["tenure_weeks"] = g.cumcount()


# =============================================================================
# Forward-Looking Target Label
# -----------------------------------------------------------------------------
# Summary:
# • Creates the prediction target for supervised learning.
# • Label = 1 if the customer places zero orders during the next six weeks.
# • Uses only future information for labeling while preventing data leakage.
# =============================================================================

print("Building forward-looking inactivity labels (6-week horizon)...")

HORIZON = 6

# Sum future orders across prediction horizon
panel["future_orders_sum"] = (
    g["n_orders"]
    .apply(
        lambda s: s.shift(-1).rolling(
            HORIZON,
            min_periods=HORIZON
        ).sum()
    )
    .reset_index(level=0, drop=True)
)

# Binary inactivity label
panel["label_future_inactive"] = (
    panel["future_orders_sum"] == 0
).astype("Int64")

# Last horizon weeks cannot be labelled
panel.loc[
    panel["future_orders_sum"].isna(),
    "label_future_inactive"
] = pd.NA


# =============================================================================
# Composite Behavioural Drift Score
# -----------------------------------------------------------------------------
# Summary:
# • Combines multiple behavioural indicators into a single risk score.
# • Incorporates behavioural drift, purchase recency, and customer satisfaction.
# • Produces an interpretable score between 0 and 100 for dashboard monitoring.
# =============================================================================

print("Computing composite drift score...")

weights = {
    "n_orders_drift_ratio": -0.28,
    "net_spend_drift_ratio": -0.22,
    "basket_size_drift_ratio": -0.14,
    "n_sessions_drift_ratio": -0.14,
    "promo_share_drift_ratio": 0.10,
    "avg_session_duration_drift_ratio": -0.08,
}

# Weighted behavioural decline score
raw_score = sum(panel[c] * w for c, w in weights.items())

# Additional penalty for long purchase inactivity
recency_penalty = (
    np.clip(panel["weeks_since_last_order"] / 12, 0, 1)
    * 0.20
)

# Additional penalty for declining CSAT
csat_penalty = np.where(
    panel["csat_r8"].notna(),
    np.clip((3 - panel["csat_r8"]) / 3, 0, 1) * 0.08,
    0,
)

# Higher score indicates greater behavioural concern
composite = -raw_score + recency_penalty + csat_penalty

# Normalize score to 0–100
panel["drift_score"] = (
    (composite - composite.min())
    / (composite.max() - composite.min())
    * 100
).round(1)


# =============================================================================
# Save Engineered Features
# =============================================================================

# Save complete feature table in Parquet format
panel.to_parquet(
    DATA / "customer_week_features.parquet",
    index=False,
    compression="snappy"
)

# Save a small sample (first 5 customers) for quick inspection
sample_features = panel[
    panel["customer_id"].isin(
        panel["customer_id"].drop_duplicates().head(5)
    )
]

sample_features.to_csv(
    DATA / "customer_week_features_sample.csv",
    index=False
)

print("Final feature table shape:", panel.shape)
print(
    "Label distribution:\n",
    panel["label_future_inactive"].value_counts(dropna=False)
)

print("Saved full feature table:", DATA / "customer_week_features.parquet")
print("Saved sample feature table:", DATA / "customer_week_features_sample.csv")

