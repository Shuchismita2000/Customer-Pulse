"""
Customer Pulse - Modeling
Trains an XGBoost classifier that predicts 6-week-forward inactivity risk
using only pre-period behavioral drift features (no leakage), evaluates with
time-based expanding-window CV, and computes SHAP explanations for root-cause
diagnosis at the customer level.

Memory-conscious version: loads only needed columns, downcasts dtypes, and
frees intermediate objects between CV folds (single-core, ~4GB container).
"""
import gc
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
import shap

DATA = Path("./data/processed")
EXPORTS = Path("./data/exports")
EXPORTS.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "n_orders_r4", "n_orders_r8", "n_orders_r12",
    "net_spend_r4", "net_spend_r8", "net_spend_r12",
    "basket_size_r4", "basket_size_r8",
    "promo_share_r4", "promo_share_r8",
    "n_sessions_r4", "n_sessions_r8",
    "avg_session_duration_r4", "avg_session_duration_r8",
    "n_touches_r4", "response_rate_r4",
    "n_orders_drift_ratio", "net_spend_drift_ratio", "basket_size_drift_ratio",
    "promo_share_drift_ratio", "n_sessions_drift_ratio", "avg_session_duration_drift_ratio",
    "weeks_since_last_order", "weeks_since_last_session",
    "csat_r8", "support_tickets_r8",
    "tenure_weeks", "cpi_index", "trend_index", "online_share",
]
ID_COLS = ["customer_id", "week_seq", "status", "segment", "state", "city", "drift_score",
           "label_future_inactive"]
NEEDED_COLS = list(dict.fromkeys(FEATURES + ID_COLS))

# ==========================================================
# 1. Load Required Data
# ==========================================================
print("Loading only required columns from parquet...")

# Load only the columns needed for modeling to reduce memory usage
df = pd.read_parquet(DATA / "customer_week_features.parquet")

# ==========================================================
# 2. Data Cleaning and Type Optimization
# ==========================================================

# Handle missing values in numerical features and convert to float32
# to reduce memory consumption.
for c in FEATURES:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())
    df[c] = df[c].astype("float32")

# Convert low-cardinality string columns to categorical dtype
# for improved memory efficiency.
for c in ["status", "segment", "state", "city"]:
    df[c] = df[c].astype("category")

# Free unused memory
gc.collect()

# Display total memory usage
print("df memory (MB):", round(df.memory_usage(deep=True).sum() / 1e6, 1))


# ==========================================================
# 3. Prepare Modeling Dataset
# ==========================================================

# Keep only rows with available target labels and
# customers having at least 6 weeks of tenure.
model_df = df[
    df["label_future_inactive"].notna() &
    (df["tenure_weeks"] >= 6)
].copy()

# Convert target variable to integer type
model_df["label_future_inactive"] = model_df["label_future_inactive"].astype(int)

# Sort chronologically to preserve temporal ordering
model_df = model_df.sort_values("week_seq").reset_index(drop=True)

# Release unused memory
gc.collect()

# Display dataset statistics
print(
    f"Modeling rows: {len(model_df):,}  "
    f"Positive rate: {model_df['label_future_inactive'].mean():.3f}"
)


# ==========================================================
# 4. XGBoost Model Hyperparameters
# ==========================================================

# Define model configuration for churn prediction
XGB_PARAMS = dict(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=2.0,
    tree_method="hist",
    eval_metric="auc",
    n_jobs=1,
    random_state=42,
)
# ==========================================================
# 5. Time Series Cross-Validation
# ==========================================================

# Perform expanding-window cross-validation where the model
# is always trained on past weeks and validated on future weeks.
weeks_sorted = sorted(model_df["week_seq"].unique())
tscv = TimeSeriesSplit(n_splits=5)
week_folds = list(tscv.split(weeks_sorted))

cv_metrics = []

for i, (train_w_idx, test_w_idx) in enumerate(week_folds):

    # Split data based on chronological week indices
    train_weeks = set(np.array(weeks_sorted)[train_w_idx])
    test_weeks = set(np.array(weeks_sorted)[test_w_idx])

    tr = model_df[model_df["week_seq"].isin(train_weeks)]
    te = model_df[model_df["week_seq"].isin(test_weeks)]

    # Skip folds with insufficient training data or
    # only one target class in the validation set.
    if te["label_future_inactive"].nunique() < 2 or len(tr) < 500:
        continue

    # Train XGBoost model
    clf = xgb.XGBClassifier(**XGB_PARAMS)
    clf.fit(tr[FEATURES], tr["label_future_inactive"])

    # Predict probabilities on validation data
    proba = clf.predict_proba(te[FEATURES])[:, 1]

    # Evaluate model performance
    auc = roc_auc_score(te["label_future_inactive"], proba)
    ap = average_precision_score(te["label_future_inactive"], proba)
    brier = brier_score_loss(te["label_future_inactive"], proba)

    # Store evaluation metrics
    cv_metrics.append({
        "fold": i,
        "train_weeks": len(train_weeks),
        "test_weeks": len(test_weeks),
        "n_train": len(tr),
        "n_test": len(te),
        "auc": auc,
        "avg_precision": ap,
        "brier": brier,
    })

    print(
        f"Fold {i}: "
        f"AUC={auc:.4f}  "
        f"AP={ap:.4f}  "
        f"Brier={brier:.4f}  "
        f"(train={len(tr)}, test={len(te)})"
    )

    # Release memory before next fold
    del clf, tr, te, proba
    gc.collect()

# Save cross-validation results
cv_df = pd.DataFrame(cv_metrics)
cv_df.to_csv(EXPORTS / "cv_metrics.csv", index=False)


# ==========================================================
# 6. Train Final Production Model
# ==========================================================

print("\nTraining final production model on full history...")

# Train the final model using all available labeled data
final_model = xgb.XGBClassifier(
    **{**XGB_PARAMS, "n_estimators": 200}
)

final_model.fit(
    model_df[FEATURES],
    model_df["label_future_inactive"]
)

# Save trained model
final_model.save_model(str(EXPORTS / "risk_model.json"))

# Extract and save feature importance scores
importances = (
    pd.Series(
        final_model.feature_importances_,
        index=FEATURES
    )
    .sort_values(ascending=False)
)

importances.to_csv(EXPORTS / "feature_importance.csv")

print("\nTop 10 features:\n", importances.head(10))

# Free modeling dataset from memory
del model_df
gc.collect()


# ==========================================================
# 7. Score Latest Customer Snapshot
# ==========================================================

print("\nScoring latest snapshot per customer...")

# Keep only the latest available weekly record for each customer
latest_idx = df.groupby(
    "customer_id",
    observed=True
)["week_seq"].idxmax()

latest = df.loc[latest_idx].copy()

# Score only currently active customers
latest_active = latest[latest["status"] == "active"].copy()

# Release unused memory
del df, latest
gc.collect()

# Predict customer inactivity risk
latest_active["risk_score"] = final_model.predict_proba(
    latest_active[FEATURES]
)[:, 1]


# ==========================================================
# 8. SHAP-Based Model Explainability
# ==========================================================

# Create SHAP explainer for feature attribution
explainer = shap.TreeExplainer(final_model)

# Explain the highest-risk customers so the reported
# explanations correspond to the highest predicted risks.
sample_for_shap = (
    latest_active
    .sort_values("risk_score", ascending=False)
    .head(1500)
    .reset_index(drop=True)
)

shap_values = explainer.shap_values(sample_for_shap[FEATURES])


# ==========================================================
# 9. Human-Friendly Feature Names
# ==========================================================

# Replace technical feature names with readable descriptions
# for business-friendly explanations.
FRIENDLY_NAMES = {
    "n_orders_drift_ratio": "Order frequency decline",
    "net_spend_drift_ratio": "Spend decline",
    "basket_size_drift_ratio": "Basket size contraction",
    "promo_share_drift_ratio": "Rising discount dependency",
    "n_sessions_drift_ratio": "App/site engagement drop",
    "avg_session_duration_drift_ratio": "Session depth decline",
    "weeks_since_last_order": "Weeks since last purchase",
    "weeks_since_last_session": "Weeks since last visit",
    "csat_r8": "Support satisfaction",
    "support_tickets_r8": "Support ticket volume",
    "n_orders_r4": "Recent order rate",
    "net_spend_r4": "Recent spend level",
    "n_sessions_r4": "Recent engagement level",
    "tenure_weeks": "Customer tenure",
    "trend_index": "Category demand trend (macro)",
    "cpi_index": "Inflation (CPI, macro)",
    "online_share": "Online channel share",
    "n_orders_r8": "8-week order rate",
    "n_orders_r12": "12-week order rate",
    "promo_share_r4": "Recent discount dependency",
    "n_touches_r4": "Recent marketing exposure",
    "response_rate_r4": "Recent campaign response rate",
    "weeks_since_last_session": "Weeks since last visit",
}


# ==========================================================
# 10. Generate Customer-Level Explanations
# ==========================================================

# Build business-friendly explanations showing the top
# factors contributing to each customer's predicted risk.
records = []

for i, row in sample_for_shap.iterrows():

    sv = shap_values[i]

    # Select four most influential features
    top_idx = np.argsort(-np.abs(sv))[:4]

    drivers = []

    for j in top_idx:
        feat = FEATURES[j]

        drivers.append({
            "feature": FRIENDLY_NAMES.get(feat, feat),
            "shap_value": round(float(sv[j]), 4),
            "direction": (
                "increases risk"
                if sv[j] > 0
                else "lowers risk"
            ),
            "value": round(float(row[feat]), 3),
        })

    records.append({
        "customer_id": row["customer_id"],
        "segment": row["segment"],
        "state": row["state"],
        "city": row["city"],
        "risk_score": round(float(row["risk_score"]), 4),
        "drift_score": float(row["drift_score"]),
        "weeks_since_last_order": int(row["weeks_since_last_order"]),
        "top_drivers": drivers,
    })

# Save explanation file
explanations = (
    pd.DataFrame(records)
    .sort_values("risk_score", ascending=False)
)

explanations.to_json(
    EXPORTS / "customer_explanations.json",
    orient="records"
)

print("Saved", len(explanations), "customer explanations")


# ==========================================================
# 11. Export Customer Risk Scores
# ==========================================================

# Export customer-level predictions for reporting and dashboards.
score_cols = [
    "customer_id",
    "segment",
    "state",
    "city",
    "risk_score",
    "drift_score",
    "weeks_since_last_order",
    "n_orders_r4",
    "net_spend_r4",
    "tenure_weeks",
]

# Keep only required columns
latest_scores = latest_active[score_cols]

# Save the complete dataset in Parquet format
latest_scores.to_parquet(
    EXPORTS / "latest_scores.parquet",
    index=False,
)

# Save a small sample (top 3 highest-risk customers) as CSV
latest_scores.sort_values(
    "risk_score",
    ascending=False,
).head(3).to_csv(
    EXPORTS / "latest_scores_sample.csv",
    index=False,
)

print(f"Saved {len(latest_scores):,} customer scores (Parquet)")
print("Saved sample of top 3 highest-risk customers (CSV)")

print("\nModeling complete.")