# Customer Pulse — Build

Early Behavior Shift & Retention Intelligence Platform, built on the synthetic
10,000-customer / 3-year FMCG ecosystem described in the original brief.

## What's here

```
customer_pulse/
├── notebooks/                     narrative EDA → feature engineering → modeling
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── scripts/                       the actual production pipeline (notebooks call the same logic)
│   ├── 01_build_panel.py          raw tables -> customer x week panel (1.29M rows)
│   ├── 02_feature_engineering.py  rolling windows, drift ratios, forward-looking label
│   ├── 03_modeling.py             XGBoost + time-series CV + SHAP explanations
│   └── 04_export_dashboard_data.py aggregates everything into dashboard/data/*.json
├── data/                          cached parquet panel/feature tables
├── exports/                       model artifacts (risk_model.json, SHAP explanations, scores)
└── dashboard/                     the product: open dashboard/index.html in a browser
    ├── index.html                 landing page — the story, live vitals, animated pulse monitor
    ├── eda.html                   6-section EDA dashboard with a segment filter
    ├── console.html               ops console — chat interface over the risk data
    ├── css/, js/                  shared design system + page logic
    └── data/                      the JSON the dashboard fetches (same data as exports/)
```

## How the pieces connect

1. **Panel build** (`01_build_panel.py`) turns `CUSTOMER`, `ORDER`, `ORDER_ITEM`,
   `SESSION`, `SUPPORT_TICKET`, `CAMPAIGN_TOUCH`, and `EXTERNAL_FACTOR` into one
   customer × ISO-week table.
2. **Feature engineering** (`02_feature_engineering.py`) adds rolling windows,
   self-referential drift ratios (recent 4 weeks vs. each customer's own trailing
   baseline), recency, and a forward-looking 6-week inactivity label with no leakage.
3. **Modeling** (`03_modeling.py`) trains an XGBoost classifier with expanding-window
   time-series cross-validation (AUC ≈ 0.98) and computes SHAP root-cause attribution
   for every customer in the risk roster.
4. **Export** (`04_export_dashboard_data.py`) rolls everything into compact JSON the
   dashboard fetches directly — no backend required.

## Running the dashboard

It's fully static. From `dashboard/`:

```bash
python3 -m http.server 8000
# then open http://localhost:8000/index.html
```

The **Ops Console** loads a small instruction-tuned model
(`onnx-community/Qwen2.5-0.5B-Instruct`) directly in the browser via
[Transformers.js](https://huggingface.co/docs/transformers.js) — no API key, nothing
sent to a server. Every answer is grounded in the same exported JSON the EDA dashboard
uses (customer risk scores, SHAP drivers, segment/state/model summaries); if the
in-browser model can't load (no WebGPU/WASM support, or offline), the console falls
back to answering directly from that data via templates, so it always works.

## Reproducing from scratch

```bash
python3 scripts/01_build_panel.py
python3 scripts/02_feature_engineering.py
python3 scripts/03_modeling.py
python3 scripts/04_export_dashboard_data.py
```

Each script reads/writes `data/` and `exports/`; the dashboard only reads from
`dashboard/data/`, which the export script populates.
