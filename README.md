# Customer Pulse

**Early Behavior Shift & Retention Intelligence Platform** for a simulated
10,000-customer, 3-year FMCG ecosystem — built to catch customer drift weeks
before it shows up as churn, and explain *why* it's happening, not just flag
that it is.

🔗 **Live demo:** [shuchismita2000.github.io/Customer-Pulse](https://shuchismita2000.github.io/Customer-Pulse/)
📊 **Dataset (Kaggle):** [FMCG Customer Behavior & Marketing Analytics Data](https://www.kaggle.com/datasets/shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data)
📑 **Slides:** [`Customer_Pulse_Pitch_Deck.pptx`](./Customer_Pulse_Pitch_Deck.pptx) · [`Customer_Pulse_Technical_Documentation.pptx`](./Customer_Pulse_Technical_Documentation.pptx)

## Data source

The raw tables (`CUSTOMER`, `ORDER`, `ORDER_ITEM`, `SESSION`, `SUPPORT_TICKET`,
`CAMPAIGN_TOUCH`, `PRODUCT`, `CATEGORY`, `STORE`, `CHANNEL`, `PROMOTION`,
`PRICE_CHANGE`, `EXTERNAL_FACTOR`) are a synthetic FMCG ecosystem simulation —
10,000 customers, ~356K orders, ~1.05M order line items, ~1.26M browsing
sessions, and ~280K marketing touches spanning 3 years — published on Kaggle as
[**FMCG Customer Behavior & Marketing Analytics Data**](https://www.kaggle.com/datasets/shuchismitamallick/fmcg-customer-behavior-and-marketing-analytics-data).
It's fetched via `kagglehub` (see `requirements.txt`) rather than committed to
this repo directly.

Being synthetic rather than a real retailer's data is deliberate: it allows
controlled experimentation with churn drift, macro shocks (inflation,
seasonality), and marketing response — see the pitch deck for the full
rationale — while keeping the project safely shareable end-to-end.

## Repo layout

```
Customer-Pulse/
├── index.html                          redirects to dashboard/index.html (GitHub Pages entry point)
├── requirements.txt                     Python deps, incl. kagglehub for pulling the dataset
├── Customer_Pulse_Pitch_Deck.pptx       business-facing walkthrough
├── Customer_Pulse_Technical_Documentation.pptx   architecture, methodology, and reasoning
│
├── notebooks/                           narrative EDA → feature engineering → modeling
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
│
├── scripts/                             the production pipeline (notebooks walk through the same logic)
│   ├── 01_build_panel.py                raw tables -> customer × week panel (1.29M rows)
│   ├── 02_feature_engineering.py        rolling windows, drift ratios, forward-looking label
│   ├── 03_modeling.py                   XGBoost + time-series CV + SHAP explanations
│   └── 04_export_dashboard_data.py      aggregates everything into dashboard/data/*.json
│
├── data/
│   ├── processed/                       cached customer × week panel & feature tables (parquet + CSV samples)
│   └── exports/                         model artifacts — risk_model.json, SHAP explanations, scored roster
│
└── dashboard/                           the product itself
    ├── index.html                       landing page — the story, live vitals, animated pulse monitor
    ├── eda.html                         6-section EDA dashboard with a segment filter
    ├── console.html                     ops console — chat interface grounded in the risk data
    ├── css/, js/                        design system + page logic
    │   └── js/vendor/chart.umd.js       Chart.js, self-hosted (no third-party CDN dependency)
    └── data/                            the JSON the dashboard fetches (mirrors data/exports/)
```

## How the pieces connect

1. **Panel build** (`01_build_panel.py`) turns the Kaggle tables into one
   customer × ISO-week grain — one row per customer per active week.
2. **Feature engineering** (`02_feature_engineering.py`) adds rolling windows,
   self-referential drift ratios (recent 4 weeks vs. each customer's own
   trailing baseline — not a global average), recency, and a forward-looking
   6-week inactivity label with no leakage.
3. **Modeling** (`03_modeling.py`) trains an XGBoost classifier with
   expanding-window time-series cross-validation (AUC ≈ 0.98) and computes
   SHAP root-cause attribution for every customer in the risk roster.
4. **Export** (`04_export_dashboard_data.py`) rolls everything into compact
   JSON the dashboard fetches directly — no backend required.

## Running the dashboard locally

It's fully static, but **must be served over HTTP** — opening the HTML files
directly (`file://`) breaks the data fetches due to browser CORS rules on
local files. From `dashboard/`:

```bash
python -m http.server 8000
# then open http://localhost:8000/index.html — not the file path directly
```

The **Ops Console** loads a small instruction-tuned model
(`onnx-community/Qwen2.5-0.5B-Instruct`) directly in the browser via
[Transformers.js](https://huggingface.co/docs/transformers.js) — no API key,
nothing sent to a server. Every answer is grounded in the same exported JSON
the EDA dashboard uses (customer risk scores, SHAP drivers, segment/state/model
summaries); if the in-browser model can't load (no WebGPU/WASM support, or
offline), the console falls back to answering directly from that data via
templates, so it always works.

If a page ever loads with empty charts/tables, look for the banner at the top
— `dashboard/index.html`, `eda.html`, and `console.html` all detect `file://`
and data-load failures and explain what went wrong instead of failing silently.

## Reproducing the pipeline from scratch

```bash
pip install -r requirements.txt

python scripts/01_build_panel.py
python scripts/02_feature_engineering.py
python scripts/03_modeling.py
python scripts/04_export_dashboard_data.py
```

Each script reads/writes `data/processed/` and `data/exports/`; the dashboard
only reads from `dashboard/data/`, which the export script populates.
