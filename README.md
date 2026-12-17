# Milk and MaizeAI

**Development of an AI-Based Milk Production and Maize Market Price Prediction System for Small-Scale Farmers**

Milk and MaizeAI is a Python-based Artificial Intelligence agricultural information platform built with Streamlit, Pandas, Scikit-learn, Plotly, and Joblib. It helps small-scale dairy and maize farmers, agricultural extension agents, and agritech youth record farm production, analyse Kenyan maize market prices across **Eldoret**, **Kitale**, and **Nakuru**, and generate 7-day forecasts through an integrated interactive dashboard.

> **Demonstration Notice:** Built-in sample records in `data/` are illustrative demonstration datasets and do **not** represent verified live market quotations or audited farm yields.

---

## System Architecture

The application follows a modular architecture separating data persistence, domain logic, machine-learning pipelines, and Streamlit presentation views:

```text
MilkAndMaizeAI/
│
├── app.py                        # Streamlit entry point, theme loader, and 8-section navigation
├── milk_model.py                 # CLI script to train and save the milk production AI model
├── maize_model.py                # CLI script to train and save the maize price AI models
├── requirements.txt              # Python package dependencies
├── README.md                     # System, ML, testing, and deployment documentation
├── .gitignore                    # Excludes venv/, __pycache__/, and temporary files
│
├── .streamlit/
│   └── config.toml               # Green agricultural theme and sidebar configuration
│
├── data/
│   ├── farmers.csv               # Registered farmers (Farmer ID, Name, Location)
│   ├── milk_records.csv          # Historical daily milk records (Farmer ID, Date, Litres)
│   └── maize_prices.csv          # Historical maize prices in KSh (Market, Date, Price)
│
├── models/
│   ├── milk_model.pkl            # Serialized Joblib milk LinearRegression artifact + metrics
│   └── maize_models.pkl          # Serialized Joblib per-market LinearRegression artifacts + metrics
│
├── modules/
│   ├── config.py                 # Canonical file paths, constants, and navigation sections
│   ├── data_processing.py        # Safe CSV initialization, cleaning, atomic writes, sample data
│   ├── farmer_management.py      # Farmer validation, unique ID generation (F001+), search
│   ├── milk_management.py        # Daily milk validation, persistence, KPIs, and aggregation
│   ├── maize_management.py       # Market comparison, highest price detection, net return calculator
│   ├── milk_prediction.py        # Milk lag-feature engineering, training, evaluation, 7-day forecast
│   ├── maize_prediction.py       # Per-market chronological training, evaluation, 7-day forecast
│   └── ui_theme.py               # Custom agritech CSS styling and Plotly figure formatting
│
├── pages/
│   ├── dashboard.py              # Section 1: Dashboard / Home
│   ├── farmer_registration.py    # Section 2: Farmer Registration
│   ├── milk_records.py           # Section 3: Milk Production Records
│   ├── milk_analysis.py          # Section 4: Milk Production Analysis
│   ├── maize_analysis.py         # Section 5: Maize Market Prices
│   ├── predictions.py            # Sections 6 & 7: Milk AI Predictions & Maize AI Predictions
│   └── reports.py                # Section 8: Reports / Data Overview
│
└── tests/
    ├── test_farmers.py           # Farmer registration, ID uniqueness, validation, search tests
    ├── test_milk.py              # Milk validation, cleaning, aggregation, KPI tests
    ├── test_maize.py             # Market comparison, net return, price validation tests
    └── test_predictions.py       # ML training, evaluation, persistence, 7-day forecast tests
```

---

## Core Modules & Dashboard Sections

1. **Dashboard / Home:** Displays total registered farmers, total milk recorded, average milk production, record counts, latest Eldoret/Kitale/Nakuru maize prices, highest selling market, and latest 7-day forecast previews.
2. **Farmer Registration:** Registers farmers with validated full names and locations, prevents empty/invalid/duplicate records, auto-generates unique sequential IDs (`F001`, `F002`, ...), and supports instant search and location filtering.
3. **Milk Production Records:** Records positive daily milk production in litres for registered farmers with date validation and searchable history logs.
4. **Milk Production Analysis:** Interactive Plotly trend lines and per-farmer bar comparisons, supporting aggregate and individual farmer views.
5. **Maize Market Prices:** Records and compares prices in Kenyan Shillings (`KSh`) across **Eldoret**, **Kitale**, and **Nakuru**, highlights the highest selling price, and provides an interactive **Net Return Estimator** to distinguish gross selling price from net profitability after transport and market fees.
6. **Milk AI Predictions:** Evaluates and runs the 7-day individual farmer milk production forecast with combined historical-and-predicted Plotly visualization.
7. **Maize AI Predictions:** Evaluates and runs separate 7-day price forecasts for Eldoret, Kitale, and Nakuru with comparative charts and market rankings.
8. **Reports / Data Overview:** Inspects CSV and `.pkl` health, exports datasets/summaries as CSV, and allows non-destructive merging of illustrative sample data.

---

## Machine Learning Methodology

### 1. Milk Production Model (`modules/milk_prediction.py`)
- **Algorithm:** `LinearRegression` (Scikit-learn).
- **Features:** Per-farmer daily totals are sorted chronologically to construct two lag features without future data leakage: `Previous_Day` (`t - 1`) and `Two_Days_Before` (`t - 2`).
- **Evaluation:** Chronological holdout split (`75%` earlier / `25%` latest) evaluated using **Mean Absolute Error (MAE)**, **Root Mean Squared Error (RMSE)**, and **R² Score**, followed by retraining on full available lag rows and persistence via `joblib`.
- **Forecasting:** Generates an iterative 7-day forecast per registered farmer (requiring at least 2 daily records for that farmer; handles insufficient data gracefully).

### 2. Maize Market Price Models (`modules/maize_prediction.py`)
- **Algorithm:** Separate `LinearRegression` model per market (**Eldoret**, **Kitale**, **Nakuru**).
- **Features:** Sequential calendar day index (`Day`) computed relative to each market's earliest recorded date.
- **Evaluation:** Chronological holdout split per market (earlier records for training, latest records for testing — never random shuffling) evaluated with **MAE**, **RMSE**, and **R² Score**.
- **Forecasting:** Generates 7-day future price predictions per market and identifies the market with the highest predicted selling price.

---

## Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.13)

### Setup Steps
```powershell
# 1. Navigate to the project folder
cd MilkAndMaizeAI

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Application

### Train Models via CLI (optional; models are pre-trained and can also be retrained inside the UI)
```powershell
python milk_model.py
python maize_model.py
```

### Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```

---

## Running Tests

Execute the automated test suite covering farmer registration, milk production management, maize market analysis, data validation/cleaning, model training, persistence, and 7-day forecasting:

```powershell
python -m unittest discover -s tests -v
```

---

## Deployment (GitHub & Streamlit Community Cloud)

1. Verify `.gitignore` excludes `venv/` and `__pycache__/`.
2. Commit `app.py`, `milk_model.py`, `maize_model.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, `modules/`, `pages/`, `tests/`, `data/*.csv`, and `models/*.pkl` to a GitHub repository (do **not** commit credentials or secrets).
3. On [Streamlit Community Cloud](https://share.streamlit.io/), click **Create app**, select your repository and `main` branch, set **Main file path** to `app.py`, and click **Deploy**.

---

## Known Limitations

- **Simple Linear Models:** Both models use Linear Regression for academic demonstration. The maize model extrapolates linear time trends and does not incorporate harvest cycles, rainfall, fertilizer prices, or regional supply shocks; the milk model relies solely on 2-day lag values without feed, breed, or lactation covariates.
- **Illustrative Sample Data:** Sample datasets demonstrate functionality and are not verified market quotations.
- **Gross Selling Price vs. Net Profit:** Highest selling price does not guarantee highest profit; farmers must account for transport, loading, and market cess costs.
- **Ephemeral Cloud CSV Storage:** On Streamlit Community Cloud, local CSV edits are not permanent across app redeploys or container restarts. Migrating storage to a managed database (such as PostgreSQL/Supabase) is recommended for production use.
