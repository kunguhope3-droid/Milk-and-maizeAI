"""Central configuration, paths, and domain constants for Milk and MaizeAI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

FARMERS_FILE = DATA_DIR / "farmers.csv"
MILK_FILE = DATA_DIR / "milk_records.csv"
MAIZE_FILE = DATA_DIR / "maize_prices.csv"

MILK_MODEL_FILE = MODELS_DIR / "milk_model.pkl"
MAIZE_MODEL_FILE = MODELS_DIR / "maize_models.pkl"

FARMER_COLUMNS = ["Farmer ID", "Name", "Location"]
MILK_COLUMNS = ["Farmer ID", "Date", "Litres"]
MAIZE_COLUMNS = ["Market", "Date", "Price"]

SUPPORTED_MARKETS = ["Eldoret", "Kitale", "Nakuru"]
FORECAST_HORIZON_DAYS = 7

MIN_MILK_RECORDS_FOR_TRAINING = 5
MIN_MILK_LAG_ROWS_FOR_TRAINING = 4
MIN_FARMER_HISTORY_FOR_FORECAST = 2
MIN_MAIZE_RECORDS_PER_MARKET = 5

NAVIGATION_PAGES = [
    "Dashboard / Home",
    "Farmer Registration",
    "Milk Production Records",
    "Milk Production Analysis",
    "Maize Market Prices",
    "Milk AI Predictions",
    "Maize AI Predictions",
    "Reports / Data Overview",
]
