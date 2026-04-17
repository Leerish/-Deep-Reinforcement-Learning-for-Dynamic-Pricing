from pathlib import Path


# =========================
# Project Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"


# =========================
# Raw Dataset File Paths
# =========================
EVENTS_FILE = RAW_DATA_DIR / "events.csv"
CATEGORY_TREE_FILE = RAW_DATA_DIR / "category_tree.csv"
ITEM_PROPERTIES_PART1_FILE = RAW_DATA_DIR / "item_properties_part1.csv"
ITEM_PROPERTIES_PART2_FILE = RAW_DATA_DIR / "item_properties_part2.csv"


# =========================
# Processed Output Files
# =========================
CLEAN_EVENTS_FILE = PROCESSED_DATA_DIR / "clean_events.csv"
AGGREGATED_DEMAND_FILE = PROCESSED_DATA_DIR / "aggregated_demand.csv"
FINAL_FEATURES_FILE = PROCESSED_DATA_DIR / "final_features.csv"


# =========================
# Time Aggregation Settings
# =========================
TIME_FREQUENCY = "D"   # "D" = daily aggregation
# later we can change to "6H" if needed


# =========================
# Synthetic Pricing Settings
# =========================
DEFAULT_BASE_PRICE_MIN = 20.0
DEFAULT_BASE_PRICE_MAX = 200.0

DEFAULT_INVENTORY_MIN = 20
DEFAULT_INVENTORY_MAX = 200

DEFAULT_ELASTICITY_MIN = 1.1
DEFAULT_ELASTICITY_MAX = 1.8


# =========================
# Random Seed
# =========================
RANDOM_SEED = 42


def create_directories() -> None:
    """
    Create all required project directories if they do not already exist.
    """
    required_dirs = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        NOTEBOOKS_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        TABLES_DIR,
    ]

    for directory in required_dirs:
        directory.mkdir(parents=True, exist_ok=True)