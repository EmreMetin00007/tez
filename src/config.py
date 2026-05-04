from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

AFAD_CSV = DATA_DIR / "data.csv"
MTA_DFY_ZIP = DATA_DIR / "DFY_GEO_WGS84.zip"

# Marmara bounding box
LAT_MIN, LAT_MAX = 39.0, 42.5
LON_MIN, LON_MAX = 25.5, 31.5

START_DATE = "1990-01-01"
END_DATE = "2025-12-31 23:59:59"
TEST_START = "2024-01-01"

RANDOM_STATE = 42
