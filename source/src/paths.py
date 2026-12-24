"""Project paths derived from this file; no machine-specific absolute paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CODE = ROOT / "source"
CONFIG = SOURCE_CODE / "configs"
DATA = ROOT / "data"
RAW_DATA = DATA / "raw"
INTERIM_DATA = DATA / "interim"
PROCESSED_DATA = DATA / "processed"
ENRICHED_DATA = DATA / "enriched"
MODEL = ROOT / "models"
RESULTS = ROOT / "results"
