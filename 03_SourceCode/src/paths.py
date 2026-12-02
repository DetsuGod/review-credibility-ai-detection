"""Project paths derived from this file; no machine-specific absolute paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CODE = ROOT / "03_SourceCode"
CONFIG = SOURCE_CODE / "configs"
DATA = ROOT / "04_Data"
RAW_DATA = DATA / "raw"
INTERIM_DATA = DATA / "interim"
PROCESSED_DATA = DATA / "processed"
ENRICHED_DATA = DATA / "enriched"
MODEL = ROOT / "05_Model"
RESULTS = ROOT / "06_Results"
