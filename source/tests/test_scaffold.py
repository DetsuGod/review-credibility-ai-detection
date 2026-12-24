from pathlib import Path
import sys

SOURCE_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_CODE))


def test_project_root_is_do_an_final():
    from src.paths import ROOT
    assert ROOT.name == "DoAnFinal"


def test_seed_policy():
    from src.config import seed, stability_seeds
    assert seed() == 317
    assert stability_seeds() == [2026, 2027, 2028, 2029, 2030]
