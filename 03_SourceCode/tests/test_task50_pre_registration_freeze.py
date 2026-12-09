"""Unit tests verifying Task 50 freeze integrity of PRE_REGISTRATION.md."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE_REG = ROOT / "06_Results" / "PRE_REGISTRATION.md"
SHA_LOCK = ROOT / "06_Results" / "PRE_REGISTRATION_SHA256.txt"
MINUTES = ROOT / "08_QuanLyNhom" / "BienBanHop" / "BB_Task50_Chot_Huong2_Dong_Bang_PreRegistration_20261209.md"


def _parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_task50_pre_registration_frozen_and_sha256_matches() -> None:
    assert PRE_REG.exists()
    assert SHA_LOCK.exists()
    assert MINUTES.exists()

    raw = PRE_REG.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    sha_lf = hashlib.sha256(lf).hexdigest()

    kv = _parse_kv(SHA_LOCK)
    assert kv["sha256_lf"] == sha_lf, f"PRE_REGISTRATION.md modified after freeze! Expected {kv['sha256_lf']}, got {sha_lf}"

    minutes_txt = MINUTES.read_text(encoding="utf-8")
    assert sha_lf in minutes_txt

    pre_txt = PRE_REG.read_text(encoding="utf-8")
    assert "*(Chờ T5)*" not in pre_txt
    assert "*(Điền cuối T5)*" not in pre_txt
    assert "[x] Chuyển Hướng 2" in pre_txt
    assert "SYS-05" in pre_txt


def test_task50_all_required_lock_files_exist() -> None:
    for rel in [
        "05_Model/checkpoint_lock.json",
        "05_Model/tier2/stability_5seed_lock_task40.json",
        "05_Model/tier2/huong2_m1_m2_lock_task40_1.json",
        "03_SourceCode/configs/thresholds.yaml",
    ]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing lock file for Task 51: {p}"
