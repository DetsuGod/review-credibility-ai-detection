"""Unit tests for Task 59 (Backup Demo Video <= 3 min, Demo Script & Val Batch CSV)."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_PACK = REPO_ROOT / "07_Demo"
SCRIPT_MD = DEMO_PACK / "KICH_BAN_DEMO_NHOM4_V1.md"
README_MD = DEMO_PACK / "README.md"
BATCH_CSV = DEMO_PACK / "demo_sample_batch_val.csv"
VIDEO_MP4 = DEMO_PACK / "demo_du_phong_Hai_20261211_task59_v1.mp4"
SO_LIEU_JSON = REPO_ROOT / "06_Results" / "so_lieu_chot.json"
ROW_HASHES_GZ = REPO_ROOT / "04_Data" / "processed" / "v1_opspam" / "row_hashes.csv.gz"

FORBIDDEN_PATH_RE = re.compile(
    "file" + ":///|" + r"(?<![a-zA-Z])[cde]:[/\\]|\\" + "Users" + r"\\",
    re.I,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_task59_required_files_exist_and_no_personal_paths() -> None:
    for fp in (SCRIPT_MD, README_MD, BATCH_CSV):
        assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty: {fp}"

    for fp in (SCRIPT_MD, README_MD, BATCH_CSV, Path(__file__)):
        text = fp.read_text(encoding="utf-8")
        assert not FORBIDDEN_PATH_RE.search(text), f"Forbidden personal path in {fp}"


def test_task59_demo_script_covers_all_pages_a1_a9_and_so_lieu_chot() -> None:
    md = SCRIPT_MD.read_text(encoding="utf-8")
    for page_name in (
        "app.py",
        "01_Du_doan",
        "02_Lo_kiem_duyet",
        "03_Do_do_test",
        "04_BI_KPI_va_CLDL",
        "05_Lam_giau_H1",
        "06_Giam_sat",
    ):
        assert page_name in md, f"Missing page reference: {page_name}"

    for idx in range(1, 10):
        assert f"A{idx}" in md, f"Missing criterion A{idx} in demo script"

    so_lieu = json.loads(SO_LIEU_JSON.read_text(encoding="utf-8"))
    sys05 = so_lieu["full_pipeline_3class_v1_opspam_test"]["SYS-05"]
    f1_str = f"{sys05['Macro_F1']:.5f}"
    rec_str = f"{sys05['Recall_Fake']:.5f}"
    fpr_str = f"{sys05['FPR_to_oan']:.5f}"
    assert f1_str in md or f1_str.replace(".", ",") in md
    assert rec_str in md or rec_str.replace(".", ",") in md
    assert fpr_str in md or fpr_str.replace(".", ",") in md


def test_task59_batch_csv_valid_and_zero_test_overlap() -> None:
    df = pd.read_csv(BATCH_CSV)
    assert 20 <= len(df) <= 35, f"Unexpected batch row count: {len(df)}"
    for col in ("review_id", "source", "text", "label_raw"):
        assert col in df.columns, f"Missing required column: {col}"
    assert df["text"].notna().all() and (df["text"].astype(str).str.strip().str.len() > 0).all()

    # Verify zero overlap with `test` split via committed `row_hashes.csv.gz` (never opens `test.parquet`)
    assert ROW_HASHES_GZ.exists()
    with gzip.open(ROW_HASHES_GZ, "rt", encoding="utf-8") as f:
        rh = pd.read_csv(f)
    test_ids = set(rh.loc[rh["split"] == "test", "review_id"].astype(str))
    val_ids = set(rh.loc[rh["split"] == "val", "review_id"].astype(str))
    batch_ids = set(df["review_id"].astype(str))

    assert batch_ids.isdisjoint(test_ids), "Batch CSV must never contain test review_ids"
    non_synthetic_ids = {rid for rid in batch_ids if not rid.startswith("DEMO_DUP_")}
    assert len(non_synthetic_ids) >= 20
    assert non_synthetic_ids <= val_ids, "All non-synthetic batch review_ids must come from v1_opspam/val"


def test_task59_video_metadata_and_local_mp4_sha256_match() -> None:
    readme = README_MD.read_text(encoding="utf-8")
    script = SCRIPT_MD.read_text(encoding="utf-8")
    m = re.search(r"SHA-256\s*\|\s*`([0-9a-f]{64})`", readme)
    assert m is not None, "README.md must record 64-hex SHA-256 for backup MP4"
    expected_sha = m.group(1)
    assert expected_sha in script, "KICH_BAN_DEMO_NHOM4_V1.md must match README.md MP4 SHA-256"

    if VIDEO_MP4.exists():
        assert VIDEO_MP4.stat().st_size > 100_000, "Backup MP4 must be > 100 KB"
        actual_sha = _sha256_file(VIDEO_MP4)
        assert actual_sha == expected_sha, f"MP4 SHA-256 mismatch: {actual_sha} != {expected_sha}"
