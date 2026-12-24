"""Automated verification tests for the shared Kaggle template notebook (Task 16)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from src.eval import LOG_COLUMNS
from src.paths import SOURCE_CODE

TEMPLATE_NB = SOURCE_CODE / "kaggle" / "_mau.ipynb"


def _load_nb() -> dict:
    assert TEMPLATE_NB.exists(), f"Missing Kaggle template notebook: {TEMPLATE_NB}"
    return json.loads(TEMPLATE_NB.read_text(encoding="utf-8"))


def _collect_stream_outputs(nb: dict) -> str:
    chunks: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                chunks.append("".join(out.get("text", [])))
    return "\n".join(chunks)


def test_kaggle_template_structure_and_executed_outputs() -> None:
    nb = _load_nb()
    assert nb.get("nbformat") == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"_mau.ipynb#code_{idx}")
        assert cell.get("execution_count") is not None, f"Code cell {idx} was not executed"
        outs = cell.get("outputs", [])
        assert len(outs) > 0, f"Code cell {idx} has no saved output"
        errors = [o for o in outs if o.get("output_type") == "error"]
        assert not errors, f"Code cell {idx} recorded execution error: {errors}"


def test_kaggle_template_provenance_resume_and_guardrails_in_outputs() -> None:
    nb = _load_nb()
    out_text = _collect_stream_outputs(nb)

    # Seed & local src integration
    assert "SRC_AVAILABLE=True" in out_text
    assert "Seed áp dụng: 317" in out_text

    # Direct integration with Task 13 src.eval.log_run & 17-column schema
    assert "src.eval.log_run (17 cột khớp LOG_COLUMNS)" in out_text

    # SHA-256 checkpoint lock & OOF/val prediction export
    assert re.search(r"\[SHA-256\] best_checkpoint\.pt = [0-9a-f]{64}", out_text)
    assert "_val_preds.parquet" in out_text
    assert "_oof_preds.parquet" in out_text

    # 2-session auto-resume proof
    assert "[SESSION_A | FRESH START]" in out_text
    assert "[SESSION_B | RESUME]" in out_text
    assert "[RESUME OK] Lịch sử nối liền mạch [1, 2, 3, 4]" in out_text

    # Anti-leakage guardrails
    assert "[GUARDRAIL OK] Đã chặn đọc split 'test' bằng PermissionError." in out_text
    assert "[GUARDRAIL OK] Đã chặn rò nhãn text_meta trên Tầng 1 bằng ValueError." in out_text


def test_kaggle_template_schema_matches_eval_log_columns_and_no_abs_paths() -> None:
    raw = TEMPLATE_NB.read_text(encoding="utf-8")
    assert "C:\\Users" not in raw and "E:\\UIT" not in raw and "e:\\UIT" not in raw

    nb = _load_nb()
    all_code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
    match = re.search(r"NHAT_KY_COLS\s*=\s*(\[[^\]]+\])", all_code, re.DOTALL)
    assert match is not None, "NHAT_KY_COLS not found in _mau.ipynb"
    nb_cols = ast.literal_eval(match.group(1))
    assert nb_cols == list(LOG_COLUMNS), f"Notebook columns {nb_cols} != src.eval.LOG_COLUMNS {LOG_COLUMNS}"
