"""Build, execute, and verify Task 39 v1 5-seed stability notebook (`ID_39_t2_mldl_5seed.ipynb`)."""
from __future__ import annotations

import sys
from pathlib import Path

import jupyter_client
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "03_SourceCode" / "notebooks" / "ID_39_t2_mldl_5seed.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}

    cells = [
        nbf.v4.new_markdown_cell(
            """# [Task 39 — Bản v1] Kiểm định ổn định 5 seed (`2026–2030`) cho Top-2 Tầng 2 ML/DL trên `v1_opspam` & `v1_deception`

- **Người thực hiện:** Khánh (`seeds = [2026, 2027, 2028, 2029, 2030]`)
- **Script chuẩn hóa:** [`03_SourceCode/scripts/05_t2_mldl_5seed.py`](../scripts/05_t2_mldl_5seed.py)
- **Báo cáo đầy đủ:** [`06_Results/b6_mo_hinh/ID_39_t2_mldl_5seed.md`](../../06_Results/b6_mo_hinh/ID_39_t2_mldl_5seed.md)
- **Top-2 chọn tự động từ Task 32 (`val`, `text_only`, `PRE_REGISTRATION.md`):**
  1. **Top-1 (`v1_opspam` & `v1_deception`):** **`PP #2a Hybrid CalibLinearSVC`**
  2. **Top-2 (`v1_opspam` & `v1_deception`):** **`PP #6 Inductive Attr-Attn DL`**
- **Quy tắc dữ liệu:** Hai benchmark chạy hoàn toàn độc lập (`959 train -> 319 val` trên `v1_opspam`; `1,701 train -> 566 val` trên `v1_deception`), thuần văn bản 100% (`feature_mode="text_only"`), tuyệt đối không mở `test.parquet`."""
        ),
        nbf.v4.new_markdown_cell("## 1. Kiểm tra Seed `[2026..2030]`, Anti-Leakage `test.parquet` & Xác thực 20 Checkpoint SHA-256"),
        nbf.v4.new_code_cell(
            """from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

here = Path.cwd().resolve()
for cand in [here, *here.parents, *[p / "ds317-nhom4" for p in (here, *here.parents)]]:
    if (cand / "03_SourceCode" / "src" / "paths.py").exists():
        if str(cand / "03_SourceCode") not in sys.path:
            sys.path.insert(0, str(cand / "03_SourceCode"))
        break

from src.config import stability_seeds
from src.models.tier2 import load_v1_tier2_split, sha256_file
from src.paths import MODEL, RESULTS, ROOT

SEEDS = stability_seeds()
assert SEEDS == [2026, 2027, 2028, 2029, 2030]
OUT_DIR = RESULTS / "b6_mo_hinh" / "id39_outputs"
LOCK_PATH = MODEL / "tier2" / "stability_5seed_lock.json"

for b in ("v1_opspam", "v1_deception"):
    try:
        load_v1_tier2_split(b, "test", allow_test=False)
        raise AssertionError(f"{b} test.parquet not blocked!")
    except PermissionError:
        pass
print(f"[ANTI-LEAKAGE OK] Seeds={SEEDS} | `test.parquet` chan tren ca 2 benchmark.")

lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
verified = 0
for key, meta in lock_doc.items():
    ckpt = ROOT / meta["checkpoint_file"]
    assert ckpt.exists(), f"Missing {ckpt}"
    assert sha256_file(ckpt) == meta["checkpoint_sha256"], f"SHA mismatch {key}"
    verified += 1
print(f"[LOCK OK] Xac thuc SHA-256 thanh cong {verified}/{len(lock_doc)} checkpoint 5-seed.")"""
        ),
        nbf.v4.new_markdown_cell("## 2. Chi tiết 20 lượt chạy từng Seed (`2026–2030`) & Bảng ổn định `Mean ± Std [Min, Max]`"),
        nbf.v4.new_code_cell(
            """per_seed_df = pd.read_csv(OUT_DIR / "t39_v1_per_seed_metrics.csv")
summary_df = pd.read_csv(OUT_DIR / "t39_v1_stability_summary.csv")

print("=== CHI TIET 20 LUOT CHAY (2 BENCHMARK x TOP-2 x 5 SEEDS) ===")
display(
    per_seed_df[
        ["benchmark", "model_key", "seed", "Macro-F1", "F1_Gia", "F1_That", "Balanced Acc", "PR-AUC", "ROC-AUC", "FPR_to_oan", "ECE", "elapsed_sec"]
    ].round(5)
)

print("\\n=== BANG ON DINH 5 SEED (MEAN +- STD [MIN, MAX]) & ENSEMBLE VS TASK 14 ===")
cols_show = [
    "benchmark", "model_key", "MacroF1_fmt", "F1_Gia_fmt", "F1_That_fmt",
    "PR_AUC_mean", "FPR_mean", "ens_MacroF1", "dMacroF1_vs_T14", "CI95_low", "CI95_high", "Sig_vs_T14", "rep_seed"
]
display(summary_df[cols_show].round(5))"""
        ),
        nbf.v4.new_markdown_cell("## 3. Tách lỗi `domain / polarity` cho Ensemble 5-Seed, Biểu đồ ổn định & Nhật ký Thực nghiệm"),
        nbf.v4.new_code_cell(
            """sum_json = json.loads((OUT_DIR / "t39_v1_summary.json").read_text(encoding="utf-8"))
slice_rows = []
for b, bdoc in sum_json["benchmarks"].items():
    for mk, cdoc in bdoc["candidates"].items():
        dom = cdoc["by_domain_ens"]
        pol = cdoc["by_polarity_ens"]
        row = {
            "benchmark": b,
            "model_key": mk,
            "ens_MacroF1": round(cdoc["ensemble_val"]["Macro-F1"], 4),
            "neg_F1": round(pol["neg"]["Macro-F1"], 4),
            "pos_F1": round(pol["pos"]["Macro-F1"], 4),
        }
        for dk, dv in dom.items():
            row[f"dom_{dk}"] = round(dv["Macro-F1"], 4)
        slice_rows.append(row)
print("=== TACH LOI ENSEMBLE 5-SEED THEO DOMAIN & POLARITY ===")
display(pd.DataFrame(slice_rows))

fig_path = OUT_DIR / "t39_v1_5seed_stability.png"
if fig_path.exists():
    display(Image(filename=str(fig_path)))

log_df = pd.read_csv(RESULTS / "nhat_ky_thuc_nghiem.csv")
t39_logs = log_df[log_df["run_id"].astype(str).str.startswith("T39_v1_")]
print(f"So dong T39_v1_* trong nhat_ky_thuc_nghiem.csv: {len(t39_logs)} (ky vong: 4)")
assert len(t39_logs) == 4
display(t39_logs[["run_id", "nguoi", "buoc", "phien_ban_du_lieu", "macro_f1", "seed", "checkpoint_sha256"]])"""
        ),
    ]
    nb["cells"] = cells
    return nb


def execute_notebook(nb: nbf.NotebookNode, cwd: Path) -> nbf.NotebookNode:
    km, kc = jupyter_client.manager.start_new_kernel(kernel_name="python3", cwd=str(cwd))
    try:
        exec_cnt = 0
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            exec_cnt += 1
            cell.outputs = []
            cell.execution_count = exec_cnt
            msg_id = kc.execute(cell.source)
            while True:
                msg = kc.get_iopub_msg(timeout=180)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["header"]["msg_type"]
                content = msg["content"]
                if mtype == "status" and content.get("execution_state") == "idle":
                    break
                if mtype == "stream":
                    cell.outputs.append(nbf.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif mtype == "display_data":
                    cell.outputs.append(nbf.v4.new_output("display_data", data=content["data"], metadata=content.get("metadata", {})))
                elif mtype == "execute_result":
                    cell.outputs.append(
                        nbf.v4.new_output(
                            "execute_result",
                            data=content["data"],
                            metadata=content.get("metadata", {}),
                            execution_count=content.get("execution_count", exec_cnt),
                        )
                    )
                elif mtype == "error":
                    tb = "\n".join(content.get("traceback", []))
                    raise RuntimeError(f"Cell [{idx}] failed: {content.get('ename')}: {content.get('evalue')}\n{tb}")
            reply = kc.get_shell_msg(timeout=60)
            if reply["content"].get("status") != "ok":
                raise RuntimeError(f"Cell [{idx}] shell error: {reply['content']}")
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    return nb


def main() -> int:
    nb = build_notebook()
    executed = execute_notebook(nb, cwd=NB_PATH.parent)
    nbf.write(executed, NB_PATH)
    print(f"OK: Executed and saved {NB_PATH} ({len(executed.cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
