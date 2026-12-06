"""Build and execute Task 32 v1 Optuna + 5-fold OOF notebook (`ID_32_t2_ml_dl_optuna.ipynb`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jupyter_client
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "03_SourceCode" / "notebooks" / "ID_32_t2_ml_dl_optuna.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}

    cells = [
        nbf.v4.new_markdown_cell(
            """# [Task 32 — Bản v1] Tái lập hoàn chỉnh Tầng 2 (ML/DL) & Tinh chỉnh Optuna trên `v1_opspam` & `v1_deception`

- **Người thực hiện:** Khánh (`TPESampler(seed=317)`)
- **Module chuẩn hóa:** [`03_SourceCode/src/models/tier2/tune_v1.py`](../src/models/tier2/tune_v1.py)
- **Báo cáo đầy đủ:** [`06_Results/b6_mo_hinh/ID_32_t2_tai_lap_va_optuna.md`](../../06_Results/b6_mo_hinh/ID_32_t2_tai_lap_va_optuna.md)
- **Nguyên tắc bắt buộc (`06/12/2026`, `KE_HOACH_DOI_DU_LIEU_T2.md`, `[32]`):**
  1. Hai benchmark tách biệt hoàn toàn: **`v1_opspam`** (`959 train / 319 val`) và **`v1_deception`** (`1.701 train / 566 val`), tuyệt đối không gộp train và không mở `test.parquet`.
  2. **100% thuần văn bản (`feature_mode="text_only"`)** qua `src.serve.preprocess.preprocess`; không dùng `polarity` hay metadata S1 làm đặc trưng.
  3. Optuna `50 trials` cho `#2a`, `#2b`, `#4`, `#6` và search tinh chỉnh cho `#3` (12 trials), `#5` (20 trials); lưu toàn bộ bảng trial, quét $t^*_{\\text{OOF}}$, đối chiếu 4-fold `ott_fold` sạch (`N=1.278`), cross-domain `restaurant+doctor` (`N=191`), và khóa SHA-256 vào `checkpoint_lock.json` để bàn giao Top-2 cho **Task 39**."""
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Thiết lập môi trường, Seed `317` & Kiểm chứng chống rò rỉ `load_v1_tier2_split`"
        ),
        nbf.v4.new_code_cell(
            """from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import sklearn
import torch
from IPython.display import Image, display


def _find_src_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    candidates = [cur, *cur.parents, *[p / "ds317-nhom4" for p in (cur, *cur.parents)]]
    for cand in candidates:
        src_dir = cand / "03_SourceCode"
        if (src_dir / "src" / "paths.py").exists():
            return src_dir
    raise FileNotFoundError("Khong tim thay 03_SourceCode/src/paths.py.")


SRC_DIR = _find_src_root()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.config import seed as cfg_seed
from src.eval import evaluate
from src.models.tier2 import (
    HybridCalibratedSVCClassifier,
    InductiveAttrClassifier,
    load_v1_tier2_split,
    make_prediction_frame,
    sha256_file,
)
from src.models.tier2.tune_v1 import LOCK_PATH, OUT_DIR, run_task32_v1
from src.paths import MODEL, RESULTS, ROOT

SEED = cfg_seed()
assert SEED == 317
FORCE_RETRAIN = False

print(f"Python / PyTorch / sklearn / optuna : {sys.version.split()[0]} / {torch.__version__} / {sklearn.__version__} / {optuna.__version__}")
print(f"Repo ROOT basename                  : {ROOT.name} | SEED={SEED}")
print(f"Task 32 v1 output dir               : {OUT_DIR.relative_to(ROOT).as_posix()}")

for b in ("v1_opspam", "v1_deception"):
    try:
        load_v1_tier2_split(b, "test", allow_test=False)
        raise AssertionError(f"{b} test.parquet not blocked!")
    except PermissionError:
        pass
print("[ANTI-LEAKAGE OK] `load_v1_tier2_split(..., 'test')` chan PermissionError tren ca 2 benchmark.")"""
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Chạy hoặc nạp kết quả Optuna & 5-fold OOF (`tier2_task32_v1_summary.json`) + Live Check Top-2"
        ),
        nbf.v4.new_code_cell(
            """sum_path = OUT_DIR / "tier2_task32_v1_summary.json"
if FORCE_RETRAIN or not sum_path.exists():
    summary = run_task32_v1(write_log=True, verbose=True)
else:
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    print(f"Loaded precomputed Task 32 v1 summary: {sum_path.relative_to(ROOT).as_posix()}")

# Live re-verification of winning Top-1 (#2a SVC) & Top-2 (#6 Attr-Attn) configs on val + polarity invariance
for bench in ("v1_opspam", "v1_deception"):
    _, pre_tr, _ = load_v1_tier2_split(bench, "train")
    _, pre_va, _ = load_v1_tier2_split(bench, "val")

    p2a = summary[bench]["models"]["pp2a_hybrid_svc"]["best_params"]
    clf_2a = HybridCalibratedSVCClassifier(
        feature_mode="text_only",
        C=float(p2a["C"]),
        dense_weight=float(p2a["dense_weight"]),
        class_weight=None if p2a.get("class_weight") in (None, "None") else str(p2a["class_weight"]),
        max_iter=5000,
        cal_cv=int(p2a["cal_cv"]),
        cal_method=str(p2a["cal_method"]),
        word_ngram_max=int(p2a["word_ngram_max"]),
        word_min_df=int(p2a["word_min_df"]),
        char_min_df=int(p2a["char_min_df"]),
        seed=SEED,
    ).fit(pre_tr["text_clean"], pre_tr["y_t2"])
    gi2a = list(clf_2a.classes_).index("Gia")
    pv_2a = clf_2a.predict_proba(pre_va["text_clean"])[:, gi2a]
    ev_2a = evaluate(make_prediction_frame(pre_va, pv_2a), pos_label="Gia", neg_label="That")

    p6 = summary[bench]["models"]["pp6_inductive_attr"]["best_params"]
    clf_6 = InductiveAttrClassifier(
        feature_mode="text_only",
        lex_svd_dim=int(p6["lex_svd_dim"]),
        hidden_dim=int(p6["hidden_dim"]),
        dropout=float(p6["dropout"]),
        lr=float(p6["lr"]),
        batch_size=int(p6["batch_size"]),
        epochs=int(p6["epochs"]),
        focal_gamma=float(p6["focal_gamma"]),
        pos_weight=float(p6["pos_weight"]),
        weight_decay=float(p6["weight_decay"]),
        seed=SEED,
    ).fit(pre_tr["text_clean"], pre_tr["y_t2"])
    gi6 = list(clf_6.classes_).index("Gia")
    pv_6 = clf_6.predict_proba(pre_va["text_clean"])[:, gi6]
    ev_6 = evaluate(make_prediction_frame(pre_va, pv_6), pos_label="Gia", neg_label="That")
    bw = clf_6.model.last_branch_weights_.mean(dim=0).detach().cpu().numpy()

    alt_va = pre_va[["text_clean", "polarity"]].copy()
    alt_va["polarity"] = alt_va["polarity"].iloc[::-1].to_numpy()
    assert np.allclose(pv_2a, clf_2a.predict_proba(alt_va["text_clean"])[:, gi2a], atol=1e-12)
    assert np.allclose(pv_6, clf_6.predict_proba(alt_va["text_clean"])[:, gi6], atol=1e-7)

    print(
        f"[LIVE RE-VERIFY {bench}] #2a SVC Macro-F1={ev_2a['Macro-F1']:.4f} (PR-AUC={ev_2a['PR-AUC']:.4f}) | "
        f"#6 AttrAttn Macro-F1={ev_6['Macro-F1']:.4f} (FPR={ev_6['FPR_to_oan']:.2%}, w_lex={bw[0]:.3f}, w_psy={bw[1]:.3f}) | Zero-leak polarity OK"
    )"""
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Lịch sử tìm kiếm Optuna (`TPESampler seed=317`) & Biểu đồ hội tụ"
        ),
        nbf.v4.new_code_cell(
            """for bench in ("v1_opspam", "v1_deception"):
    print(f"\\n=== TOP 3 TRIALS MOI MO HINH ({bench}) ===")
    for suf in ("pp2a_svc", "pp2b_lgbm", "pp4_stacking", "pp6_attr", "pp3_posatt", "pp5_cnn_lstm"):
        df_tr = pd.read_csv(OUT_DIR / f"optuna_trials_v1_{bench}_{suf}.csv")
        print(f"--- {bench} | {suf} (n_trials={len(df_tr)}) ---")
        display(df_tr.sort_values("macro_f1", ascending=False).head(3).round(5))

fig_opt = OUT_DIR / "t32_v1_optuna_diagnostics.png"
if fig_opt.exists():
    display(Image(filename=str(fig_opt)))"""
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Bảng tổng hợp hiệu năng `v1_opspam` & `v1_deception`, Bootstrap `CI95` vs T14 & Top-2 cho Task 39"
        ),
        nbf.v4.new_code_cell(
            """val_df = pd.read_csv(OUT_DIR / "t32_v1_val_summary.csv")
boot_df = pd.read_csv(OUT_DIR / "t32_v1_bootstrap_vs_t14.csv")

for bench in ("v1_opspam", "v1_deception"):
    print(f"\\n=== BANG HIEU NANG VAL ({bench}) ===")
    display(val_df[val_df["benchmark"] == bench].sort_values("Val_MacroF1", ascending=False).round(5))

print("\\n=== BOOTSTRAP PHAN TANG CI95 (B=2000, seed=317) VS TASK 14 TF-IDF+LR(text_only) ===")
display(boot_df.round(5))

for bench in ("v1_opspam", "v1_deception"):
    print(f"Top-2 ban giao Task 39 ({bench}):", [(r["rank"], r["model_key"], round(r["val_macro_f1"], 5)) for r in summary[bench]["top2_for_task39"]])

fig_cmp = OUT_DIR / "t32_v1_model_comparison.png"
if fig_cmp.exists():
    display(Image(filename=str(fig_cmp)))"""
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Đối chiếu 4-fold `ott_fold` sạch (`N=1,278`), Cross-Domain (`Rest+Doc N=191`), SHA-256 Lock & Nhật ký"
        ),
        nbf.v4.new_code_cell(
            """cd_df = pd.read_csv(OUT_DIR / "t32_v1_ott4fold_and_cross_domain.csv")
print("=== OTT 4-FOLD TRAIN+VAL SACH (N=1,278) & CROSS-DOMAIN REST+DOC (N=191) ===")
display(cd_df.sort_values("cd_rest_doc_191_f1", ascending=False).round(5))

lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
v1_locks = {k: v for k, v in lock_doc.items() if k.startswith("t32_v1_")}
verified = 0
for k, meta in v1_locks.items():
    p_ckpt = ROOT / meta["checkpoint_file"]
    assert p_ckpt.exists(), f"Missing {p_ckpt}"
    assert sha256_file(p_ckpt) == meta["checkpoint_sha256"], f"SHA mismatch {k}"
    verified += 1
print(f"[LOCK OK] Xac thuc SHA-256 thanh cong {verified}/{len(v1_locks)} checkpoint v1 trong {LOCK_PATH.relative_to(ROOT).as_posix()}.")

log_df = pd.read_csv(RESULTS / "nhat_ky_thuc_nghiem.csv")
t32_logs = log_df[log_df["run_id"].astype(str).str.startswith("T32_v1_")]
print(f"So dong T32_v1_* trong nhat_ky_thuc_nghiem.csv: {len(t32_logs)} (ky vong: 26)")
assert len(t32_logs) == 26
display(t32_logs[["run_id", "nguoi", "buoc", "phien_ban_du_lieu", "tap_danh_gia", "macro_f1", "seed"]].head(14))"""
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
