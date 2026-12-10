"""Task 53: tính trước dự đoán từng review val cho phần Tương tác của trang Làm giàu.

- Mô hình: M2 HistGBDT trên [TF-IDF-SVD(128) + E], gọi đúng hàm `_fit_predict_one` của task 37
  (`07_task37_danh_gia_b5_v1.py`), cùng TF-IDF/SVD(random_state=317) và tiền xử lý.
  M2 là họ duy nhất mà làm giàu có Δ CI95 > 0 (Tầng 1); M4/M5 cần file OOF không có trên máy.
- Ngữ cảnh: Tầng 1 D0 so với D1 (+E_Nhóm 6 cột sạch); Tầng 2 D0 so với D3 (+E_Nhóm +E_HQ).
- HistGBDT tất định trên máy này (task 37 báo std = 0 qua 5 seed) nên chỉ fit seed đầu (2026).
- Kiểm khớp: Macro-F1 tính lại phải khớp `t37_v1_summary.csv` (sai lệch <= 1e-4), lệch thì dừng.
- Không mở test.parquet. Không lưu văn bản review (trang demo nối văn bản từ split val lúc chạy).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.data.split import load_split
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS
from src.serve.preprocess import preprocess_text_series

_spec = importlib.util.spec_from_file_location("t37", Path(__file__).with_name("07_task37_danh_gia_b5_v1.py"))
t37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t37)  # type: ignore[union-attr]

OUT_DIR = RESULTS / "b5_phan_tich_lam_giau" / "demo_task53"
T37_SUMMARY = RESULTS / "b5_phan_tich_lam_giau" / "raw_vs_enriched" / "t37_v1_summary.csv"
MODEL_KEY = "M2_ML_LightGBM"
TOL = 1e-4


def _scopes() -> list[dict]:
    op_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    op_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    dec_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)
    dec_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)
    s2 = lambda d, s: d[d["source"] == s].copy().reset_index(drop=True)
    return [
        dict(scope="T1_S2_v1_opspam", tang="T1", tr=s2(op_tr, "S2"), va=s2(op_va, "S2"),
             target="y_t1", pos="AI", ctx="D1_E_Nhom"),
        dict(scope="T2_v1_opspam", tang="T2", tr=s2(op_tr, "S1"), va=s2(op_va, "S1"),
             target="y_t2", pos="Gia", ctx="D3_E_Nhom_E_HQ"),
        dict(scope="T2_v1_deception", tang="T2", tr=dec_tr, va=dec_va,
             target="y_t2", pos="Gia", ctx="D3_E_Nhom_E_HQ"),
    ]


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = t37._load_stability_seeds()[0]
    e_nhom_all = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet")
    e_hq_all = pd.read_parquet(ENRICHED_DATA / "e_hq.parquet")
    ref = pd.read_csv(T37_SUMMARY)

    frames, checks = [], []
    for sc in _scopes():
        tr, va = sc["tr"], sc["va"]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
        X_tr_tfidf = vec.fit_transform(preprocess_text_series(tr["text"]))
        X_va_tfidf = vec.transform(preprocess_text_series(va["text"]))
        n_comp = min(128, X_tr_tfidf.shape[1] - 1, len(tr) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=317)
        X_tr_svd = svd.fit_transform(X_tr_tfidf)
        X_va_svd = svd.transform(X_va_tfidf)
        y_tr_bin = (tr[sc["target"]].to_numpy() == sc["pos"]).astype(int)
        y_va_bin = (va[sc["target"]].to_numpy() == sc["pos"]).astype(int)

        def _enrich(df_all: pd.DataFrame, cols: list[str], split: str, base: pd.DataFrame) -> np.ndarray:
            sub = df_all[(df_all["pham_vi"] == sc["scope"]) & (df_all["split"] == split)]
            return t37._align_enrich(base, sub, cols)

        cols = list(t37.E_NHOM_CLEAN_COLS)
        E_tr = _enrich(e_nhom_all, cols, "train", tr)
        E_va = _enrich(e_nhom_all, cols, "val", va)
        if sc["tang"] == "T2":
            E_tr = np.hstack([E_tr, _enrich(e_hq_all, t37.E_HQ_COLS, "train", tr)])
            E_va = np.hstack([E_va, _enrich(e_hq_all, t37.E_HQ_COLS, "val", va)])
            cols = cols + list(t37.E_HQ_COLS)

        dummy_tr, dummy_va = np.zeros(len(tr)), np.zeros(len(va))
        probs = {}
        for ctx, (etr, eva) in {"D0_Raw": (None, None), sc["ctx"]: (E_tr, E_va)}.items():
            probs[ctx] = t37._fit_predict_one(
                MODEL_KEY, seed, X_tr_tfidf, X_va_tfidf, X_tr_svd, X_va_svd,
                dummy_tr, dummy_va, dummy_tr, dummy_va, etr, eva, y_tr_bin,
            )
            f1 = t37._macro_f1_bin(y_va_bin, probs[ctx])
            row = ref[(ref["scope"] == sc["scope"]) & (ref["model_key"] == MODEL_KEY) & (ref["context"] == ctx)]
            f1_ref = float(row["Macro_F1_mean"].iloc[0])
            checks.append(dict(scope=sc["scope"], context=ctx, macro_f1_tinh_lai=f1, macro_f1_t37=f1_ref,
                               lech=abs(f1 - f1_ref)))
            print(f"{sc['scope']:16s} {ctx:15s} F1={f1:.5f} t37={f1_ref:.5f}", flush=True)
            if abs(f1 - f1_ref) > TOL:
                raise SystemExit(f"Lệch task 37 ở {sc['scope']} {ctx}: {f1:.5f} vs {f1_ref:.5f}")

        # Phân vị (hạng giữa, đúng cả với cột nhị phân như iqr_len_flag) so với train cùng phạm vi
        def _mid_rank(tr_col: np.ndarray, va_col: np.ndarray) -> np.ndarray:
            srt = np.sort(tr_col)
            lo = np.searchsorted(srt, va_col, side="left")
            hi = np.searchsorted(srt, va_col, side="right")
            return (lo + hi) / (2.0 * len(srt))

        pct = np.column_stack([_mid_rank(E_tr[:, j], E_va[:, j]) for j in range(E_tr.shape[1])])
        out = pd.DataFrame({
            "scope": sc["scope"],
            "tang": sc["tang"],
            "review_id": va["review_id"].to_numpy(),
            "y_true": va[sc["target"]].to_numpy(),
            "pos_label": sc["pos"],
            "ctx_lam_giau": sc["ctx"],
            "p_D0": probs["D0_Raw"],
            "p_lam_giau": probs[sc["ctx"]],
        })
        for j, c in enumerate(cols):
            out[c] = E_va[:, j]
            out[f"pct_{c}"] = pct[:, j]
        out["dung_D0"] = (out["p_D0"] >= 0.5).astype(int) == y_va_bin
        out["dung_lam_giau"] = (out["p_lam_giau"] >= 0.5).astype(int) == y_va_bin
        out["doi_du_doan"] = (out["p_D0"] >= 0.5) != (out["p_lam_giau"] >= 0.5)
        frames.append(out)

    res = pd.concat(frames, ignore_index=True)
    res.to_parquet(OUT_DIR / "t53_du_doan_tung_review_val.parquet", index=False)
    pd.DataFrame(checks).to_csv(OUT_DIR / "t53_kiem_khop_task37.csv", index=False)
    meta = {
        "task": 53,
        "model_key": MODEL_KEY,
        "seed": seed,
        "nguon_ham": "03_SourceCode/scripts/07_task37_danh_gia_b5_v1.py::_fit_predict_one",
        "nguong": 0.5,
        "khong_mo_test": True,
        "khong_luu_van_ban": True,
        "so_dong": {k: int(v) for k, v in res.groupby("scope").size().items()},
        "so_doi_du_doan": {k: int(v) for k, v in res.groupby("scope")["doi_du_doan"].sum().items()},
        "lech_toi_da_vs_t37": float(pd.DataFrame(checks)["lech"].max()),
        "giay": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "t53_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
