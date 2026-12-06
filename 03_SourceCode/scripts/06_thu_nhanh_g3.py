"""Task 31 (bản v1) bước 1 — thử nhanh Δ Macro-F1 trên val bằng ``run_contexts``, seed 317, LightGBM.

Chạy sau 05_thu_nhanh_lam_giau.py:
    $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/06_thu_nhanh_g3.py

Raw thuần văn bản (LightGBM không nhận văn bản thô nên Raw là một cột điểm văn bản):
- ``txt_score`` = xác suất lớp dương của TF-IDF + LR (công thức baseline task 13 cho Tầng 1, task 14 cho Tầng 2),
  OOF theo fold trên train; val chấm bằng mô hình fit toàn train. Dòng sinh U5 chấm bằng mô hình của fold chứa dòng gốc.
- Không còn cột metadata (bản v0 có 6 cột meta S1; v1 bỏ).
Tầng 1: chỉ S2 (train S2, chấm val S2). Tầng 2: OpSpam và Deception, đo riêng.

Đối chứng chạy kèm (PRE_REG §3.3): xáo trộn cột mới giữa các dòng (ngang) và nhân bản dòng gốc (dọc).
CI95: bootstrap ghép cặp theo dòng phân tầng (Tầng 2: entity × y_t2 × polarity cho OpSpam, domain × y_t2 × polarity
cho Deception; Tầng 1: category_raw × y_t1), B = 2000, seed 317, truyền ``strata_col`` vào ``run_contexts`` (task 30 v1).
Script fit lại đúng cấu hình đó để giữ dự đoán val (so U5 với nhân bản), có ``assert`` Macro-F1 và CI khớp runner.
U1, U2 lấy từ ``e_nhom.parquet``, ``e_hq.parquet`` của task 30; "U2 tạm" là bản script 05 tự tính, để đối chiếu.
Đây là thử nhanh 1 seed; G3 chính thức (5 seed 2026–2030) thuộc task 38.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed  # noqa: E402
from src.data.columns import model_input  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.enrich import run_contexts  # noqa: E402
from src.enrich.features import CLUSTER_CONTINUOUS_COLS, E_HQ_POLARITY_COLS  # noqa: E402
from src.enrich.runner import _align_features, _predict_pos_proba  # noqa: E402
from src.eval import bootstrap_ci, evaluate  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = seed()
OUT = RESULTS / "h1_nang_cao" / "thu_nhanh"
E = ENRICHED_DATA
U1_T1 = list(CLUSTER_CONTINUOUS_COLS)
U1_T2 = U1_T1 + ["cluster_fake_rate_km", "cluster_fake_rate_gmm"]
U2_COLS = list(E_HQ_POLARITY_COLS)
STRATA = {"T1": ("category_raw", "y_t1"), "v1_opspam": ("entity", "y_t2", "polarity"),
          "v1_deception": ("domain", "y_t2", "polarity")}
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def clean(df):
    return preprocess_text_series(model_input(df)["text"]).reset_index(drop=True)


def t1_lr():  # baseline task 13 (build_t1_pipeline)
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=SEED))])


def txt_score(tr, va, extra, target, pos, make):
    """OOF trên train; val từ mô hình toàn train; extra (dòng sinh) từ mô hình của fold chứa dòng gốc."""
    t_tr, t_va = clean(tr), clean(va)
    ex_t = {k: clean(v) for k, v in extra.items()}
    oof = np.zeros(len(tr))
    ex = {k: np.zeros(len(v)) for k, v in extra.items()}
    for f in sorted(tr["fold"].unique()):
        fit = (tr["fold"] != f).to_numpy()
        m = make().fit(t_tr[fit], tr.loc[fit, target])
        j = list(m.classes_).index(pos)
        oof[~fit] = m.predict_proba(t_tr[~fit])[:, j]
        for k, v in extra.items():
            r = (v["fold"] == f).to_numpy()
            if r.any():
                ex[k][r] = m.predict_proba(ex_t[k][r])[:, j]
    m = make().fit(t_tr, tr[target])
    return oof, m.predict_proba(t_va)[:, list(m.classes_).index(pos)], ex


def lgbm(s):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=s, n_jobs=1, verbose=-1)


def spec(df, cols):
    return {"train": df[df["split"] == "train"], "val": df[df["split"] == "val"], "cols": list(cols)}


def shuffled(df, cols):
    """Đối chứng xáo trộn: hoán vị giá trị các cột mới giữa các dòng, riêng trong train và trong val (seed 317)."""
    rng = np.random.default_rng(SEED)
    out = df.copy()
    for sp in ("train", "val"):
        idx = np.flatnonzero((out["split"] == sp).to_numpy())
        perm = rng.permutation(idx)
        out.iloc[idx, [out.columns.get_loc(c) for c in cols]] = df.iloc[perm][list(cols)].to_numpy()
    return out


def stratified_ci(base, ctx, tang, strata_cols, pos, neg):
    """Fit lại đúng như run_contexts (cùng seed, n_jobs=1 nên tất định) để có dự đoán val, rồi bootstrap phân tầng."""
    tr, va, bc, tgt = base["train_df"], base["val_df"], base["base_cols"], base["target_col"]
    preds = {}
    for name, sp in ctx.items():
        e_tr, e_va, cols, extra = (None, None, [], None) if sp is None else (sp.get("train"), sp.get("val"), sp.get("cols", []), sp.get("extra_train_df"))
        trc = pd.concat([tr, extra], ignore_index=True) if extra is not None else tr
        m = lgbm(SEED).fit(_align_features(trc, e_tr, bc, cols), trc[tgt].to_numpy())
        p = _predict_pos_proba(m, _align_features(va, e_va, bc, cols), pos)
        preds[name] = va[["review_id", *strata_cols]].assign(y_true=va[tgt].to_numpy(), p=p)
    ref = next(iter(ctx))
    rows = []
    for name, pr in preds.items():
        f1 = evaluate(pr, pos_label=pos, neg_label=neg)["Macro-F1"]
        r = {"tang": tang, "context": name, "macro_f1": float(f1)}
        if name != ref:
            b = bootstrap_ci(pr, preds[ref], strata_col=list(strata_cols), pos_label=pos, n_boot=2000, seed=317)
            r.update(delta_vs_raw=float(f1 - evaluate(preds[ref], pos_label=pos, neg_label=neg)["Macro-F1"]),
                     ci_low=float(b["ci_low"]), ci_high=float(b["ci_high"]), ci_khong_chua_0=bool(b["ci_low"] > 0 or b["ci_high"] < 0))
        rows.append(r)
    return pd.DataFrame(rows), preds


e_nhom, e_hq = pd.read_parquet(E / "e_nhom.parquet"), pd.read_parquet(E / "e_hq.parquet")
tables, meta = {}, {"seed": SEED, "model": "LGBMClassifier(n_estimators=300, lr=0.05, num_leaves=31, subsample=0.8, colsample=0.8, n_jobs=1)",
                    "bootstrap": "ghép cặp, theo dòng phân tầng, B=2000, seed=317", "raw": "txt_score (TF-IDF + LR OOF), không metadata"}

for v in ["v1_opspam", "v1_deception"]:
    pdir = PROCESSED_DATA / v
    train, val = load_split("train", processed_dir=pdir), load_split("val", processed_dir=pdir)
    for d, s in ((train, "train"), (val, "val")):
        d["split"] = s
    res = []

    def take(tab, pham_vi, d, cols):
        c = tab[tab["pham_vi"] == pham_vi][["review_id", "split", *cols]]
        c = c[c["review_id"].isin(d["review_id"])].reset_index(drop=True)
        assert len(c) == len(d), f"{pham_vi} thiếu dòng"
        return c

    # -------------------------------------------------------------- Tầng 1 (chỉ S2, chỉ bộ opspam)
    if v == "v1_opspam":
        tr1 = train[train["source"] == "S2"].reset_index(drop=True)
        va1 = val[val["source"] == "S2"].reset_index(drop=True)
        tr1["txt_score"], va1["txt_score"], _ = txt_score(tr1, va1, {}, "y_t1", "AI", t1_lr)
        u3 = pd.read_parquet(E / "u3_lm_style_v1_opspam.parquet")
        U3 = [c for c in u3.columns if c not in ("review_id", "split")]
        u1 = take(e_nhom, "T1_S2_v1_opspam", pd.concat([tr1, va1]), U1_T1)
        U1_KHONG_DO_DAI = [c for c in U1_T1 if c not in ("len_log", "iqr_len_flag")]
        ctx1 = {"Raw": None, "+U1 E_Nhóm": spec(u1, U1_T1), "U1 xáo trộn (đối chứng)": spec(shuffled(u1, U1_T1), U1_T1),
                "U1 bỏ 2 cột độ dài (tách nguồn lợi)": spec(u1, U1_KHONG_DO_DAI),
                "+U3 E_LM_Style": spec(u3, U3), "U3 xáo trộn (đối chứng)": spec(shuffled(u3, U3), U3)}
        base1 = {"train_df": tr1, "val_df": va1, "base_cols": ["txt_score"], "target_col": "y_t1", "strata_col": list(STRATA["T1"])}
        r1 = run_contexts(base1, ctx1, lgbm, seeds=[SEED], tang="T1", nguoi="Lên", buoc="H1 - thử nhanh (task 31)")
        ci1, _ = stratified_ci(base1, ctx1, "T1 (S2)", STRATA["T1"], "AI", "Nguoi")
        res.append((r1["summary"], ci1))
        log(f"{v} Tầng 1 xong")

    # -------------------------------------------------------------- Tầng 2
    tr2 = train[train["source"] == "S1"].reset_index(drop=True)
    va2 = val[val["source"] == "S1"].reset_index(drop=True)
    aug = {k: pd.read_parquet(E / f"u5_aug_{k}_v1_opspam.parquet") for k in ("eda", "bt")} if v == "v1_opspam" else {}
    oof, vs, ex = txt_score(tr2, va2, aug, "y_t2", "Gia", lambda: build_tfidf_lr_text(seed_val=SEED))
    tr2["txt_score"], va2["txt_score"] = oof, vs
    both2 = pd.concat([tr2, va2])
    u1 = take(e_nhom, f"T2_{v}", both2, U1_T2)
    u2k = take(e_hq, f"T2_{v}", both2, U2_COLS)
    u2 = pd.read_parquet(E / f"u2_hoi_quy_cuc_tinh_{v}.parquet")
    u4 = pd.read_parquet(E / f"u4_sem_style_{v}.parquet")
    U2 = [c for c in u2.columns if c not in ("review_id", "split")]
    U4 = [c for c in u4.columns if c not in ("review_id", "split")]
    ctx2 = {"Raw": None}
    for name, short, df, cols in [("U1 E_Nhóm", "U1", u1, U1_T2), ("U2 E_HQ", "U2", u2k, U2_COLS),
                                  ("U2 tạm", "U2 tạm", u2, U2), ("U4 E_Sem_Style", "U4", u4, U4)]:
        ctx2[f"+{name}"] = spec(df, cols)
        ctx2[f"{short} xáo trộn (đối chứng)"] = spec(shuffled(df, cols), cols)
    meta[f"n_dong_sinh_{v}"] = {}
    for k, a in aug.items():
        a = a.copy()
        a["txt_score"] = ex[k]
        # Đối chứng nhân bản (PRE_REG §3.3.2): chép nguyên văn đúng các dòng gốc của những dòng sinh đã qua G2
        dup = tr2.set_index("review_id").loc[a["source_review_id"]].reset_index()
        ctx2[f"+U5 {k} (dọc)"] = {"train": None, "val": None, "cols": [], "extra_train_df": a}
        ctx2[f"Nhân bản {k} (đối chứng)"] = {"train": None, "val": None, "cols": [], "extra_train_df": dup}
        meta[f"n_dong_sinh_{v}"][k] = len(a)
    base2 = {"train_df": tr2, "val_df": va2, "base_cols": ["txt_score"], "target_col": "y_t2", "strata_col": list(STRATA[v])}
    r2 = run_contexts(base2, ctx2, lgbm, seeds=[SEED], tang="T2", nguoi="Lên", buoc="H1 - thử nhanh (task 31)")
    ci2, preds2 = stratified_ci(base2, ctx2, f"T2 ({v})", STRATA[v], "Gia", "That")
    for k in aug:  # U5 so với nhân bản, ghép cặp
        b = bootstrap_ci(preds2[f"+U5 {k} (dọc)"], preds2[f"Nhân bản {k} (đối chứng)"], strata_col=list(STRATA[v]),
                         pos_label="Gia", n_boot=2000, seed=317)
        meta[f"u5_{k}_vs_nhan_ban_{v}"] = {"delta": float(b["diff"]), "ci_low": float(b["ci_low"]),
                                           "ci_high": float(b["ci_high"]), "ci_khong_chua_0": bool(b["significant"])}
    res.append((r2["summary"], ci2))
    log(f"{v} Tầng 2 xong")

    rows = []
    for summ, ci in res:
        m = ci.merge(summ[["context", "macro_f1_mean", "delta_vs_ref", "ci_low", "ci_high", "fpr_mean"]], on="context", suffixes=("", "_runner"))
        assert np.allclose(m["macro_f1"], m["macro_f1_mean"]), "fit lại lệch run_contexts"
        k = m["delta_vs_raw"].notna()
        assert np.allclose(m.loc[k, "ci_low"], m.loc[k, "ci_low_runner"]) and np.allclose(m.loc[k, "ci_high"], m.loc[k, "ci_high_runner"]), "CI lệch run_contexts"
        rows.append(m.drop(columns=["macro_f1_mean", "delta_vs_ref", "ci_low_runner", "ci_high_runner"]))
    tab = pd.concat(rows, ignore_index=True)
    (OUT / v).mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / v / "g3_thu_nhanh_seed317.csv", index=False, encoding="utf-8")
    tables[v] = tab
    print(tab.to_string())


# ------------------------------------------------------------------ Bảng thử nhanh (G1, G2, G4 từ script 05 + G3 thử nhanh)
CAND = {  # mã -> (tầng, context G3, context xáo trộn/nhân bản, tên ứng viên ở G1/G4)
    "U1 (Tầng 1)": ("T1 (S2)", "+U1 E_Nhóm", "U1 xáo trộn (đối chứng)", "U1 (Tầng 1)"),
    "U3": ("T1 (S2)", "+U3 E_LM_Style", "U3 xáo trộn (đối chứng)", "U3"),
    "U1": ("T2", "+U1 E_Nhóm", "U1 xáo trộn (đối chứng)", "U1"),
    "U2": ("T2", "+U2 E_HQ", "U2 xáo trộn (đối chứng)", "U2"),
    "U2 tạm": ("T2", "+U2 tạm", "U2 tạm xáo trộn (đối chứng)", "U2 tạm"),
    "U4": ("T2", "+U4 E_Sem_Style", "U4 xáo trộn (đối chứng)", "U4"),
    "U5-eda": ("T2", "+U5 eda (dọc)", "Nhân bản eda (đối chứng)", "U5-eda"),
    "U5-bt": ("T2", "+U5 bt (dọc)", "Nhân bản bt (đối chứng)", "U5-bt"),
}
for v, tab in tables.items():
    g1 = pd.read_csv(OUT / v / "g1_probe.csv")
    g1 = g1[~g1["ket_luan_g1"].isin(["tham khảo", "không áp dụng"])]
    ps = pd.read_csv(OUT / v / "g4_psi.csv")
    g2 = pd.read_csv(OUT / v / "g2_tong_hop.csv") if (OUT / v / "g2_tong_hop.csv").exists() else pd.DataFrame()
    rows = []
    for ma, (tang, c_e, c_ctrl, g_name) in CAND.items():
        t = tab[tab["tang"].str.startswith(tang) & (tab["context"] == c_e)]
        if t.empty:
            continue
        t, ctrl = t.iloc[0], tab[tab["tang"].str.startswith(tang) & (tab["context"] == c_ctrl)].iloc[0]
        gg = g1[g1["ung_vien"] == g_name]
        k = ma.split("-")[1] if ma.startswith("U5") else None
        g2r = g2[g2["phuong_phap"] == k].iloc[0] if k is not None and not g2.empty else None
        rows.append({
            "ma": ma, "tang": t["tang"],
            "g1_auc_lon_nhat": float(gg["auc"].max()) if len(gg) else np.nan,
            "g1_probe": gg.loc[gg["auc"].idxmax(), "probe"] if len(gg) else "",
            "g1": gg.loc[gg["auc"].idxmax(), "ket_luan_g1"] if len(gg) else "",
            "g2": "không áp dụng (ngang)" if g2r is None else f"{g2r['ket_luan_g2']} (loại {g2r['ty_le_loai']:.1%}, lật nhãn {g2r['ty_le_lat_nhan']:.1%})",
            "g4_psi_lon_nhat": float(ps.loc[ps["ung_vien"] == g_name, "psi_train_val"].max()) if ma != "U5-eda" and ma != "U5-bt" else np.nan,
            "macro_f1_val": t["macro_f1"], "delta_vs_raw": t["delta_vs_raw"], "ci95": f"[{t['ci_low']:+.4f}; {t['ci_high']:+.4f}]",
            "doi_chung": c_ctrl, "delta_doi_chung_vs_raw": ctrl["delta_vs_raw"],
            "e_hon_doi_chung": bool(t["macro_f1"] > ctrl["macro_f1"]),
        })
    pd.DataFrame(rows).to_csv(OUT / v / "bang_thu_nhanh.csv", index=False, encoding="utf-8")

(OUT / "g3_thu_nhanh_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
log("xong")
