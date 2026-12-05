"""Task 38 (thu gọn) — Hướng 1 có cổng / không cổng, 5 seed, đối chứng xáo trộn và nhân bản.

Thiết kế chốt trước khi chạy: ``06_Results/h1_nang_cao/h0_h3/BAO_CAO_H0_H3.md`` mục 1.
Chạy sau 05_enrich_b5.py và 05_thu_nhanh_lam_giau.py:
    $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/08_h0_h3_thu_gon.py

Nhánh có cổng = H0 Raw (task 36 không chốt E1/E2). Mọi ngữ cảnh khác là nhánh không cổng, chỉ để tham khảo.
Không mở test.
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
from src.config import load_config, seed  # noqa: E402
from src.data.split import load_split, psi  # noqa: E402
from src.enrich import run_contexts  # noqa: E402
from src.enrich.runner import _align_features, _predict_pos_proba  # noqa: E402
from src.eval import evaluate  # noqa: E402
from src.paths import ENRICHED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import TIER2_META_NUM_COLS, preprocess  # noqa: E402

SEED = seed()  # 317: TF-IDF+LR, hoán vị xáo trộn, bootstrap
SEEDS = [int(s) for s in load_config("seeds")["stability"]]  # 2026–2030
OUT = RESULTS / "h1_nang_cao" / "h0_h3"
OUT.mkdir(parents=True, exist_ok=True)
E = ENRICHED_DATA
T31 = RESULTS / "h1_nang_cao" / "thu_nhanh"
DROP_T1 = ("rating_dev", "iqr_rating_flag", "cluster_fake_rate_km", "cluster_fake_rate_gmm")
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def text_lr():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])


def lgbm(s):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1)


def txt_score(tr, va, extra, target, pos):
    """Giống 06_thu_nhanh_g3.py: OOF trên train; val từ mô hình toàn train; dòng sinh từ mô hình fold của dòng gốc."""
    t_tr, t_va = preprocess(tr)["text_clean"], preprocess(va)["text_clean"]
    oof = np.zeros(len(tr))
    ex = {k: np.zeros(len(v)) for k, v in extra.items()}
    ex_t = {k: preprocess(v)["text_clean"] for k, v in extra.items()}
    for f in sorted(tr["fold"].unique()):
        m = text_lr().fit(t_tr[tr["fold"] != f], tr.loc[tr["fold"] != f, target])
        j = list(m.classes_).index(pos)
        oof[(tr["fold"] == f).to_numpy()] = m.predict_proba(t_tr[tr["fold"] == f])[:, j]
        for k, v in extra.items():
            r = (v["fold"] == f).to_numpy()
            if r.any():
                ex[k][r] = m.predict_proba(ex_t[k][r])[:, j]
    m = text_lr().fit(t_tr, tr[target])
    return oof, m.predict_proba(t_va)[:, list(m.classes_).index(pos)], ex


def enrich_frame(dfs, ids):
    """Gộp các bảng làm giàu theo review_id, chỉ giữ dòng thuộc tầng đang xét."""
    out = None
    for d in dfs:
        d = d.drop(columns=[c for c in ("split",) if c in d.columns])
        out = d if out is None else out.merge(d, on="review_id", how="inner", validate="1:1")
    return out[out["review_id"].isin(ids)].reset_index(drop=True)


def spec(e, cols, tr_ids, va_ids, shuffle=False):
    """Ngữ cảnh ngang. Xáo trộn: một hoán vị (seed 317) cho cả khối cột, trong từng split riêng; review_id giữ nguyên."""
    out = {}
    for name, ids in (("train", tr_ids), ("val", va_ids)):
        part = e[e["review_id"].isin(ids)].reset_index(drop=True)
        if shuffle:
            perm = np.random.default_rng(SEED).permutation(len(part))
            part = part.copy()
            part[cols] = part[cols].to_numpy()[perm]
        out[name] = part
    out["cols"] = cols
    return out


def fold_deltas(tr, ctxs, base_cols, target, pos, neg, s):
    """Kiểm cùng chiều theo fold (seed 2026): fit trên fold khác f (kể cả dòng sinh), chấm dòng gốc của fold f."""
    rows = []
    for name, sp in ctxs.items():
        e_tr = None if sp is None else sp.get("train")
        cols = [] if sp is None else list(sp.get("cols", []))
        extra = None if sp is None else sp.get("extra_train_df")
        X = _align_features(tr, e_tr, base_cols, cols)
        y = tr[target].to_numpy()
        if extra is not None:
            Xe, ye, fe = _align_features(extra, None, base_cols, []), extra[target].to_numpy(), extra["fold"].to_numpy()
        for f in sorted(tr["fold"].unique()):
            fit, ev = (tr["fold"] != f).to_numpy(), (tr["fold"] == f).to_numpy()
            Xf, yf = X[fit], y[fit]
            if extra is not None:
                Xf = pd.concat([Xf, Xe[fe != f]], ignore_index=True)
                yf = np.r_[yf, ye[fe != f]]
            est = lgbm(s).fit(Xf, yf)
            p = _predict_pos_proba(est, X[ev], pos)
            m = evaluate(pd.DataFrame({"review_id": tr.loc[ev, "review_id"].to_numpy(), "y_true": y[ev], "p": p}),
                         pos_label=pos, neg_label=neg)
            rows.append({"context": name, "fold": int(f), "macro_f1": float(m["Macro-F1"])})
    df = pd.DataFrame(rows)
    ref = df[df["context"] == next(iter(ctxs))].set_index("fold")["macro_f1"]
    df["delta_fold"] = df["macro_f1"] - df["fold"].map(ref)
    return df


def run_tier(tang, base, ctxs, buoc):
    r = run_contexts(base, ctxs, lgbm, seeds=SEEDS, tang=tang, nguoi="Lên", buoc=buoc)
    r["summary"]["tang"], r["per_run"]["tang"] = tang, tang
    return r


# ============================================================================ dữ liệu
train, val = load_split("train"), load_split("val")
e_nhom, e_hq = pd.read_parquet(E / "e_nhom.parquet"), pd.read_parquet(E / "e_hq.parquet")
u3, u4 = pd.read_parquet(E / "u3_lm_style.parquet"), pd.read_parquet(E / "u4_sem_context.parquet")
NHOM = [c for c in e_nhom.columns if c not in ("split", "review_id")]
NHOM_T1 = [c for c in NHOM if c not in DROP_T1]
HQ = [c for c in e_hq.columns if c not in ("split", "review_id")]
U3 = [c for c in u3.columns if c not in ("split", "review_id")]
U4 = [c for c in u4.columns if c not in ("split", "review_id")]

# Dòng sinh U5: không cổng (cả 9.135 dòng, cache task 31) và lọc dòng qua G2 (parquet task 31)
src = train[(train["source"] == "S1") & (train["y_3lop"] == "Human_Authentic")].reset_index(drop=True)
assert len(src) == 9135, len(src)
aug = {}
for k in ("eda", "bt"):
    t = pd.read_parquet(E / "_cache_t31" / f"u5_{k}.parquet")["t"]
    assert len(t) == len(src)
    kc = src.copy()
    kc["source_review_id"], kc["review_id"] = kc["review_id"], kc["review_id"] + f"__aug_{k}"
    kc["text"], kc["is_aug"], kc["aug_method"] = t.to_numpy(), 1, k
    kc = kc.drop(columns=["split"], errors="ignore")
    gated = pd.read_parquet(E / f"u5_aug_{k}.parquet")
    chk = gated[["source_review_id", "text"]].merge(kc[["source_review_id", "text"]], on="source_review_id",
                                                    suffixes=("_g", "_c"), validate="1:1")
    assert len(chk) == len(gated) and (chk["text_g"] == chk["text_c"]).all(), f"{k}: cache lệch parquet G2"
    aug[f"{k}-kc"], aug[f"{k}-l"] = kc, gated
log(f"dòng sinh: { {k: len(v) for k, v in aug.items()} }")

summaries, per_runs, folds, pairs = [], [], [], []

# ============================================================================ Tầng 1: 2×2 U3 × U1
tr1, va1 = train.copy(), val.copy()
tr1["txt_score"], va1["txt_score"], _ = txt_score(tr1, va1, {}, "y_t1", "AI")
tr_ids1, va_ids1 = set(tr1["review_id"]), set(va1["review_id"])
e1 = enrich_frame([u3, e_nhom], tr_ids1 | va_ids1)
ctx1 = {"H0 Raw": None}
for name, cols in [("H1 +U3", U3), ("H2 +U1", NHOM_T1), ("H3 +U3+U1", U3 + NHOM_T1)]:
    ctx1[name] = spec(e1, cols, tr_ids1, va_ids1)
for name, cols in [("X1 +U3 xáo trộn", U3), ("X2 +U1 xáo trộn", NHOM_T1), ("X3 +U3+U1 xáo trộn", U3 + NHOM_T1)]:
    ctx1[name] = spec(e1, cols, tr_ids1, va_ids1, shuffle=True)
base1 = {"train_df": tr1, "val_df": va1, "base_cols": ["txt_score"], "target_col": "y_t1"}
r1 = run_tier("T1", base1, ctx1, "B5 - H0-H3 thu gọn")
summaries.append(r1["summary"]); per_runs.append(r1["per_run"])
log("T1 5 seed xong")
f1 = fold_deltas(tr1, {k: v for k, v in ctx1.items() if not k.startswith("X")}, ["txt_score"], "y_t1", "AI", "Nguoi", SEEDS[0])
f1["tang"] = "T1"; folds.append(f1)
log("T1 fold xong")

# ============================================================================ Tầng 2: ngang + dọc
tr2 = train[train["source"] == "S1"].reset_index(drop=True)
va2 = val[val["source"] == "S1"].reset_index(drop=True)
oof, vs, ex = txt_score(tr2, va2, aug, "y_t2", "Gia")
tr2["txt_score"], va2["txt_score"] = oof, vs
for d in (tr2, va2):
    d[TIER2_META_NUM_COLS] = preprocess(d)[TIER2_META_NUM_COLS].to_numpy()
extras = {}
for k, a in aug.items():
    a = a.copy()
    a["txt_score"] = ex[k]
    a[TIER2_META_NUM_COLS] = preprocess(a)[TIER2_META_NUM_COLS].to_numpy()
    extras[k] = a
dup = {k: tr2.set_index("review_id").loc[a["source_review_id"]].reset_index() for k, a in extras.items()}
tr_ids2, va_ids2 = set(tr2["review_id"]), set(va2["review_id"])
e2 = enrich_frame([e_nhom, e_hq, u4], tr_ids2 | va_ids2)
ctx2 = {"H0 Raw": None}
for code, cols in [("N1 +U1", NHOM), ("N2 +U2", HQ), ("N4 +U4", U4)]:
    ctx2[code] = spec(e2, cols, tr_ids2, va_ids2)
for code, cols in [("XN1 +U1 xáo trộn", NHOM), ("XN2 +U2 xáo trộn", HQ), ("XN4 +U4 xáo trộn", U4)]:
    ctx2[code] = spec(e2, cols, tr_ids2, va_ids2, shuffle=True)
VERT = {}
for k in ("eda-kc", "eda-l", "bt-kc", "bt-l"):
    VERT[k] = (f"D-{k}", f"C-{k}")
    ctx2[f"D-{k}"] = {"train": None, "val": None, "cols": [], "extra_train_df": extras[k]}
    ctx2[f"C-{k}"] = {"train": None, "val": None, "cols": [], "extra_train_df": dup[k]}
base2 = {"train_df": tr2, "val_df": va2, "base_cols": ["txt_score", *TIER2_META_NUM_COLS], "target_col": "y_t2"}
r2 = run_tier("T2", base2, ctx2, "B5 - H0-H3 thu gọn")
summaries.append(r2["summary"]); per_runs.append(r2["per_run"])
log("T2 5 seed xong")
# Đối chứng nhân bản: E dọc so trực tiếp với nhân bản (nhân bản làm mốc)
for k, (d, c) in VERT.items():
    rp = run_contexts(base2, {c: ctx2[c], d: ctx2[d]}, lgbm, seeds=SEEDS, tang="T2", nguoi="Lên")
    row = rp["summary"].iloc[1]
    pairs.append({"phuong_phap": k, "n_dong_sinh": len(extras[k]), "f1_E": row["macro_f1_mean"],
                  "f1_nhan_ban": rp["summary"].iloc[0]["macro_f1_mean"], "delta_E_tru_nhan_ban": row["delta_vs_ref"],
                  "ci_low": row["ci_low"], "ci_high": row["ci_high"]})
log("đối chứng nhân bản xong")
f2 = fold_deltas(tr2, {k: v for k, v in ctx2.items() if not k.startswith("X")},
                 ["txt_score", *TIER2_META_NUM_COLS], "y_t2", "Gia", "That", SEEDS[0])
f2["tang"] = "T2"; folds.append(f2)
log("T2 fold xong")

# ============================================================================ tổng hợp + luật đạt (mục 1.3)
summ = pd.concat(summaries, ignore_index=True)
per_run = pd.concat(per_runs, ignore_index=True)
fold_df = pd.concat(folds, ignore_index=True)
pair_df = pd.DataFrame(pairs)
raw_std = per_run[per_run["context"] == "H0 Raw"].groupby("tang")["macro_f1"].std(ddof=1)
SHUF = {"H1 +U3": "X1 +U3 xáo trộn", "H2 +U1": "X2 +U1 xáo trộn", "H3 +U3+U1": "X3 +U3+U1 xáo trộn",
        "N1 +U1": "XN1 +U1 xáo trộn", "N2 +U2": "XN2 +U2 xáo trộn", "N4 +U4": "XN4 +U4 xáo trộn"}
rows = []
for _, r in summ.iterrows():
    if r["context"] == "H0 Raw" or r["context"].startswith(("X", "C-")):
        continue
    fd = fold_df[(fold_df["tang"] == r["tang"]) & (fold_df["context"] == r["context"])]["delta_fold"]
    g3 = {"delta_tb_duong": r["delta_vs_ref"] > 0, "ci_low_duong": r["ci_low"] > 0,
          "vuot_2std_raw": r["delta_vs_ref"] > 2 * raw_std[r["tang"]],
          "cung_chieu_5_fold_va_val": bool((fd > 0).all() and r["delta_vs_ref"] > 0)}
    if r["context"] in SHUF:
        x = summ[(summ["tang"] == r["tang"]) & (summ["context"] == SHUF[r["context"]])].iloc[0]
        doi_chung = bool(x["ci_low"] <= 0 <= x["ci_high"] and x["delta_vs_ref"] < r["delta_vs_ref"])
        dc_note = f"xáo trộn Δ {x['delta_vs_ref']:+.4f} [{x['ci_low']:+.4f}; {x['ci_high']:+.4f}]"
    else:
        p = pair_df[pair_df["phuong_phap"] == r["context"][2:]].iloc[0]
        doi_chung = bool(p["delta_E_tru_nhan_ban"] > 0 and p["ci_low"] > 0)
        dc_note = f"E − nhân bản {p['delta_E_tru_nhan_ban']:+.4f} [{p['ci_low']:+.4f}; {p['ci_high']:+.4f}]"
    rows.append({"tang": r["tang"], "context": r["context"], "delta_tb_5seed": r["delta_vs_ref"],
                 "ci_low_seed2026": r["ci_low"], "ci_high_seed2026": r["ci_high"], **g3,
                 "so_fold_duong": int((fd > 0).sum()), "doi_chung_dat": doi_chung, "doi_chung": dc_note,
                 "dat_g3_va_doi_chung": all(g3.values()) and doi_chung})
verdict = pd.DataFrame(rows)

# Trạng thái cổng chính thức (nhánh có cổng): gộp kết quả task 31 + PSI U1/U2 đo bổ sung ở đây
psi_rows = []
for ma, e, cols in [("U1", e_nhom, NHOM), ("U2", e_hq, HQ)]:
    for c in cols:
        psi_rows.append({"ung_vien": ma, "dac_trung": c,
                         "psi_train_val": psi(e.loc[e["split"] == "train", c].dropna(), e.loc[e["split"] == "val", c].dropna())})
psi_u12 = pd.DataFrame(psi_rows)
psi_u12["dat_psi_0_10"] = psi_u12["psi_train_val"] < 0.10

summ.to_csv(OUT / "h0_h3_tom_tat_5seed.csv", index=False, encoding="utf-8")
per_run.drop(columns=["f1_tung_lop"]).to_csv(OUT / "h0_h3_tung_seed.csv", index=False, encoding="utf-8")
fold_df.to_csv(OUT / "h0_h3_theo_fold_seed2026.csv", index=False, encoding="utf-8")
pair_df.to_csv(OUT / "doi_chung_nhan_ban.csv", index=False, encoding="utf-8")
verdict.to_csv(OUT / "luat_dat_khong_cong.csv", index=False, encoding="utf-8")
psi_u12.to_csv(OUT / "g4_psi_u1_u2.csv", index=False, encoding="utf-8")
(OUT / "h0_h3_meta.json").write_text(json.dumps({
    "seeds": SEEDS, "seed_txt_lr_xao_tron_bootstrap": SEED,
    "model": "LGBMClassifier(n_estimators=300, lr=0.05, num_leaves=31, subsample=0.8, colsample=0.8)",
    "raw_t1": ["txt_score"], "raw_t2": ["txt_score", *TIER2_META_NUM_COLS],
    "std_raw_5seed": raw_std.to_dict(), "n_dong_sinh": {k: len(v) for k, v in extras.items()},
    "ci": "run_contexts: bootstrap ghép cặp theo group_id, B=2000, seed 317, trên dự đoán seed 2026",
    "nhanh_co_cong": "H0 Raw (task 36 không chốt E1/E2)", "thoi_gian_giay": round(time.time() - t0)},
    ensure_ascii=False, indent=2), encoding="utf-8")
pd.set_option("display.width", 250)
print(summ[["tang", "context", "macro_f1_mean", "macro_f1_std", "delta_vs_ref", "ci_low", "ci_high", "fpr_mean"]].to_string())
print(verdict.to_string())
print(pair_df.to_string())
print("std Raw:", raw_std.to_dict())
print("PSI U1/U2 lớn nhất:", psi_u12.groupby("ung_vien")["psi_train_val"].max().to_dict())
log("xong")
