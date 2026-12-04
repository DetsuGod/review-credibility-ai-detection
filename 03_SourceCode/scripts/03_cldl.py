"""Task 21 — Bước 4: đo lường, cải thiện CLDL và AccTEMPO (plan mục 7).

Chạy từ thư mục gốc DoAnFinal:

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/03_cldl.py

Chỉ đọc train/val (qua ``load_split`` có kiểm hash), không mở test.
Đầu ra: 06_Results/b4_cldl/ (CSV, PNG, cldl_summary.json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, seed  # noqa: E402
from src.data.build import normalize_s1, normalize_s2, verify_raw_hashes  # noqa: E402
from src.data.raw import load_raw  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.paths import INTERIM_DATA, RESULTS  # noqa: E402
from src.quality import acctempo as at  # noqa: E402
from src.quality.dq import (DIMENSIONS, add_labels, completeness, duplicate_flags, harmonize_category,  # noqa: E402
                            impute_column, label_issues, missing_matrix, normalize_text,
                            score_quality, simulated_batches, summarize)

SEED = seed()
OUT = RESULTS / "b4_cldl"
OUT.mkdir(parents=True, exist_ok=True)
META = ["review_title", "product_title", "review_date", "n_helpful", "n_photos", "category_raw"]
t_start = time.time()


def log(msg):
    print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)


def lop(df):
    """Nhãn hiển thị 4 nhóm: Thật (S1), Giả (S1), AI (S2-CG), Người (S2-OR)."""
    return df["source"].astype(str) + "-" + df["label_raw"].astype(str)


# =========================================================================== 1. phiên bản V0, V1, V2
cfg = load_config("data")
verify_raw_hashes(cfg["raw_sha256"])
s1, _ = normalize_s1(load_raw("S1"), strict_real=cfg["s1_label"]["strict_real"])
V0 = add_labels(pd.concat([s1, normalize_s2(load_raw("S2"))], ignore_index=True))
V1 = V0.copy()
V1["text"] = V1["text"].map(normalize_text)
V1["review_title"] = V1["review_title"].map(normalize_text)
V1["category_raw"] = harmonize_category(V1["category_raw"])
t10_ids = set(pd.read_parquet(INTERIM_DATA / "dataset_t10.parquet", columns=["review_id"])["review_id"])
V2 = V1[V1["review_id"].isin(t10_ids)].reset_index(drop=True)
VERS = {"V0": V0, "V1": V1, "V2": V2}
log(f"V0={len(V0):,} V1={len(V1):,} V2={len(V2):,}")

train = load_split("train")
val = load_split("val")
log(f"train={len(train):,} val={len(val):,} (test không mở)")

# =========================================================================== 2. OOF baseline + confident learning
def oof_lr(text: pd.Series, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Đúng cấu hình baseline task 13/14: TF-IDF(1-2gram, min_df=2, sublinear) + LR(C=1)."""
    p = np.empty(len(y))
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(vec.fit_transform(text[tr]), y[tr])
        p[va] = clf.predict_proba(vec.transform(text[va]))[:, 1]
    return p


y1 = (train["y_t1"] == "AI").to_numpy(int)                          # lớp 1 = AI (giống harness)
p1 = oof_lr(train["text"].reset_index(drop=True), y1, train["fold"].to_numpy())
s1tr = train[train["source"] == "S1"].reset_index(drop=True)
y2 = (s1tr["y_t2"] == "Gia").to_numpy(int)                          # lớp 1 = Giả
p2 = oof_lr(s1tr["text"].map(normalize_text), y2, s1tr["fold"].to_numpy())
f1_t1 = f1_score(y1, (p1 >= 0.5).astype(int), average="macro")
f1_t2 = f1_score(y2, (p2 >= 0.5).astype(int), average="macro")
log(f"OOF tái tạo: T1 macro-F1={f1_t1:.4f} (nhật ký T13: 0,9302); T2={f1_t2:.4f} (nhật ký T14 text: 0,6191)")

iss1 = label_issues(y1, p1)
iss2 = label_issues(y2, p2)
issue_ids = set(train["review_id"].to_numpy()[iss1]) | set(s1tr["review_id"].to_numpy()[iss2])
ex = pd.concat([
    pd.DataFrame({"tang": "T1", "review_id": train["review_id"].to_numpy()[iss1], "nhan": train["y_t1"].to_numpy()[iss1],
                  "p_AI": p1[iss1], "text": train["text"].to_numpy()[iss1]}),
    pd.DataFrame({"tang": "T2", "review_id": s1tr["review_id"].to_numpy()[iss2], "nhan": s1tr["y_t2"].to_numpy()[iss2],
                  "p_Gia": p2[iss2], "text": s1tr["text"].to_numpy()[iss2]}),
])
ex["text"] = ex["text"].str.slice(0, 300)
ex.to_csv(OUT / "nghi_sai_nhan_cleanlab.csv", index=False, encoding="utf-8-sig")
acc_tbl = pd.DataFrame({
    "tang": ["T1"] * 2 + ["T2"] * 2,
    "nhan": ["Nguoi", "AI", "That", "Gia"],
    "n": [int((y1 == 0).sum()), int((y1 == 1).sum()), int((y2 == 0).sum()), int((y2 == 1).sum())],
    "n_nghi_sai": [int(iss1[y1 == 0].sum()), int(iss1[y1 == 1].sum()), int(iss2[y2 == 0].sum()), int(iss2[y2 == 1].sum())],
})
acc_tbl["Accuracy"] = 1 - acc_tbl["n_nghi_sai"] / acc_tbl["n"]
acc_tbl.to_csv(OUT / "accuracy_cleanlab_theo_nhan.csv", index=False, encoding="utf-8-sig")
log(f"cleanlab: T1 nghi sai {iss1.sum():,}/{len(y1):,}; T2 {iss2.sum():,}/{len(y2):,}")

# =========================================================================== 3. 6 khía cạnh theo phiên bản, nguồn, nhãn, lô
FLAGS, SCORES = {}, {}
for v, d in VERS.items():
    FLAGS[v] = duplicate_flags(d)
    SCORES[v] = score_quality(d, issue_ids=issue_ids, flags=FLAGS[v]).assign(lop=lop(d).to_numpy())
    log(f"{v}: {summarize(SCORES[v]).round(4).to_dict()}")

by_ver = pd.DataFrame({v: summarize(s) for v, s in SCORES.items()}).T
by_ver.index.name = "phien_ban"
by_ver.to_csv(OUT / "diem_6_khia_canh_theo_phien_ban.csv", encoding="utf-8-sig")
pd.concat({v: summarize(s, by="source") for v, s in SCORES.items()}, names=["phien_ban"]).to_csv(
    OUT / "diem_6_khia_canh_theo_nguon.csv", encoding="utf-8-sig")
pd.concat({v: summarize(s, by="lop") for v, s in SCORES.items()}, names=["phien_ban"]).to_csv(
    OUT / "diem_6_khia_canh_theo_nhan.csv", encoding="utf-8-sig")
# tỷ lệ thiếu metadata theo nhóm nhãn (lộ lối tắt nguồn, thay ví dụ VP của plan)
miss_lbl = missing_matrix(V2).groupby(lop(V2)).mean()
miss_lbl.to_csv(OUT / "ty_le_thieu_theo_nhan.csv", encoding="utf-8-sig")

batch_rows = []
for v in ["V0", "V2"]:
    b = simulated_batches(VERS[v])
    t = summarize(SCORES[v], by=b)
    t.insert(0, "phien_ban", v)
    batch_rows.append(t)
batches = pd.concat(batch_rows)
batches.to_csv(OUT / "diem_theo_lo_gia_lap.csv", encoding="utf-8-sig")
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for ax, dim in zip(axes.ravel(), DIMENSIONS):
    for v, st in [("V0", "--"), ("V2", "-")]:
        t = batches[batches["phien_ban"] == v]
        ax.plot(t.index, t[dim], st, marker="o", ms=3, label=v)
    ax.set_title(dim)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=.3)
axes[0, 0].legend()
for ax in axes[1]:
    ax.set_xlabel("Lô GIẢ LẬP (10 phần theo thứ tự review_id)")
fig.suptitle("Điểm 6 khía cạnh theo lô giả lập — dữ liệu không có trục thời gian nạp")
fig.tight_layout()
fig.savefig(OUT / "cldl_theo_lo_gia_lap.png", dpi=130)
plt.close(fig)

# =========================================================================== 4. 4 cải thiện, đo trước/sau bằng cùng bộ hàm
steps = {}
d = V0.copy()
steps["V0 (thô)"] = SCORES["V0"]
d["text"] = d["text"].map(normalize_text)
d["review_title"] = d["review_title"].map(normalize_text)
steps["+ (2) chuẩn hoá văn bản"] = score_quality(d, issue_ids, flags=duplicate_flags(d))
d["category_raw"] = harmonize_category(d["category_raw"])
fl = duplicate_flags(d)
steps["+ (4) hài hoà category"] = score_quality(d, issue_ids, flags=fl)
d = d[~fl.any(axis=1)].reset_index(drop=True)
steps["+ (3) khử trùng gần + bỏ nhóm mâu thuẫn"] = score_quality(d, issue_ids, flags=duplicate_flags(d))
d1 = d.copy()
for c in ["review_title", "product_title"]:
    d1[c] = impute_column(d1, c, "phan_phoi_nguoi", seed=SEED, donor=d1.loc[d1["source"] == "S1", c].dropna())
steps["+ (1) điền khuyết tiêu đề theo phân phối lớp Người"] = score_quality(d1, issue_ids, flags=duplicate_flags(d1))
before_after = pd.DataFrame({k: summarize(s) for k, s in steps.items()}).T
before_after.insert(0, "so_dong", [len(s) for s in steps.values()])
before_after.index.name = "buoc"
before_after.to_csv(OUT / "truoc_sau_cai_thien.csv", encoding="utf-8-sig")
log("trước/sau:\n" + before_after.round(4).to_string())

fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.8 / len(before_after)
for i, (name, row) in enumerate(before_after[DIMENSIONS].iterrows()):
    ax.bar(np.arange(6) + i * w, row.values, w, label=name)
ax.set_xticks(np.arange(6) + 0.4 - w / 2, DIMENSIONS)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Điểm (trung bình hạt áp dụng)")
ax.set_title("Trước/sau 4 cách cải thiện — cùng bộ hàm score_quality")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "truoc_sau_cai_thien.png", dpi=130)
plt.close(fig)


# --- so sánh các cách điền khuyết tiêu đề (plan 7.4 mục 1): Completeness và s_leak
def probe_leak(X: np.ndarray, y: np.ndarray) -> float:
    if np.all(X.std(axis=0) == 0):
        return 0.5
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    return float(1 - roc_auc_score(y, p))


def title_features(df):
    """Đặc trưng mô hình đọc được từ cột đã điền: độ dài từ (log) của tiêu đề và tên sản phẩm."""
    out = []
    for c in ["review_title", "product_title"]:
        s = df[c].fillna("").astype(str)
        out.append(np.log1p(s.str.split().str.len().to_numpy()))
    return np.column_stack(out)


tr2 = V2[V2["review_id"].isin(set(train["review_id"]))].reset_index(drop=True)
yt = (tr2["y_t1"] == "AI").to_numpy(int)
donor = {c: tr2.loc[tr2["source"] == "S1", c].dropna() for c in ["review_title", "product_title"]}
imp_rows = [{"cach": "không điền (thô)", "Completeness": float(completeness(tr2).mean()),
             "s_leak_y_t1": probe_leak(missing_matrix(tr2)[["review_title", "product_title"]].to_numpy(float), yt)}]
for m in ["mode", "hang_so", "tru_1", "phan_phoi_nguoi"]:
    dm = tr2.copy()
    for c in ["review_title", "product_title"]:
        dm[c] = impute_column(dm, c, m, seed=SEED, donor=donor[c])
    imp_rows.append({"cach": m, "Completeness": float(completeness(dm).mean()),
                     "s_leak_y_t1": probe_leak(title_features(dm), yt)})
imp_rows.append({"cach": "định tuyến 2 tầng (Tầng 1 không nhận cột tiêu đề)", "Completeness": 1.0,
                 "s_leak_y_t1": 0.5})
imp = pd.DataFrame(imp_rows)
imp.to_csv(OUT / "dien_khuyet_so_sanh.csv", index=False, encoding="utf-8-sig")
log("điền khuyết:\n" + imp.round(4).to_string())

# =========================================================================== 5. AccTEMPO (Tầng 1, pha = tiền tố văn bản)
dup_log = pd.read_csv(RESULTS / "b3_eda" / "log_duplicates.csv", usecols=["kept_id", "review_id"])
conf_ids = set(pd.read_csv(RESULTS / "b3_eda" / "log_conflict.csv", usecols=["review_id"])["review_id"])
tr_ids, va_ids = set(train["review_id"]), list(val["review_id"])
# Dòng bị task 10 bỏ (trùng) đi theo phía của bản được giữ -> V0/V1 không có bản sao của val trong train.
extra_tr = set(dup_log.loc[dup_log["kept_id"].isin(tr_ids), "review_id"]) | conf_ids
PHASES = {"P1": 0.25, "P2": 0.50, "P3": 0.75, "P4": 1.00}


def prefix(texts: pd.Series, frac: float) -> pd.Series:
    def cut(t):
        w = str(t).split()
        return " ".join(w[:max(1, int(np.ceil(len(w) * frac)))])
    return texts.map(cut)


def nbsvm_ratio(X, y, alpha=1.0):
    Xb = (X > 0).astype(float)
    p = alpha + Xb[y == 1].sum(0)
    q = alpha + Xb[y == 0].sum(0)
    return np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()


def fit_predict(name, Xtr, ytr, Xev):
    if name == "LR":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, ytr).predict_proba(Xev)
    if name == "NB-SVM":
        r = sp.diags(nbsvm_ratio(Xtr, ytr))
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr @ r, ytr).predict_proba(Xev @ r)
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, colsample_bytree=0.3,
                           random_state=SEED, verbose=-1, n_jobs=-1)
    return m.fit(Xtr.astype(np.float32), ytr).predict_proba(Xev.astype(np.float32))


rows = []
for v in ["V0", "V1", "V2"]:
    D = VERS[v].set_index("review_id")
    tr_v = D.loc[[i for i in D.index if i in tr_ids or (v != "V2" and i in extra_tr)]]
    ev_v = D.loc[va_ids]
    ytr, yev = (tr_v["y_t1"] == "AI").to_numpy(int), (ev_v["y_t1"] == "AI").to_numpy(int)
    prior = np.bincount(ytr, minlength=2) / len(ytr)
    routed = v == "V2"            # V2: định tuyến 2 tầng -> Tầng 1 chỉ nhận văn bản
    if routed:
        Mtr, Mev = np.zeros((len(tr_v), 0)), np.zeros((len(ev_v), 0))
        leak, eff = at.s_leak(Mtr, ytr, Mev, yev), 1.0
    else:                         # một mô hình nhận mọi cột: chỉ báo thiếu metadata + rating
        Mtr = np.column_stack([missing_matrix(tr_v.reset_index()).to_numpy(float), tr_v["rating"].astype(float).to_numpy() / 5])
        Mev = np.column_stack([missing_matrix(ev_v.reset_index()).to_numpy(float), ev_v["rating"].astype(float).to_numpy() / 5])
        leak = at.s_leak(Mtr[:, :-1], ytr, Mev[:, :-1], yev)
        eff = float(1 - missing_matrix(ev_v.reset_index()).to_numpy().sum() / (len(ev_v) * (len(META) + 2)))
    for ph, frac in PHASES.items():
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
        Ttr = vec.fit_transform(prefix(tr_v["text"], frac))
        Tev = vec.transform(prefix(ev_v["text"], frac))
        Xtr, Xev = sp.hstack([Ttr, sp.csr_matrix(Mtr)]).tocsr(), sp.hstack([Tev, sp.csr_matrix(Mev)]).tocsr()
        for mname in ["LR", "NB-SVM", "LightGBM"]:
            P = fit_predict(mname, Xtr, ytr, Xev)
            rows.append({"version": v, "phase": ph, "model": mname, "n_train": len(tr_v), "n_val": len(ev_v),
                         **at.config_row(yev, P, prior, eff, leak)})
            log(f"AccTEMPO {v} {ph} {mname}: S_perf={rows[-1]['S_perf']:.4f} S_san={rows[-1]['S_san']:.4f} M3={rows[-1]['M3']:.4f}")
tempo = pd.DataFrame(rows)
tempo.to_csv(OUT / "acctempo_cau_hinh.csv", index=False, encoding="utf-8-sig")
M2, M1 = at.levels(tempo)
lv = M2.assign(M1=M1)
lv.to_csv(OUT / "acctempo_M2_M1.csv", encoding="utf-8-sig")
log("M2/M1:\n" + lv.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
mk = {"LR": "o", "NB-SVM": "s", "LightGBM": "^"}
col = {"V0": "tab:red", "V1": "tab:orange", "V2": "tab:blue"}
for _, r in tempo.iterrows():
    a = 0.35 + 0.65 * (int(r["phase"][1]) / 4)
    ax.scatter(r["S_san"], r["S_perf"], marker=mk[r["model"]], color=col[r["version"]], alpha=a, s=40)
ax.axvline(0.75, color="grey", ls="--")
ax.axhline(0.70, color="grey", ls="--")
for txt, xy in [("Q1", (0.97, 0.98)), ("Q2", (0.03, 0.98)), ("Q3", (0.03, 0.03)), ("Q4", (0.97, 0.03))]:
    ax.text(*xy, txt, transform=ax.transAxes, ha="right" if xy[0] > .5 else "left",
            va="top" if xy[1] > .5 else "bottom", color="grey")
for v, c in col.items():
    ax.scatter([], [], color=c, label=v)
for m, s in mk.items():
    ax.scatter([], [], marker=s, color="k", label=m)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("S_san+ (sức khoẻ)")
ax.set_ylabel("S_perf (hiệu năng)")
ax.set_title("Mặt phẳng chẩn đoán (ngưỡng 0,75; 0,70) — đậm dần theo pha")
ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
ax = axes[1]
for v in M2.index:
    ax.plot(M2.columns, M2.loc[v], marker="o", color=col[v], label=f"{v} (M1={M1[v]:.3f})")
ax.set_xlabel("Pha = tiền tố văn bản 25/50/75/100%")
ax.set_ylabel("M2 (trung bình 3 mô hình)")
ax.set_title("AccTEMPO M2 theo pha")
ax.legend()
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(OUT / "acctempo_mat_phang_chan_doan.png", dpi=130)
plt.close(fig)

# =========================================================================== 6. tóm tắt
summary = {
    "so_dong": {v: len(d) for v, d in VERS.items()},
    "oof_tai_tao_macro_f1": {"T1": round(f1_t1, 4), "T2_text": round(f1_t2, 4)},
    "cleanlab_nghi_sai": {"T1": int(iss1.sum()), "T1_n": int(len(y1)), "T2": int(iss2.sum()), "T2_n": int(len(y2))},
    "diem_theo_phien_ban": by_ver.round(4).to_dict(orient="index"),
    "acctempo_M1": M1.round(4).to_dict(),
    "acctempo_s_leak": tempo.groupby("version")["s_leak"].first().round(4).to_dict(),
    "seed": SEED,
    "thoi_gian_giay": round(time.time() - t_start),
}
(OUT / "cldl_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
log("xong")
