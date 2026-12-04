"""Task 31 — thử nhanh ứng viên làm giàu Hướng 1 (plan 9.2, 9.3, 9.5; PRE_REGISTRATION §3).

Chạy: $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/05_thu_nhanh_lam_giau.py

Phần làm được khi chưa có ``src/enrich/runner.py`` (task 30):
1. U3 E_LM_Style (train + val, mọi dòng): GLTR/perplexity GPT-2 + phong cách tính tay.
2. U4 E_Sem_Context (chỉ S1, Tầng 2): max_sim tới review khác sản phẩm (train: láng giềng ở fold khác),
   SBERT title–body, tâm lý-ngôn ngữ + VADER.
3. U5 E_Aug_HumanAuth (dọc): EDA alpha=0,1 và back-translation en->de->en, mỗi dòng Human_Authentic
   S1 train sinh tối đa 1 bản/phương pháp; lọc qua G2 với giám khảo OOF theo fold.
4. G1 (probe) và G4 phần PSI cho từng ứng viên. G3 (Δ Macro-F1) chờ runner của task 30.
Không dùng LLM (plan 9.5 không áp dụng). Không mở test.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed  # noqa: E402
from src.data.split import content_sha256, load_split, psi  # noqa: E402
from src.enrich.candidates import (back_translate, eda_augment, g2_gate, gltr_features,  # noqa: E402
                                   max_sim_other_product, probe_auc, psycholinguistic, stylometry)
from src.paths import ENRICHED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess  # noqa: E402

SEED = seed()
OUT = RESULTS / "h1_nang_cao" / "thu_nhanh"
OUT.mkdir(parents=True, exist_ok=True)
ENRICHED_DATA.mkdir(parents=True, exist_ok=True)
CACHE = ENRICHED_DATA / "_cache_t31"
CACHE.mkdir(exist_ok=True)
SBERT = "sentence-transformers/all-MiniLM-L6-v2"
SIM_MIN, DELTA, EDA_ALPHA, MAX_FILTER = 0.85, 0.05, 0.1, 0.30
t0 = time.time()
summary: dict = {"seed": SEED, "khong_dung_llm": True}


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(df: pd.DataFrame, name: str) -> dict:
    p = ENRICHED_DATA / name
    df.to_parquet(p, index=False)
    return {"file": f"04_Data/enriched/{name}", "rows": len(df), "file_sha256": sha(p),
            "content_sha256": content_sha256(df.reset_index(drop=True))}


def cached(name, fn):
    p = CACHE / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = fn()
    df.to_parquet(p)
    return df


import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
train, val = load_split("train"), load_split("val")
train["split"], val["split"] = "train", "val"
both = pd.concat([train, val], ignore_index=True)
log(f"train={len(train):,} val={len(val):,} thiết bị={DEV} (test không mở)")

# ============================================================================ U3
def _u3():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    m = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV)
    lm = gltr_features(both["text"], m, tok, DEV, batch_size=16, max_len=256)
    del m
    torch.cuda.empty_cache()
    return pd.concat([lm, stylometry(both["text"])], axis=1)


u3 = cached("u3", _u3)
U3_COLS = list(u3.columns)
u3_df = pd.concat([both[["review_id", "split"]], u3], axis=1)
summary["u3_file"] = save(u3_df, "u3_lm_style.parquet")
log(f"U3 xong: {U3_COLS}")

# ============================================================================ U4 (S1)
from sentence_transformers import SentenceTransformer  # noqa: E402

sbert = SentenceTransformer(SBERT, device=DEV)


def enc(texts):
    return sbert.encode(list(pd.Series(texts).fillna("").astype(str)), batch_size=256,
                        normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)


s1 = both[both["source"] == "S1"].reset_index(drop=True)


def _u4():
    from nltk.sentiment import SentimentIntensityAnalyzer
    E = enc(s1["text"])
    is_tr = (s1["split"] == "train").to_numpy()
    ms = np.empty(len(s1), dtype=np.float32)
    ms[is_tr] = max_sim_other_product(E[is_tr], s1.loc[is_tr, "product_id"].to_numpy(), s1.loc[is_tr, "fold"].to_numpy(),
                                      E[is_tr], s1.loc[is_tr, "product_id"].to_numpy(), s1.loc[is_tr, "fold"].to_numpy())
    ms[~is_tr] = max_sim_other_product(E[~is_tr], s1.loc[~is_tr, "product_id"].to_numpy(), None,
                                       E[is_tr], s1.loc[is_tr, "product_id"].to_numpy(), s1.loc[is_tr, "fold"].to_numpy())
    has_t = s1["review_title"].fillna("").str.strip() != ""
    T = enc(s1["review_title"])
    tb = np.where(has_t, (E * T).sum(1), 0.0)
    psy = psycholinguistic(s1["text"], SentimentIntensityAnalyzer())
    return pd.concat([pd.DataFrame({"sem_max_sim_other_asin": ms, "sem_title_body": tb}), psy], axis=1)


u4 = cached("u4", _u4)
U4_COLS = list(u4.columns)
u4_df = pd.concat([s1[["review_id", "split"]], u4], axis=1)
summary["u4_file"] = save(u4_df, "u4_sem_context.parquet")
log(f"U4 xong: {U4_COLS}")

# ============================================================================ G1 + G4 cho U3, U4
g1_rows, psi_rows = [], []
tr_mask = (both["split"] == "train").to_numpy()
tr = both[tr_mask].reset_index(drop=True)
X3 = u3[tr_mask].reset_index(drop=True)
g1_rows += [
    {"ung_vien": "U3", "probe": "source (S1/S2), mọi dòng", "auc": probe_auc(X3, (tr["source"] == "S2").to_numpy(), tr["fold"].to_numpy())},
    {"ung_vien": "U3", "probe": "y_t1 (AI/Người)", "auc": probe_auc(X3, (tr["y_t1"] == "AI").to_numpy(), tr["fold"].to_numpy())},
]
hm = (tr["y_t1"] == "Nguoi").to_numpy()
g1_rows.append({"ung_vien": "U3", "probe": "source trong dòng Người (bỏ nhiễu nhãn)",
                "auc": probe_auc(X3[hm], (tr.loc[hm, "source"] == "S2").to_numpy(), tr.loc[hm, "fold"].to_numpy())})
s1tr = (s1["split"] == "train").to_numpy()
g1_rows.append({"ung_vien": "U4", "probe": "y_t2 (Giả/Thật), tham khảo, không phải rò rỉ",
                "auc": probe_auc(u4[s1tr], (s1.loc[s1tr, "y_t2"] == "Gia").to_numpy(), s1.loc[s1tr, "fold"].to_numpy())})
g1_rows.append({"ung_vien": "U4", "probe": "source", "auc": np.nan})
for c in U3_COLS:
    psi_rows.append({"ung_vien": "U3", "dac_trung": c, "psi_train_val": psi(u3.loc[tr_mask, c].dropna(), u3.loc[~tr_mask, c].dropna())})
for c in U4_COLS:
    psi_rows.append({"ung_vien": "U4", "dac_trung": c, "psi_train_val": psi(u4.loc[s1tr, c].dropna(), u4.loc[~s1tr, c].dropna())})
log("G1/G4 U3, U4 xong")

# ============================================================================ U5 + G2
src = train[(train["source"] == "S1") & (train["y_3lop"] == "Human_Authentic")].reset_index(drop=True)
rng = np.random.default_rng(SEED)
aug_text = {"eda": cached("u5_eda", lambda: pd.DataFrame({"t": [eda_augment(t, EDA_ALPHA, rng) for t in src["text"]]}))["t"]}


def _bt():
    from transformers import MarianMTModel, MarianTokenizer
    pairs = []
    for m in ["Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"]:
        pairs.append((MarianTokenizer.from_pretrained(m), MarianMTModel.from_pretrained(m).to(DEV)))
    return pd.DataFrame({"t": back_translate(src["text"], pairs[0], pairs[1], DEV).to_numpy()})


aug_text["bt"] = cached("u5_bt", _bt)["t"]
log("U5 sinh xong; dựng giám khảo OOF")


def text_lr():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])


# Giám khảo G2 = cùng công thức baseline task 26 (g1: TF-IDF+LR toàn train -> y_t1; g2_text: S1 -> y_t2),
# fit OOF theo fold để cả x và x' đều chưa được giám khảo nhìn thấy.
pre_tr = preprocess(train)["text_clean"]
pre_src = preprocess(src)["text_clean"]
pre_aug = {k: preprocess(src.assign(text=v.to_numpy()))["text_clean"] for k, v in aug_text.items()}
judge = {k: pd.DataFrame(index=src.index, columns=["p0", "p1", "y0", "y1"], dtype=object) for k in aug_text}
for f in sorted(train["fold"].unique()):
    fit = (train["fold"] != f).to_numpy()
    s1fit = fit & (train["source"] == "S1").to_numpy()
    g1 = text_lr().fit(pre_tr[fit], train.loc[fit, "y_t1"])
    g2 = text_lr().fit(pre_tr[s1fit], train.loc[s1fit, "y_t2"])
    ai = list(g1.classes_).index("AI")
    rows = (src["fold"] == f).to_numpy()
    p0 = g1.predict_proba(pre_src[rows])[:, ai]
    y0 = g2.predict(pre_src[rows])
    for k in aug_text:
        judge[k].loc[rows, "p0"], judge[k].loc[rows, "y0"] = p0, y0
        judge[k].loc[rows, "p1"] = g1.predict_proba(pre_aug[k][rows])[:, ai]
        judge[k].loc[rows, "y1"] = g2.predict(pre_aug[k][rows])
E0 = enc(src["text"])
g2_rows, g1_vert = [], []
for k, t in aug_text.items():
    E1 = enc(t)
    sim = (E0 * E1).sum(1)
    j = judge[k]
    reason = g2_gate(sim, j["y0"].to_numpy(), j["y1"].to_numpy(), j["p0"].astype(float).to_numpy(),
                     j["p1"].astype(float).to_numpy(), (t.str.strip() == src["text"].str.strip()).to_numpy())
    log_df = pd.DataFrame({"source_review_id": src["review_id"], "fold": src["fold"], "text_goc": src["text"],
                           "text_sinh": t, "sbert_sim": sim, "y_t2_goc_pred": j["y0"], "y_t2_sinh_pred": j["y1"],
                           "p_ai_goc": j["p0"].astype(float), "p_ai_sinh": j["p1"].astype(float),
                           "ly_do_loai": reason})
    log_df.to_csv(OUT / f"g2_log_{k}.csv.gz", index=False, encoding="utf-8")
    ok = (reason == "").to_numpy()
    flip = float((j["y0"] != j["y1"]).mean())
    filt = 1 - ok.mean()
    g2_rows.append({"phuong_phap": k, "n_goc": len(src), "n_qua_g2": int(ok.sum()), "ty_le_loai": filt,
                    "sbert_tb": float(sim.mean()), "ty_le_sbert_duoi_0_85": float((sim < SIM_MIN).mean()),
                    "ty_le_lat_nhan": flip, "dp_ai_tb": float((j["p1"].astype(float) - j["p0"].astype(float)).mean()),
                    "ty_le_p_ai_tang_qua_delta": float(((j["p1"].astype(float) - j["p0"].astype(float)) > DELTA).mean()),
                    "ty_le_trung_nguyen_van": float(reason.str.contains("trung_nguyen_van").mean()),
                    "lat_nhan_duoi_5pct": flip < 0.05, "loai_duoi_30pct": filt <= MAX_FILTER,
                    "ket_luan_g2": "ĐẠT" if (filt <= MAX_FILTER and flip < 0.05) else "TRƯỢT"})
    new = src[ok].copy()
    new["source_review_id"] = new["review_id"]
    new["review_id"] = new["review_id"] + f"__aug_{k}"
    new["text"] = t[ok].to_numpy()
    new["is_aug"], new["aug_method"] = 1, k
    new = new.drop(columns=["split"], errors="ignore")
    summary[f"u5_{k}_file"] = save(new, f"u5_aug_{k}.parquet")
    # G1 dọc: probe "dòng sinh vs dòng gốc" trên đặc trưng phong cách (cùng fold với dòng gốc)
    Xg = pd.concat([stylometry(src["text"][ok]), stylometry(new["text"].reset_index(drop=True)).set_index(src.index[ok])])
    yg = np.r_[np.zeros(ok.sum()), np.ones(ok.sum())]
    g1_rows.append({"ung_vien": f"U5-{k}", "probe": "dòng sinh vs dòng gốc (phong cách)",
                    "auc": probe_auc(Xg.reset_index(drop=True), yg, np.r_[src["fold"][ok], src["fold"][ok]])})
    log(f"U5 {k}: qua G2 {ok.sum():,}/{len(src):,}, lật nhãn {flip:.3f}")

g1 = pd.DataFrame(g1_rows)
g1["ket_luan_g1"] = np.select([g1["auc"].isna(), g1["auc"] >= 0.90, g1["auc"] >= 0.70],
                              ["không áp dụng", "CHẶN (≥ 0,90)", "cần giải thích (0,70–0,90)"], "ĐẠT (< 0,70)")
g1.to_csv(OUT / "g1_probe.csv", index=False, encoding="utf-8")
psi_df = pd.DataFrame(psi_rows)
psi_df["dat_psi_0_10"] = psi_df["psi_train_val"] < 0.10
psi_df.to_csv(OUT / "g4_psi.csv", index=False, encoding="utf-8")
g2t = pd.DataFrame(g2_rows)
g2t.to_csv(OUT / "g2_tong_hop.csv", index=False, encoding="utf-8")

# ============================================================================ Bảng thử nhanh
bang = pd.DataFrame([
    {"ma": "U1", "ten": "E_Nhóm", "loai": "Ngang", "trang_thai": "task 30 (Kiệt) dựng từ cluster_oof của task 29"},
    {"ma": "U2", "ten": "E_Hồi_quy", "loai": "Ngang", "trang_thai": "task 30 (Kiệt)"},
    {"ma": "U3", "ten": "E_LM_Style", "loai": "Ngang", "trang_thai": "đã tính (u3_lm_style.parquet)"},
    {"ma": "U4", "ten": "E_Sem_Context", "loai": "Ngang", "trang_thai": "đã tính (u4_sem_context.parquet)"},
    {"ma": "U5-eda", "ten": "E_Aug_HumanAuth (EDA)", "loai": "Dọc", "trang_thai": "đã sinh + lọc G2"},
    {"ma": "U5-bt", "ten": "E_Aug_HumanAuth (back-translation)", "loai": "Dọc", "trang_thai": "đã sinh + lọc G2"},
])
bang["g1_auc_lon_nhat"] = bang["ma"].map(g1.dropna(subset=["auc"]).groupby("ung_vien")["auc"].max())
bang["g4_psi_lon_nhat"] = bang["ma"].map(psi_df.groupby("ung_vien")["psi_train_val"].max())
bang["g2"] = bang["ma"].map({f"U5-{r['phuong_phap']}": r["ket_luan_g2"] for r in g2_rows})
bang["delta_macro_f1_val_seed317"] = "chờ runner task 30"
bang.to_csv(OUT / "bang_thu_nhanh.csv", index=False, encoding="utf-8")

summary.update({"g1": g1.to_dict("records"), "g2": g2_rows, "psi_max": psi_df.groupby("ung_vien")["psi_train_val"].max().to_dict(),
                "n_human_authentic_s1_train": len(src), "thoi_gian_giay": round(time.time() - t0)})
(OUT / "thu_nhanh_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
log("xong")
