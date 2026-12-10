"""Task 31 (bản v1) — tính ứng viên làm giàu thuần văn bản và các cổng G1, G2, G4 (PSI).

Chạy: $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/05_thu_nhanh_lam_giau.py
Sau đó chạy 06_thu_nhanh_g3.py để có Δ Macro-F1 trên val.

Shortlist theo PRE_REGISTRATION §3.1 bản v1 (task 28):
- U1 E_Nhóm: ``04_Data/enriched/e_nhom.parquet`` của task 30 (Kiệt, chạy ``scripts/05_enrich_b5.py``), các cột
  ``CLUSTER_CONTINUOUS_COLS`` (bỏ id cụm vì KMeans không ổn định qua fold trên OpSpam); Tầng 2 thêm tỷ lệ Giả theo cụm
  OOF ``cluster_fake_rate_km/gmm`` (Tầng 1 cấm các cột này theo ``TIER1_FORBIDDEN_ENRICH_COLS``).
- U2 E_Hồi_quy (chỉ Tầng 2): ``e_hq.parquet`` của task 30, cột ``E_HQ_POLARITY_COLS``. Kèm "U2 tạm" do script này tự tính
  (TF-IDF + LR dự đoán ``polarity``, OOF theo fold) để đối chiếu.
- U3 E_LM_Style (chỉ Tầng 1, chỉ S2): GLTR + log-perplexity GPT-2 nhỏ + phong cách; kèm ablation bỏ dấu câu cuối.
- U4 E_Sem_Style (chỉ Tầng 2): cosine lớn nhất tới review train khác thực thể (MiniLM), tâm lý-ngôn ngữ Ott 2011, VADER.
- U5 E_Aug_Text (dọc, chỉ train OpSpam 959 dòng, cả 2 lớp): EDA alpha=0,1 và dịch ngược en->de->en, lọc qua G2.

Văn bản đầu vào: ``preprocess_text_series(model_input(df)["text"])``, cùng hàm của baseline task 13/14.
Không dùng LLM (plan 9.5 không áp dụng). Không mở test. Chạy lần lượt từng mô hình GPU, giải phóng trước khi nạp mô hình sau.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed  # noqa: E402
from src.data.columns import model_input  # noqa: E402
from src.data.split import content_sha256, load_split, psi  # noqa: E402
from src.enrich.candidates import (back_translate, eda_augment, entity_key, g2_gate, gltr_features,  # noqa: E402
                                   max_sim_other_entity, polarity_regression, probe_auc, probe_auc_multiclass,
                                   psycholinguistic, strip_final_punct, stylometry)
from src.enrich.features import CLUSTER_CONTINUOUS_COLS, E_HQ_POLARITY_COLS  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = seed()
OUT = RESULTS / "h1_nang_cao" / "thu_nhanh"
CACHE = ENRICHED_DATA / "_cache_t31_v1"
CACHE.mkdir(parents=True, exist_ok=True)
SBERT = "sentence-transformers/all-MiniLM-L6-v2"
SIM_MIN, DELTA, EDA_ALPHA, MAX_FILTER, MAX_FLIP = 0.85, 0.05, 0.1, 0.30, 0.05
U1_T1 = list(CLUSTER_CONTINUOUS_COLS)
U1_T2 = U1_T1 + ["cluster_fake_rate_km", "cluster_fake_rate_gmm"]
U2_COLS = list(E_HQ_POLARITY_COLS)
VERSIONS = {"v1_opspam": "T2_v1_opspam", "v1_deception": "T2_v1_deception"}
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean(df: pd.DataFrame) -> pd.Series:
    return preprocess_text_series(model_input(df)["text"]).reset_index(drop=True)


def cached(name: str, ids: pd.Series, fn) -> pd.DataFrame:
    """Cache theo tên + sha256 danh sách review_id (tránh nạp nhầm bản cũ thẳng hàng theo vị trí)."""
    key = hashlib.sha256("\n".join(ids.astype(str)).encode()).hexdigest()[:12]
    p = CACHE / f"{name}_{key}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = fn().reset_index(drop=True)
    df.to_parquet(p, index=False)
    return df


def save(df: pd.DataFrame, name: str) -> dict:
    p = ENRICHED_DATA / name
    df = df.reset_index(drop=True)
    df.to_parquet(p, index=False)
    return {"file": f"04_Data/enriched/{name}", "rows": len(df), "bytes": p.stat().st_size,
            "file_sha256": sha(p), "content_sha256": content_sha256(df)}


def free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def g1_label(auc: float) -> str:
    if auc != auc:
        return "không áp dụng"
    return "CHẶN (≥ 0,90)" if auc >= 0.90 else ("cần giải thích (0,70–0,90)" if auc >= 0.70 else "ĐẠT (< 0,70)")


def psi_rows(name: str, feats: pd.DataFrame, is_tr: np.ndarray) -> list[dict]:
    return [{"ung_vien": name, "dac_trung": c,
             "psi_train_val": psi(feats.loc[is_tr, c].dropna(), feats.loc[~is_tr, c].dropna())} for c in feats.columns]


def t2_probes(name: str, feats: pd.DataFrame, d: pd.DataFrame) -> list[dict]:
    """G1 Tầng 2 trên train: probe thực thể (chỉ dòng có entity) và probe y_t2 (tham khảo, không phải rò rỉ)."""
    tr = (d["split"] == "train").to_numpy()
    has_e = tr & d["entity"].notna().to_numpy()
    X, dd = feats[tr].reset_index(drop=True), d[tr].reset_index(drop=True)
    return [
        {"ung_vien": name, "probe": "entity (thực thể, StratifiedKFold theo dòng, AUC OvR macro)",
         "n": int(has_e.sum()), "auc": probe_auc_multiclass(feats[has_e].reset_index(drop=True), d.loc[has_e, "entity"].to_numpy())},
        {"ung_vien": name, "probe": "y_t2 (Giả/Thật) — tham khảo độ hữu ích, không phải rò rỉ", "n": int(tr.sum()),
         "auc": probe_auc(X, (dd["y_t2"] == "Gia").to_numpy(), dd["fold"].to_numpy())},
    ] + ([  # Deception: tỷ lệ Giả khác nhau theo lĩnh vực (bác sĩ 64%), nên đặc trưng đoán được lĩnh vực là đường tắt
        {"ung_vien": name, "probe": "domain (lĩnh vực, như probe nguồn)", "n": int(tr.sum()),
         "auc": probe_auc_multiclass(X, dd["domain"].to_numpy())}] if dd["domain"].nunique() > 1 else [])


import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
data = {}
for v in VERSIONS:
    tr, va = (load_split(s, processed_dir=PROCESSED_DATA / v) for s in ("train", "val"))
    tr["split"], va["split"] = "train", "val"
    data[v] = pd.concat([tr, va], ignore_index=True)
op = data["v1_opspam"]
s2 = op[op["source"] == "S2"].reset_index(drop=True)
t2 = {"v1_opspam": op[op["source"] == "S1"].reset_index(drop=True), "v1_deception": data["v1_deception"]}
s2_text = clean(s2)
t2_text = {v: clean(d) for v, d in t2.items()}
log(f"S2 train+val={len(s2):,}; OpSpam={len(t2['v1_opspam']):,}; Deception={len(t2['v1_deception']):,}; thiết bị={DEV}; test không mở")

out = {v: {"g1": [], "psi": [], "summary": {"seed": SEED, "khong_dung_llm": True, "data_version": v}} for v in VERSIONS}

# ============================================================================ U3 (Tầng 1, S2) — GPT-2
def _u3(texts):
    def fn():
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        m = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV)
        lm = gltr_features(texts, m, tok, DEV, batch_size=16, max_len=256)
        del m
        free_gpu()
        return pd.concat([lm, stylometry(texts)], axis=1)
    return fn


u3 = cached("u3_s2", s2["review_id"], _u3(s2_text))
u3_abl = cached("u3_s2_bo_dau_cuoi", s2["review_id"], _u3(strip_final_punct(s2_text)))
U3_COLS = list(u3.columns)
log(f"U3 xong: {U3_COLS}")
s2_tr = (s2["split"] == "train").to_numpy()
y_ai = (s2.loc[s2_tr, "y_t1"] == "AI").to_numpy()
f_s2 = s2.loc[s2_tr, "fold"].to_numpy()
o = out["v1_opspam"]
o["g1"] += [
    {"ung_vien": "U3", "probe": "y_t1 (AI/Người) trên S2", "n": int(s2_tr.sum()), "auc": probe_auc(u3[s2_tr], y_ai, f_s2)},
    {"ung_vien": "U3 (ablation bỏ dấu câu cuối)", "probe": "y_t1 (AI/Người) trên S2", "n": int(s2_tr.sum()),
     "auc": probe_auc(u3_abl[s2_tr], y_ai, f_s2)},
]
for c in ["lm_top10", "lm_log_ppl", "sty_flesch", "sty_ttr", "sty_sent_len"]:
    o["g1"].append({"ung_vien": f"U3 [{c}]", "probe": "y_t1 trên S2, chỉ 1 cột", "n": int(s2_tr.sum()),
                    "auc": probe_auc(u3.loc[s2_tr, [c]], y_ai, f_s2)})
o["psi"] += psi_rows("U3", u3, s2_tr)
o["summary"]["u3_file"] = save(pd.concat([s2[["review_id", "split"]], u3], axis=1), "u3_lm_style_v1_opspam.parquet")

# ============================================================================ U5 sinh văn bản (OpSpam train) — Marian
src = t2["v1_opspam"][t2["v1_opspam"]["split"] == "train"].reset_index(drop=True)
src_text = t2_text["v1_opspam"][(t2["v1_opspam"]["split"] == "train").to_numpy()].reset_index(drop=True)
rng = np.random.default_rng(SEED)
aug = {"eda": cached("u5_eda", src["review_id"], lambda: pd.DataFrame({"t": [eda_augment(t, EDA_ALPHA, rng) for t in src_text]}))["t"]}


def _bt():
    from transformers import MarianMTModel, MarianTokenizer
    pairs = [(MarianTokenizer.from_pretrained(m), MarianMTModel.from_pretrained(m).to(DEV))
             for m in ["Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"]]
    res = pd.DataFrame({"t": back_translate(src_text, pairs[0], pairs[1], DEV).to_numpy()})
    del pairs
    free_gpu()
    return res


aug["bt"] = cached("u5_bt", src["review_id"], _bt)["t"]
aug = {k: preprocess_text_series(v.reset_index(drop=True)) for k, v in aug.items()}
log("U5 sinh xong")

# ============================================================================ SBERT: U4 + độ giống U5
from sentence_transformers import SentenceTransformer  # noqa: E402

sbert = SentenceTransformer(SBERT, device=DEV)


def enc(texts):
    return sbert.encode(list(pd.Series(texts).fillna("").astype(str)), batch_size=128,
                        normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)


def _u4(d, texts):
    def fn():
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            sia = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            sia = SentimentIntensityAnalyzer()
        E = enc(texts)
        key = entity_key(d["entity"], d["review_id"])
        tr = (d["split"] == "train").to_numpy()
        f = d["fold"].to_numpy()
        ms = np.empty(len(d), dtype=np.float32)
        ms[tr] = max_sim_other_entity(E[tr], key[tr], f[tr], E[tr], key[tr], f[tr])
        ms[~tr] = max_sim_other_entity(E[~tr], key[~tr], None, E[tr], key[tr], f[tr])
        psy = psycholinguistic(texts, sia)
        return pd.concat([pd.DataFrame({"sem_max_sim_other_entity": ms}), psy.reset_index(drop=True)], axis=1)
    return fn


u4 = {v: cached(f"u4_{v}", d["review_id"], _u4(d, t2_text[v])) for v, d in t2.items()}
sims = {k: (enc(src_text) * enc(t)).sum(1) for k, t in aug.items()}
del sbert
free_gpu()
log("U4 + SBERT U5 xong")

# ============================================================================ U1, U2, G1/G4 Tầng 2
e_nhom = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet")
e_hq = pd.read_parquet(ENRICHED_DATA / "e_hq.parquet")


def take(tab, pham_vi, ids, cols):
    t = tab[tab["pham_vi"] == pham_vi].set_index("review_id").reindex(ids)[cols].reset_index(drop=True)
    assert t.notna().all().all(), f"{pham_vi} thiếu dòng"
    return t.astype(float)


for v, d in t2.items():
    o = out[v]
    tr = (d["split"] == "train").to_numpy()
    # U1
    u1 = take(e_nhom, VERSIONS[v], d["review_id"], U1_T2)
    u2_kiet = take(e_hq, VERSIONS[v], d["review_id"], U2_COLS)
    # U2 (OOF theo fold trên train; val từ mô hình fit toàn train)
    txt = t2_text[v]
    u2 = pd.DataFrame(index=d.index, columns=["pol_hat", "pol_bat_dinh"], dtype=float)
    for f in sorted(d.loc[tr, "fold"].unique()):
        fit, rows = tr & (d["fold"] != f).to_numpy(), tr & (d["fold"] == f).to_numpy()
        u2.loc[rows] = polarity_regression(txt[fit], d.loc[fit, "polarity"], txt[rows], SEED).to_numpy()
    u2.loc[~tr] = polarity_regression(txt[tr], d.loc[tr, "polarity"], txt[~tr], SEED).to_numpy()
    u2 = u2.astype(float)
    for name, feats in [("U1", u1), ("U2", u2_kiet), ("U2 tạm", u2), ("U4", u4[v])]:
        o["g1"] += t2_probes(name, feats, d)
        o["psi"] += psi_rows(name, feats, tr)
    o["g1"].append({"ung_vien": "U2 tạm", "probe": "polarity (đích hồi quy, đo độ khớp OOF, không phải rò rỉ)",
                    "n": int(tr.sum()), "auc": probe_auc(u2[tr], (d.loc[tr, "polarity"] == "pos").to_numpy(), d.loc[tr, "fold"].to_numpy())})
    ids = d[["review_id", "split"]]
    o["summary"]["u2_tam_file"] = save(pd.concat([ids, u2], axis=1), f"u2_hoi_quy_cuc_tinh_{v}.parquet")
    o["summary"]["u4_file"] = save(pd.concat([ids, u4[v]], axis=1), f"u4_sem_style_{v}.parquet")
    o["summary"]["u1_nguon"] = {"file": "04_Data/enriched/e_nhom.parquet (task 30)", "pham_vi": VERSIONS[v], "cot": U1_T2}
    o["summary"]["u2_nguon"] = {"file": "04_Data/enriched/e_hq.parquet (task 30)", "pham_vi": VERSIONS[v], "cot": U2_COLS}
o = out["v1_opspam"]
u1_t1 = take(e_nhom, "T1_S2_v1_opspam", s2["review_id"], U1_T1)
o["g1"].append({"ung_vien": "U1 (Tầng 1)", "probe": "y_t1 (AI/Người) trên S2", "n": int(s2_tr.sum()),
                "auc": probe_auc(u1_t1[s2_tr], y_ai, f_s2)})
o["psi"] += psi_rows("U1 (Tầng 1)", u1_t1, s2_tr)
log("U1, U2, G1/G4 xong")

# ============================================================================ U5 + G2 (OpSpam)
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

# Giám khảo p_AI = baseline Tầng 1 task 13 (TF-IDF 1-2 gram + LR, fit trên S2 train; chưa từng thấy OpSpam).
t1_judge = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
t1_judge.fit(s2_text[s2_tr], s2.loc[s2_tr, "y_t1"])
ai = list(t1_judge.classes_).index("AI")
p0 = t1_judge.predict_proba(src_text)[:, ai]
# Giám khảo nhãn Tầng 2 = baseline task 14 (TF-IDF + LR), OOF theo fold để x và x' đều chưa được nhìn thấy.
y0 = np.empty(len(src), dtype=object)
y1 = {k: np.empty(len(src), dtype=object) for k in aug}
for f in sorted(src["fold"].unique()):
    fit, rows = (src["fold"] != f).to_numpy(), (src["fold"] == f).to_numpy()
    j = build_tfidf_lr_text(seed_val=SEED).fit(src_text[fit], src.loc[fit, "y_t2"])
    y0[rows] = j.predict(src_text[rows])
    for k, t in aug.items():
        y1[k][rows] = j.predict(t[rows])
o = out["v1_opspam"]
o["g2"] = []
OUT_OP = OUT / "v1_opspam"
OUT_OP.mkdir(parents=True, exist_ok=True)
for k, t in aug.items():
    p1 = t1_judge.predict_proba(t)[:, ai]
    same = (t.str.strip() == src_text.str.strip()).to_numpy()
    reason = g2_gate(sims[k], y0, y1[k], p0, p1, same, SIM_MIN, DELTA)
    pd.DataFrame({"source_review_id": src["review_id"], "fold": src["fold"], "y_t2": src["y_t2"], "polarity": src["polarity"],
                  "text_goc": src_text, "text_sinh": t, "sbert_sim": sims[k], "y_t2_goc_pred": y0, "y_t2_sinh_pred": y1[k],
                  "p_ai_goc": p0, "p_ai_sinh": p1, "ly_do_loai": reason}).to_csv(OUT_OP / f"g2_log_{k}.csv.gz", index=False, encoding="utf-8")
    ok = (reason == "").to_numpy()
    flip, filt = float((y0 != y1[k]).mean()), float(1 - ok.mean())
    o["g2"].append({"phuong_phap": k, "n_goc": len(src), "n_qua_g2": int(ok.sum()), "ty_le_loai": filt,
                    "sbert_tb": float(sims[k].mean()), "ty_le_sbert_duoi_0_85": float((sims[k] < SIM_MIN).mean()),
                    "ty_le_lat_nhan": flip, "dp_ai_tb": float((p1 - p0).mean()),
                    "ty_le_p_ai_tang_qua_delta": float(((p1 - p0) > DELTA).mean()),
                    "ty_le_trung_nguyen_van": float(same.mean()),
                    "n_qua_g2_gia": int((ok & (src["y_t2"] == "Gia").to_numpy()).sum()),
                    "n_qua_g2_that": int((ok & (src["y_t2"] == "That").to_numpy()).sum()),
                    "lat_nhan_duoi_5pct": flip < MAX_FLIP, "loai_khong_qua_30pct": filt <= MAX_FILTER,
                    "ket_luan_g2": "ĐẠT" if (filt <= MAX_FILTER and flip < MAX_FLIP) else "TRƯỢT"})
    new = src[ok].copy()
    new["source_review_id"] = new["review_id"]
    new["review_id"] = new["review_id"] + f"__aug_{k}"
    new["text"] = t[ok].to_numpy()
    new["is_aug"], new["aug_method"] = 1, k
    o["summary"][f"u5_{k}_file"] = save(new.drop(columns=["split"]), f"u5_aug_{k}_v1_opspam.parquet")
    # G1 dọc: probe "dòng sinh vs dòng gốc" trên đặc trưng phong cách, cặp sinh–gốc cùng fold
    if ok.sum() >= 10:
        Xg = pd.concat([stylometry(src_text[ok]), stylometry(t[ok])], ignore_index=True)
        yg = np.r_[np.zeros(ok.sum()), np.ones(ok.sum())]
        fg = np.r_[src["fold"][ok], src["fold"][ok]]
        o["g1"].append({"ung_vien": f"U5-{k}", "probe": "dòng sinh vs dòng gốc (phong cách)", "n": int(2 * ok.sum()),
                        "auc": probe_auc(Xg, yg, fg)})
    log(f"U5 {k}: qua G2 {ok.sum():,}/{len(src):,}, lật nhãn {flip:.3f}, loại {filt:.3f}")

# ============================================================================ Ghi kết quả
for v, o in out.items():
    d = OUT / v
    d.mkdir(parents=True, exist_ok=True)
    g1 = pd.DataFrame(o["g1"])
    g1["ket_luan_g1"] = [("tham khảo" if ("tham khảo" in p or "polarity" in p) else g1_label(a)) for p, a in zip(g1["probe"], g1["auc"])]
    g1.to_csv(d / "g1_probe.csv", index=False, encoding="utf-8")
    ps = pd.DataFrame(o["psi"])
    ps["dat_psi_0_10"] = ps["psi_train_val"] < 0.10
    ps.to_csv(d / "g4_psi.csv", index=False, encoding="utf-8")
    if o.get("g2"):
        pd.DataFrame(o["g2"]).to_csv(d / "g2_tong_hop.csv", index=False, encoding="utf-8")
    o["summary"].update({"g1": g1.to_dict("records"), "g2": o.get("g2", []),
                         "psi_max": ps.groupby("ung_vien")["psi_train_val"].max().to_dict(),
                         "thoi_gian_giay": round(time.time() - t0)})
    (d / "thu_nhanh_summary.json").write_text(json.dumps(o["summary"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
log("xong")
