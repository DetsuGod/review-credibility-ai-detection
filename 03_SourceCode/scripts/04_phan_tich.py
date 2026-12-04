"""Task 29 — Bước 5, phần phân tích (plan mục 8.1).

Chạy: $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/04_phan_tich.py

1. Biểu diễn: TF-IDF(1-2gram) -> SVD 128 -> L2, fit trên train. Embedding MiniLM nếu đã có sẵn ở máy.
2. Gom cụm: KMeans (baseline, chọn k), GMM (chọn k theo BIC), Agglomerative Ward, HDBSCAN.
3. Ngoại lai: IsolationForest, LOF (novelty), IQR trên độ dài và độ lệch rating.
4. Đánh giá 4 góc: nội bộ, bên ngoài, trực quan, nghiệp vụ.
5. Bàn giao OOF cho task 30: 04_Data/enriched/cluster_oof.parquet (train OOF + val). Không mở test.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, average_precision_score, calinski_harabasz_score,  # noqa: E402
                             davies_bouldin_score, pairwise_distances_argmin, roc_auc_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed, stability_seeds  # noqa: E402
from src.data.split import content_sha256, load_split  # noqa: E402
from src.mining.cluster import (external_scores, make_representation,  # noqa: E402
                                oof_features, precision_at_k)
from src.paths import ENRICHED_DATA, RESULTS  # noqa: E402

SEED = seed()
OUT = RESULTS / "b5_phan_tich_lam_giau"
OUT.mkdir(parents=True, exist_ok=True)
ENRICHED_DATA.mkdir(parents=True, exist_ok=True)
K_RANGE = range(2, 13)
K_NGHIEP_VU = range(4, 11)   # số nhóm đội kiểm duyệt theo dõi được (C8 §7.8: giới hạn k theo nghiệp vụ)
NGUONG_ON_DINH = 0.9
N_SAMPLE = 10000             # mẫu cố định cho Silhouette, Ward, HDBSCAN
t_start = time.time()
summary: dict = {"seed": SEED}


def log(msg):
    print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)


def timed(fn):
    t = time.time()
    r = fn()
    return r, time.time() - t


# =========================================================================== 1. dữ liệu + biểu diễn
train = load_split("train")
val = load_split("val")
log(f"train={len(train):,} val={len(val):,} (test không mở)")
y_ai = (train["y_t1"] == "AI").to_numpy().astype(int)
is_s1 = (train["source"] == "S1").to_numpy()
y_gia = (train["y_t2"] == "Gia").to_numpy().astype(int)   # chỉ có nghĩa trên dòng S1
lop4 = (train["source"] + "-" + train["label_raw"].astype(str)).to_numpy()

rep = make_representation(SEED)
X, t_rep = timed(lambda: rep.fit_transform(train["text"].fillna("")))
tfidf = rep.named_steps["tfidfvectorizer"]
svd = rep.named_steps["truncatedsvd"]
summary["bieu_dien"] = {"tfidf_vocab": len(tfidf.vocabulary_), "svd_dim": X.shape[1],
                        "svd_explained_var": float(svd.explained_variance_ratio_.sum()), "giay": t_rep}
log(f"X={X.shape}, SVD giải thích {svd.explained_variance_ratio_.sum():.3f} phương sai")

rng = np.random.default_rng(SEED)
smp = np.sort(rng.choice(len(X), N_SAMPLE, replace=False))
Xs = X[smp]


def internal(Xm, lab):
    keep = lab >= 0
    if len(np.unique(lab[keep])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": float(silhouette_score(Xm[keep], lab[keep], metric="cosine")),
            "davies_bouldin": float(davies_bouldin_score(Xm[keep], lab[keep])),
            "calinski_harabasz": float(calinski_harabasz_score(Xm[keep], lab[keep]))}


# =========================================================================== 2. chọn k
rows = []
for k in K_RANGE:
    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    stab = []
    for s in stability_seeds():
        sub = np.random.default_rng(s).choice(len(X), int(0.8 * len(X)), replace=False)
        stab.append(adjusted_rand_score(km.labels_, KMeans(k, n_init=3, random_state=s).fit(X[sub]).predict(X)))
    rows.append({"k": k, "sse": float(km.inertia_), **internal(Xs, km.labels_[smp]),
                 "on_dinh_ari_tb": float(np.mean(stab)), "on_dinh_ari_min": float(np.min(stab))})
    log(f"KMeans k={k}: sil={rows[-1]['silhouette']:.4f} ARI ổn định={np.mean(stab):.3f}")
chon_k = pd.DataFrame(rows)
# Silhouette văn bản thấp và tăng theo k (C8 §7.8) nên chỉ xét k trong khoảng nghiệp vụ có
# ARI ổn định tối thiểu >= 0,9 (C8 §6.5), rồi lấy Silhouette lớn nhất.
cand = chon_k[chon_k["k"].isin(K_NGHIEP_VU) & (chon_k["on_dinh_ari_min"] >= NGUONG_ON_DINH)]
K_KM = int(cand.loc[cand["silhouette"].idxmax(), "k"])

rows = []
for k in K_RANGE:
    g = GaussianMixture(k, covariance_type="diag", random_state=SEED, reg_covar=1e-5).fit(X)
    rows.append({"k": k, "bic": float(g.bic(X)), "aic": float(g.aic(X))})
chon_k_gmm = pd.DataFrame(rows)
# BIC giảm đều đến k = 12 (n lớn, chiều cao) nên không chọn được k; dùng cùng k với KMeans để so sánh.
K_GMM_BIC = int(chon_k_gmm.loc[chon_k_gmm["bic"].idxmin(), "k"])
K_GMM = K_KM
chon_k.to_csv(OUT / "chon_k_kmeans.csv", index=False)
chon_k_gmm.to_csv(OUT / "chon_k_gmm.csv", index=False)
summary["chon_k"] = {"kmeans": K_KM, "gmm": K_GMM, "khoang_nghiep_vu": [min(K_NGHIEP_VU), max(K_NGHIEP_VU)],
                     "gmm_bic_min_tai": K_GMM_BIC, "gmm_bic_o_bien": K_GMM_BIC == max(K_RANGE),
                     "nguong_on_dinh_ari_min": NGUONG_ON_DINH}
log(f"chọn k: KMeans={K_KM}, GMM={K_GMM}")

fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
ax[0].plot(chon_k.k, chon_k.sse, "o-"); ax[0].set_title("SSE (khuỷu tay)")
ax[1].plot(chon_k.k, chon_k.silhouette, "o-"); ax[1].set_title("Silhouette (cosine, mẫu 10k)")
ax[2].plot(chon_k.k, chon_k.on_dinh_ari_tb, "o-"); ax[2].set_title("Ổn định: ARI 5 seed")
ax[3].plot(chon_k_gmm.k, chon_k_gmm.bic, "o-"); ax[3].set_title("GMM: BIC")
for a in ax[:3]:
    a.axvline(K_KM, ls="--", c="gray")
ax[3].axvline(K_GMM, ls="--", c="gray")
for a in ax:
    a.set_xlabel("k")
fig.tight_layout(); fig.savefig(OUT / "chon_k.png", dpi=130); plt.close(fig)

# =========================================================================== 3. 4 thuật toán gom cụm
algo, times = {}, {}
km, times["KMeans"] = timed(lambda: KMeans(K_KM, n_init=10, random_state=SEED).fit(X))
algo["KMeans"] = km.labels_
gmm, times["GMM"] = timed(lambda: GaussianMixture(K_GMM, covariance_type="diag", random_state=SEED,
                                                 reg_covar=1e-5).fit(X))
algo["GMM"] = gmm.predict(X)
ward, times["Agglomerative (Ward)"] = timed(lambda: AgglomerativeClustering(K_KM, linkage="ward").fit(Xs))
cent = np.vstack([Xs[ward.labels_ == c].mean(0) for c in range(K_KM)])
algo["Agglomerative (Ward)"] = pairwise_distances_argmin(X, cent)  # gán phần còn lại theo tâm gần nhất
hdb, times["HDBSCAN"] = timed(lambda: HDBSCAN(min_cluster_size=100, min_samples=10).fit(Xs))
hdb_lab = hdb.labels_
summary["hdbscan"] = {"n_cum": int(hdb_lab.max() + 1), "ty_le_nhieu": float((hdb_lab < 0).mean()),
                      "min_cluster_size": 100, "min_samples": 10, "fit_tren": N_SAMPLE}
log(f"HDBSCAN: {hdb_lab.max() + 1} cụm, nhiễu {(hdb_lab < 0).mean():.1%}")

rows = []
for name in ["KMeans", "GMM", "Agglomerative (Ward)", "HDBSCAN"]:
    if name == "HDBSCAN":
        lab_s, idx = hdb_lab, smp
        keep = hdb_lab >= 0
    else:
        lab_s, idx = algo[name][smp], smp
        keep = np.ones(len(idx), bool)
    full_lab = algo.get(name)
    r = {"thuat_toan": name, "k": int(len(np.unique(lab_s[keep]))), "giay_fit": times[name],
         "danh_gia_tren": "toàn train" if name != "HDBSCAN" else f"mẫu {N_SAMPLE:,} (bỏ nhiễu)",
         "ty_le_nhieu": float((~keep).mean()), **internal(Xs, np.where(keep, lab_s, -1))}
    if full_lab is not None:
        lab_e, ids = full_lab, np.arange(len(X))
    else:
        lab_e, ids = lab_s[keep], idx[keep]
    for tag, ref in [("t1", train["y_t1"].to_numpy()), ("lop4", lop4), ("nguon", train["source"].to_numpy())]:
        for m, v in external_scores(ref[ids], lab_e).items():
            r[f"{m}_{tag}"] = v
    s1m = is_s1[ids]
    for m, v in external_scores(train["y_t2"].to_numpy()[ids][s1m], lab_e[s1m]).items():
        r[f"{m}_t2"] = v
    rows.append(r)
danh_gia = pd.DataFrame(rows)

# --------------------------------------------------------------------------- 3b. embedding câu (nếu có sẵn)
emb_status = "chưa chạy: all-MiniLM-L6-v2 chưa có trong cache, cần tải từ Hugging Face Hub"
try:
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    cache = ENRICHED_DATA / "emb_minilm_train.npy"
    if cache.exists():
        E = np.load(cache)
    else:
        E = st.encode(train["text"].fillna("").tolist(), batch_size=128, normalize_embeddings=True,
                      show_progress_bar=False)
        np.save(cache, E)
    kme, t_e = timed(lambda: KMeans(K_KM, n_init=10, random_state=SEED).fit(E))
    r = {"thuat_toan": "KMeans (MiniLM)", "k": K_KM, "giay_fit": t_e, "danh_gia_tren": "toàn train",
         "ty_le_nhieu": 0.0, **internal(E[smp], kme.labels_[smp])}
    for tag, ref in [("t1", train["y_t1"].to_numpy()), ("lop4", lop4), ("nguon", train["source"].to_numpy())]:
        for m, v in external_scores(ref, kme.labels_).items():
            r[f"{m}_{tag}"] = v
    for m, v in external_scores(train["y_t2"].to_numpy()[is_s1], kme.labels_[is_s1]).items():
        r[f"{m}_t2"] = v
    danh_gia = pd.concat([danh_gia, pd.DataFrame([r])], ignore_index=True)
    emb_status = "đã chạy"
except Exception as e:  # noqa: BLE001
    log(f"embedding: bỏ qua ({type(e).__name__})")
summary["embedding_minilm"] = emb_status
danh_gia.to_csv(OUT / "danh_gia_cum_noi_bo_ben_ngoai.csv", index=False)
log("đánh giá nội bộ + bên ngoài xong")

# =========================================================================== 4. hồ sơ cụm (KMeans) + nghiệp vụ
T = tfidf.transform(train["text"].fillna(""))
terms = np.array(tfidf.get_feature_names_out())
nchar = train["text"].fillna("").str.len().to_numpy()
prof = []
for c in range(K_KM):
    m = algo["KMeans"] == c
    w = np.asarray(T[m].mean(0)).ravel()
    prof.append({"cum": c, "n": int(m.sum()), "ty_trong": float(m.mean()), "ty_le_S1": float(is_s1[m].mean()),
                 "ty_le_AI": float(y_ai[m].mean()),
                 "ty_le_Gia_trong_S1": float(y_gia[m & is_s1].mean()) if (m & is_s1).any() else np.nan,
                 "do_dai_tb": float(nchar[m].mean()),
                 "top_tu": ", ".join(terms[np.argsort(-w)[:8]])})
ho_so = pd.DataFrame(prof)
ho_so.to_csv(OUT / "ho_so_cum_kmeans.csv", index=False)
nv = []
for name in ["KMeans", "GMM", "Agglomerative (Ward)"]:
    lab = algo[name]
    for c in np.unique(lab):
        m = lab == c
        nv.append({"thuat_toan": name, "cum": int(c), "n": int(m.sum()), "ty_le_S1": float(is_s1[m].mean()),
                   "ty_le_AI": float(y_ai[m].mean()),
                   "ty_le_Gia_trong_S1": float(y_gia[m & is_s1].mean()) if (m & is_s1).any() else np.nan})
pd.DataFrame(nv).to_csv(OUT / "ty_le_gia_ai_theo_cum.csv", index=False)

# trực quan: PCA 2D
p2 = PCA(2, random_state=SEED).fit_transform(Xs[:5000])
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, lab, title in [(ax[0], algo["KMeans"][smp[:5000]], f"KMeans k={K_KM}"),
                      (ax[1], hdb_lab[:5000], "HDBSCAN (xám = nhiễu)")]:
    a.scatter(p2[:, 0], p2[:, 1], c=np.where(lab < 0, -1, lab), cmap="tab10", s=4, alpha=.6,
              vmin=-1, vmax=max(9, lab.max()))
    a.set_title(title)
for g in np.unique(lop4):
    m = lop4[smp[:5000]] == g
    ax[2].scatter(p2[m, 0], p2[m, 1], s=4, alpha=.5, label=g)
ax[2].legend(markerscale=4); ax[2].set_title("Nhãn 4 nhóm (nguồn-nhãn)")
fig.tight_layout(); fig.savefig(OUT / "pca_2d.png", dpi=130); plt.close(fig)
log("hồ sơ cụm + PCA xong")

# =========================================================================== 5. bàn giao OOF (task 30)
(oof, ref, align_log), t_oof = timed(lambda: oof_features(train, K_KM, K_GMM, SEED))
val_feat = ref.transform(val)
handoff = pd.concat([
    pd.concat([train[["review_id", "fold"]].assign(split="train"), oof], axis=1),
    pd.concat([val[["review_id"]].assign(fold=-1, split="val"), val_feat], axis=1),
], ignore_index=True)
handoff.to_parquet(ENRICHED_DATA / "cluster_oof.parquet", index=False)
joblib.dump(ref, ENRICHED_DATA / "cluster_pipeline.joblib")
h = content_sha256(handoff)
file_sha = hashlib.sha256((ENRICHED_DATA / "cluster_oof.parquet").read_bytes()).hexdigest()
align_log.to_csv(OUT / "oof_can_chinh_hungarian.csv", index=False)
meta = {"task": 29, "nguoi_tao": "Lên", "file": "04_Data/enriched/cluster_oof.parquet",
        "content_sha256": h, "file_sha256": file_sha, "n_train": len(train), "n_val": len(val),
        "k_kmeans": K_KM, "k_gmm": K_GMM, "seed": SEED, "giay": t_oof,
        "cot": list(oof.columns),
        "cach_tinh": "train: OOF theo cột fold (fit 4 fold, gán fold còn lại), id cụm ánh xạ về mô hình "
                     "toàn train bằng Hungarian; val: mô hình fit trên toàn train. Test chưa chấm: dùng "
                     "04_Data/enriched/cluster_pipeline.joblib (.transform(df_test)) đúng 1 lần ở T6.",
        "dong_y_nghia_cot": {
            "km_cluster": "id cụm KMeans", "km_dist": "khoảng cách Euclid (trên vector L2) tới tâm gần nhất",
            "gmm_cluster": "id thành phần GMM", "gmm_maxprob": "xác suất thành phần lớn nhất",
            "gmm_p{j}": "xác suất từng thành phần", "if_score": "-score_samples IsolationForest (lớn = bất thường)",
            "lof_score": "-score_samples LOF novelty (≈1 bình thường, lớn = bất thường)",
            "len_log": "log(1+số ký tự)", "iqr_len_flag": "ngoài rào Tukey 1,5·IQR của len_log",
            "rating_dev": "rating − rating TB của sản phẩm (dòng thiếu product_id gom 1 nhóm)",
            "iqr_rating_flag": "ngoài rào Tukey của rating_dev"},
        "luu_y": ["Không có cột tỷ lệ Giả theo cụm: đó là đặc trưng E_Nhóm của task 30, cần tính OOF riêng.",
                  "rating_dev: S1 luôn 5 sao nên = 0 trên mọi dòng S1; chỉ có thông tin trên S2.",
                  "rating_dev, iqr_rating_flag dùng metadata: không đưa vào Tầng 1 (chỉ văn bản)."],
        "can_chinh": align_log.to_dict("records")}
(OUT / "cluster_oof_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
summary["ban_giao"] = {"content_sha256": h, "giay": t_oof,
                       "km_trung_id_min": float(align_log.km_trung_id.min()),
                       "gmm_trung_id_min": float(align_log.gmm_trung_id.min())}
log(f"bàn giao OOF xong ({t_oof:.0f}s), hash {h[:12]}")

# =========================================================================== 6. đánh giá ngoại lai (trên điểm OOF)
sus = pd.read_csv(RESULTS / "b4_cldl" / "nghi_sai_nhan_cleanlab.csv", usecols=["tang", "review_id"])
sus_t1 = train["review_id"].isin(sus.loc[sus.tang == "T1", "review_id"]).to_numpy().astype(int)
sus_t2 = train["review_id"].isin(sus.loc[sus.tang == "T2", "review_id"]).to_numpy().astype(int)
is_s2 = ~is_s1
SCORES = {"IsolationForest": oof["if_score"].to_numpy(), "LOF (novelty)": oof["lof_score"].to_numpy(),
          "IQR độ dài": oof["iqr_len_flag"].to_numpy().astype(float),
          "IQR độ lệch rating (S2)": oof["iqr_rating_flag"].to_numpy().astype(float),
          "Khoảng cách tâm KMeans": oof["km_dist"].to_numpy()}
TARGETS = {"AI (T1, toàn train)": (y_ai, np.ones(len(train), bool)),
           "Giả (T2, dòng S1)": (y_gia, is_s1),
           "cleanlab nghi sai T1": (sus_t1, np.ones(len(train), bool)),
           "cleanlab nghi sai T2 (dòng S1)": (sus_t2, is_s1)}
rows = []
for sname, sc in SCORES.items():
    binary = set(np.unique(sc)) <= {0.0, 1.0}
    for tname, (yt, mask) in TARGETS.items():
        if sname.endswith("(S2)"):
            mask = mask & is_s2
        if mask.sum() == 0 or yt[mask].sum() == 0:
            continue
        y_, s_ = yt[mask], sc[mask]
        base = float(y_.mean())
        r = {"phuong_phap": sname, "muc_tieu": tname, "n": int(mask.sum()), "ty_le_nen": base}
        if binary:
            flag = s_ > 0
            r.update({"n_canh_bao": int(flag.sum()),
                      "precision_canh_bao": float(y_[flag].mean()) if flag.any() else np.nan})
            r["lift"] = r["precision_canh_bao"] / base if flag.any() else np.nan
        else:
            k1 = max(1, int(0.01 * len(s_)))
            r.update({"roc_auc": float(roc_auc_score(y_, s_)), "pr_auc_ap": float(average_precision_score(y_, s_)),
                      "p_at_100": precision_at_k(y_, s_, 100), "p_at_500": precision_at_k(y_, s_, 500),
                      "p_at_top1pct": precision_at_k(y_, s_, k1)})
            r["lift"] = r["p_at_top1pct"] / base
        rows.append(r)
ngoai_lai = pd.DataFrame(rows)
ngoai_lai.to_csv(OUT / "danh_gia_ngoai_lai.csv", index=False)

top = {n: set(np.argsort(-SCORES[n])[:int(0.01 * len(train))]) for n in
       ["IsolationForest", "LOF (novelty)", "Khoảng cách tâm KMeans"]}
top["IQR độ dài"] = set(np.flatnonzero(SCORES["IQR độ dài"] > 0))
names = list(top)
jac = pd.DataFrame([[len(top[a] & top[b]) / max(1, len(top[a] | top[b])) for b in names] for a in names],
                   index=names, columns=names)
jac.to_csv(OUT / "ngoai_lai_jaccard_top1pct.csv")

ex = train[["review_id", "source", "label_raw", "text"]].assign(
    if_score=SCORES["IsolationForest"], lof_score=SCORES["LOF (novelty)"])
ex["text"] = ex["text"].fillna("").str.slice(0, 160)
pd.concat([ex.nlargest(10, "if_score").assign(theo="IsolationForest"),
           ex.nlargest(10, "lof_score").assign(theo="LOF (novelty)")]).to_csv(
    OUT / "vi_du_ngoai_lai.csv", index=False)
summary["ngoai_lai"] = {"ty_le_canh_bao_iqr_do_dai": float(SCORES["IQR độ dài"].mean()),
                        "ty_le_canh_bao_iqr_rating_s2": float(SCORES["IQR độ lệch rating (S2)"][is_s2].mean())}
log("đánh giá ngoại lai xong")

# =========================================================================== 7. khung 5 tiêu chí
K5 = [
    ("KMeans", "1957/1967 (Lloyd, MacQueen)", "Gom cụm phân hoạch, dựa trên tâm",
     "Lặp gán điểm vào tâm gần nhất rồi cập nhật tâm, cực tiểu SSE; trên vector L2 tương đương gom theo cosine",
     "Nhanh O(nkdt), dễ giải thích, có tâm để tính khoảng cách cho E_Nhóm, gán dòng mới trực tiếp",
     "Phải chọn k; giả định cụm cầu, kích thước gần nhau; nhạy ngoại lai và khởi tạo"),
    ("GMM", "1977 (EM: Dempster, Laird, Rubin)", "Gom cụm dựa trên mô hình xác suất",
     "Dữ liệu là hỗn hợp k phân phối Gauss; EM ước lượng tham số, mỗi điểm có xác suất thuộc từng thành phần",
     "Cho xác suất mềm (gmm_p*), cụm hình elip, chọn k bằng BIC",
     "Chậm hơn KMeans; dễ suy biến ở chiều cao (dùng hiệp phương sai chéo); BIC có thể giảm mãi khi n lớn"),
    ("Agglomerative (Ward)", "1963 (Ward)", "Gom cụm phân cấp, gộp dần",
     "Bắt đầu mỗi điểm một cụm, mỗi bước gộp hai cụm làm SSE tăng ít nhất; cắt dendrogram tại k",
     "Không cần khởi tạo, cho cấu trúc lồng nhau, kết quả tất định",
     "O(n²) bộ nhớ nên chỉ fit trên mẫu 10k rồi gán phần còn lại theo tâm; không gán trực tiếp dòng mới"),
    ("HDBSCAN", "2013 (Campello, Moulavi, Sander)", "Gom cụm dựa trên mật độ, phân cấp",
     "Dựng cây phân cấp theo khoảng cách tiếp cận lõi, giữ các cụm bền vững nhất; điểm mật độ thấp là nhiễu",
     "Không cần k, cụm hình dạng bất kỳ, tự tách nhiễu, mật độ thay đổi",
     "Tốn bộ nhớ (fit trên mẫu); ở chiều cao dễ dồn phần lớn điểm vào nhiễu; không có predict cho dòng mới"),
    ("IsolationForest", "2008 (Liu, Ting, Zhou)", "Ngoại lai, cây ngẫu nhiên (không dùng khoảng cách)",
     "Điểm bất thường bị cô lập sau ít lần chia ngẫu nhiên; điểm = độ sâu cô lập trung bình đã chuẩn hoá c(n)",
     "Nhanh, chịu được chiều cao, chấm điểm dòng mới nhanh",
     "Chỉ thấy bất thường toàn cục; cần ngưỡng/contamination; điểm khó diễn giải theo từng đặc trưng"),
    ("LOF (novelty)", "2000 (Breunig và cộng sự)", "Ngoại lai dựa trên mật độ cục bộ",
     "So mật độ tiếp cận cục bộ của điểm với mật độ của k láng giềng; LOF ≈ 1 bình thường, lớn hơn 1 là thưa hơn xung quanh",
     "Bắt ngoại lai cục bộ giữa các cụm mật độ khác nhau; novelty=True chấm dòng mới không rò",
     "O(n²) khoảng cách (fit trên mẫu 20k); nhạy n_neighbors; chậm khi chấm nhiều dòng"),
    ("IQR (Tukey)", "1977 (Tukey)", "Ngoại lai thống kê đơn biến",
     "Điểm ngoài [Q1 − 1,5·IQR, Q3 + 1,5·IQR] là ngoại lai; áp lên log độ dài và độ lệch rating",
     "Rất đơn giản, giải thích được, không bị hiệu ứng che lấp như Z-score",
     "Chỉ một biến mỗi lần; độ lệch rating vô nghĩa với S1 (luôn 5 sao); 'dài' không đồng nghĩa với 'giả'"),
]
k5 = pd.DataFrame(K5, columns=["thuat_toan", "thoi_gian_ra_doi", "loai_mo_hinh", "y_tuong", "uu_diem", "nhuoc_diem"])
_, times["IsolationForest"] = timed(lambda: IsolationForest(n_estimators=200, random_state=SEED, n_jobs=1).fit(X))
_lof_idx = np.random.default_rng(SEED).choice(len(X), 20000, replace=False)
_, times["LOF (novelty)"] = timed(lambda: LocalOutlierFactor(20, novelty=True, algorithm="brute").fit(X[_lof_idx]))
_, times["IQR (Tukey)"] = timed(lambda: np.percentile(oof["len_log"], [25, 75]))
k5["giay_fit_do_duoc"] = k5["thuat_toan"].map(times).round(2)
k5.to_csv(OUT / "khung_5_tieu_chi.csv", index=False)

# =========================================================================== 8. tóm tắt
best = danh_gia.set_index("thuat_toan")
summary["cum"] = {n: {"silhouette": float(best.loc[n, "silhouette"]), "ari_t1": float(best.loc[n, "ari_t1"]),
                      "nmi_lop4": float(best.loc[n, "nmi_lop4"]), "nmi_nguon": float(best.loc[n, "nmi_nguon"]),
                      "purity_t2": float(best.loc[n, "purity_t2"])} for n in best.index}
summary["giay_tong"] = time.time() - t_start
(OUT / "phan_tich_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
log("xong")
