"""Task 29 — Bước 5, phần phân tích (plan mục 8.1) trên v1-opspam và v1-deception.

Chạy từ thư mục gốc DoAnFinal (sau task 21 vì phần đánh giá ngoại lai dùng danh sách nghi sai nhãn):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/04_phan_tich.py                  # cả 3 phạm vi, chạy lần lượt
    python 03_SourceCode/scripts/04_phan_tich.py --pham-vi t2_opspam

Ba phạm vi fit riêng (PRE_REGISTRATION U1: tách Tầng 1 trên S2 và Tầng 2 trên OpSpam/Deception):
- ``t1_s2``: S2 của v1-opspam (AI vs Người), đầu ra 06_Results/b5_phan_tich_lam_giau/v1_opspam/tang1_s2/
- ``t2_opspam``: S1 OpSpam (Thật vs Giả), đầu ra .../v1_opspam/tang2/
- ``t2_deception``: v1-deception, đầu ra .../v1_deception/tang2/

1. Biểu diễn: TF-IDF(1-2gram) -> SVD 128 -> L2, fit trên train; embedding all-MiniLM-L6-v2 (cache theo phạm vi).
2. Gom cụm: KMeans (baseline, chọn k), GMM, Agglomerative Ward, HDBSCAN. Chỉ dùng văn bản.
3. Ngoại lai: IsolationForest, LOF (novelty), IQR trên độ dài.
4. Đánh giá 4 góc: nội bộ, bên ngoài (nhãn; khách sạn, cực tính, lĩnh vực, danh mục), trực quan, nghiệp vụ.
5. Bàn giao OOF cho task 30: 04_Data/enriched/cluster_oof.parquet (train OOF + val, cột ``pham_vi``).
Không mở test.
"""
from __future__ import annotations

import argparse
import gc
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
from sklearn.metrics import (adjusted_rand_score, average_precision_score, calinski_harabasz_score,  # noqa: E402
                             davies_bouldin_score, pairwise_distances_argmin, roc_auc_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed, stability_seeds  # noqa: E402
from src.data.split import content_sha256, load_split  # noqa: E402
from src.mining.cluster import (clean_text, external_scores, make_representation,  # noqa: E402
                                oof_features, precision_at_k)
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS  # noqa: E402
from src.quality.dq import harmonize_category  # noqa: E402

SEED = seed()
B5 = RESULTS / "b5_phan_tich_lam_giau"
B4 = RESULTS / "b4_cldl"
K_NGHIEP_VU = range(4, 11)   # số nhóm đội kiểm duyệt theo dõi được (C8 §7.8)
NGUONG_ON_DINH = 0.9
SCOPES = {
    "t1_s2": dict(pham_vi="T1_S2_v1_opspam", data_version="v1-opspam", proc=PROCESSED_DATA / "v1_opspam",
                  rows=lambda d: d[d["source"] == "S2"], out=B5 / "v1_opspam" / "tang1_s2",
                  y="y_t1", pos="AI", ten_pos="AI", tang="T1", cleanlab=B4 / "v1_opspam" / "nghi_sai_nhan_cleanlab.csv",
                  k_range=range(2, 13), n_sample=5000, hdb_min=50, min_df=3,
                  ext={"danh_muc": lambda d: harmonize_category(d["category_raw"])}),
    "t2_opspam": dict(pham_vi="T2_v1_opspam", data_version="v1-opspam", proc=PROCESSED_DATA / "v1_opspam",
                      rows=lambda d: d[d["source"] == "S1"], out=B5 / "v1_opspam" / "tang2",
                      y="y_t2", pos="Gia", ten_pos="Giả", tang="T2", cleanlab=B4 / "v1_opspam" / "nghi_sai_nhan_cleanlab.csv",
                      k_range=range(2, 11), n_sample=None, hdb_min=15, min_df=2,
                      ext={"khach_san": lambda d: d["entity"], "cuc_tinh": lambda d: d["polarity"]}),
    "t2_deception": dict(pham_vi="T2_v1_deception", data_version="v1-deception", proc=PROCESSED_DATA / "v1_deception",
                         rows=lambda d: d, out=B5 / "v1_deception" / "tang2",
                         y="y_t2", pos="Gia", ten_pos="Giả", tang="T2",
                         cleanlab=B4 / "v1_deception" / "nghi_sai_nhan_cleanlab.csv",
                         k_range=range(2, 11), n_sample=None, hdb_min=15, min_df=2,
                         ext={"linh_vuc": lambda d: d["domain"], "cuc_tinh": lambda d: d["polarity"],
                              "nguoi_viet": lambda d: d["writer_type"]}),
}
t_start = time.time()


def log(msg):
    print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)


def timed(fn):
    t = time.time()
    r = fn()
    return r, time.time() - t


def internal(Xm, lab):
    keep = lab >= 0
    if len(np.unique(lab[keep])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": float(silhouette_score(Xm[keep], lab[keep], metric="cosine")),
            "davies_bouldin": float(davies_bouldin_score(Xm[keep], lab[keep])),
            "calinski_harabasz": float(calinski_harabasz_score(Xm[keep], lab[keep]))}


def minilm(texts: list[str], cache: Path, ids: pd.Series) -> tuple[np.ndarray | None, str]:
    """Embedding all-MiniLM-L6-v2 (không fit); cache kèm hash danh sách review_id để không dùng nhầm bản cũ."""
    key = hashlib.sha256("\n".join(ids.astype(str)).encode()).hexdigest()
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists() and json.loads(meta.read_text())["review_id_sha256"] == key:
        return np.load(cache), "đã chạy (đọc cache)"
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    except Exception as e:  # noqa: BLE001
        return None, f"bỏ qua: không nạp được all-MiniLM-L6-v2 ({type(e).__name__})"
    E = st.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(cache, E)
    meta.write_text(json.dumps({"review_id_sha256": key, "n": len(ids), "model": "all-MiniLM-L6-v2"}))
    return E, "đã chạy"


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
     "O(n²) bộ nhớ nên với S2 chỉ fit trên mẫu rồi gán phần còn lại theo tâm; không gán trực tiếp dòng mới"),
    ("HDBSCAN", "2013 (Campello, Moulavi, Sander)", "Gom cụm dựa trên mật độ, phân cấp",
     "Dựng cây phân cấp theo khoảng cách tiếp cận lõi, giữ các cụm bền vững nhất; điểm mật độ thấp là nhiễu",
     "Không cần k, cụm hình dạng bất kỳ, tự tách nhiễu, mật độ thay đổi",
     "Tốn bộ nhớ; ở chiều cao dễ dồn phần lớn điểm vào nhiễu; không có predict cho dòng mới"),
    ("IsolationForest", "2008 (Liu, Ting, Zhou)", "Ngoại lai, cây ngẫu nhiên (không dùng khoảng cách)",
     "Điểm bất thường bị cô lập sau ít lần chia ngẫu nhiên; điểm = độ sâu cô lập trung bình đã chuẩn hoá c(n)",
     "Nhanh, chịu được chiều cao, chấm điểm dòng mới nhanh",
     "Chỉ thấy bất thường toàn cục; cần ngưỡng/contamination; điểm khó diễn giải theo từng đặc trưng"),
    ("LOF (novelty)", "2000 (Breunig và cộng sự)", "Ngoại lai dựa trên mật độ cục bộ",
     "So mật độ tiếp cận cục bộ của điểm với mật độ của k láng giềng; LOF ≈ 1 bình thường, lớn hơn 1 là thưa hơn xung quanh",
     "Bắt ngoại lai cục bộ giữa các cụm mật độ khác nhau; novelty=True chấm dòng mới không rò",
     "O(n²) khoảng cách; nhạy n_neighbors; chậm khi chấm nhiều dòng"),
    ("IQR (Tukey)", "1977 (Tukey)", "Ngoại lai thống kê đơn biến",
     "Điểm ngoài [Q1 − 1,5·IQR, Q3 + 1,5·IQR] là ngoại lai; áp lên log độ dài văn bản",
     "Rất đơn giản, giải thích được, không bị hiệu ứng che lấp như Z-score",
     "Chỉ một biến; 'dài/ngắn bất thường' không đồng nghĩa với 'giả'; OpSpam đã lọc ≥ 150 ký tự nên đuôi ngắn bị cắt"),
]


def run_scope(name: str) -> tuple[pd.DataFrame, dict]:
    sc = SCOPES[name]
    out = sc["out"]
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"task": 29, "nguoi_tao": "Lên", "pham_vi": sc["pham_vi"], "data_version": sc["data_version"],
                     "seed": SEED}
    hashes = json.loads((sc["proc"] / "HASHES.json").read_text(encoding="utf-8"))["splits"]
    summary["train_sha256"], summary["val_sha256"] = hashes["train"]["file_sha256"], hashes["val"]["file_sha256"]
    train = sc["rows"](load_split("train", processed_dir=sc["proc"])).reset_index(drop=True)
    val = sc["rows"](load_split("val", processed_dir=sc["proc"])).reset_index(drop=True)
    n = len(train)
    log(f"== {sc['pham_vi']}: train={n:,} val={len(val):,} (test không mở)")
    y = (train[sc["y"]] == sc["pos"]).to_numpy().astype(int)
    ext = {"nhan": train[sc["y"]].astype(str).to_numpy()}
    for k, f in sc["ext"].items():
        ext[k] = f(train).astype("object").fillna("(trong)").astype(str).to_numpy()
    text = clean_text(train)

    # ---------------------------------------------------------------- 1. biểu diễn
    rep = make_representation(SEED, min_df=sc["min_df"])
    X, t_rep = timed(lambda: rep.fit_transform(text))
    tfidf, svd = rep.named_steps["tfidfvectorizer"], rep.named_steps["truncatedsvd"]
    summary["bieu_dien"] = {"tfidf_vocab": len(tfidf.vocabulary_), "svd_dim": X.shape[1],
                            "svd_explained_var": float(svd.explained_variance_ratio_.sum()), "giay": t_rep}
    rng = np.random.default_rng(SEED)
    n_s = n if sc["n_sample"] is None else min(sc["n_sample"], n)
    smp = np.sort(rng.choice(n, n_s, replace=False))
    Xs = X[smp]
    summary["mau_noi_bo"] = {"n": int(n_s), "ghi_chu": "Silhouette, Ward, HDBSCAN trên mẫu cố định seed 317"
                             if n_s < n else "toàn train"}

    # ---------------------------------------------------------------- 2. chọn k
    rows = []
    for k in sc["k_range"]:
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        stab = []
        for s in stability_seeds():
            sub = np.random.default_rng(s).choice(n, int(0.8 * n), replace=False)
            stab.append(adjusted_rand_score(km.labels_, KMeans(k, n_init=3, random_state=s).fit(X[sub]).predict(X)))
        rows.append({"k": k, "sse": float(km.inertia_), **internal(Xs, km.labels_[smp]),
                     "on_dinh_ari_tb": float(np.mean(stab)), "on_dinh_ari_min": float(np.min(stab))})
    chon_k = pd.DataFrame(rows)
    in_nv = chon_k[chon_k["k"].isin(K_NGHIEP_VU)]
    cand = in_nv[in_nv["on_dinh_ari_min"] >= NGUONG_ON_DINH]
    if len(cand):
        K_KM = int(cand.loc[cand["silhouette"].idxmax(), "k"])
        rule = f"k trong {min(K_NGHIEP_VU)}..{max(K_NGHIEP_VU)} có ARI ổn định min ≥ {NGUONG_ON_DINH}, lấy Silhouette lớn nhất"
    else:
        K_KM = int(in_nv.loc[in_nv["on_dinh_ari_min"].idxmax(), "k"])
        rule = (f"không k nào trong {min(K_NGHIEP_VU)}..{max(K_NGHIEP_VU)} đạt ARI ổn định min ≥ {NGUONG_ON_DINH}; "
                "lấy k có ARI ổn định min lớn nhất")
    g_rows = []
    for k in sc["k_range"]:
        g = GaussianMixture(k, covariance_type="diag", random_state=SEED, reg_covar=1e-5).fit(X)
        g_rows.append({"k": k, "bic": float(g.bic(X)), "aic": float(g.aic(X))})
    chon_k_gmm = pd.DataFrame(g_rows)
    K_GMM_BIC = int(chon_k_gmm.loc[chon_k_gmm["bic"].idxmin(), "k"])
    K_GMM = K_KM
    chon_k.to_csv(out / "chon_k_kmeans.csv", index=False)
    chon_k_gmm.to_csv(out / "chon_k_gmm.csv", index=False)
    summary["chon_k"] = {"kmeans": K_KM, "gmm": K_GMM, "luat": rule, "gmm_bic_min_tai": K_GMM_BIC,
                         "gmm_bic_o_bien": K_GMM_BIC in (min(sc["k_range"]), max(sc["k_range"])),
                         "ghi_chu_gmm": "GMM dùng cùng k với KMeans để so sánh trực tiếp"}
    log(f"chọn k: KMeans={K_KM} ({rule}); BIC nhỏ nhất tại {K_GMM_BIC}")
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    ax[0].plot(chon_k.k, chon_k.sse, "o-"); ax[0].set_title("SSE (khuỷu tay)")
    ax[1].plot(chon_k.k, chon_k.silhouette, "o-"); ax[1].set_title(f"Silhouette (cosine, n={n_s:,})")
    ax[2].plot(chon_k.k, chon_k.on_dinh_ari_min, "o-"); ax[2].set_title("Ổn định: ARI min 5 seed")
    ax[2].axhline(NGUONG_ON_DINH, ls=":", c="r")
    ax[3].plot(chon_k_gmm.k, chon_k_gmm.bic, "o-"); ax[3].set_title("GMM: BIC")
    for a in ax:
        a.axvline(K_KM, ls="--", c="gray"); a.set_xlabel("k")
    fig.suptitle(sc["pham_vi"])
    fig.tight_layout(); fig.savefig(out / "chon_k.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- 3. 4 thuật toán gom cụm (+ KMeans trên MiniLM)
    algo, times = {}, {}
    km, times["KMeans"] = timed(lambda: KMeans(K_KM, n_init=10, random_state=SEED).fit(X))
    algo["KMeans"] = km.labels_
    gmm, times["GMM"] = timed(lambda: GaussianMixture(K_GMM, covariance_type="diag", random_state=SEED,
                                                     reg_covar=1e-5).fit(X))
    algo["GMM"] = gmm.predict(X)
    ward, times["Agglomerative (Ward)"] = timed(lambda: AgglomerativeClustering(K_KM, linkage="ward").fit(Xs))
    cent = np.vstack([Xs[ward.labels_ == c].mean(0) for c in range(K_KM)])
    algo["Agglomerative (Ward)"] = pairwise_distances_argmin(X, cent)
    hdb, times["HDBSCAN"] = timed(lambda: HDBSCAN(min_cluster_size=sc["hdb_min"], min_samples=5).fit(Xs))
    hdb_lab = hdb.labels_
    summary["hdbscan"] = {"n_cum": int(hdb_lab.max() + 1), "ty_le_nhieu": float((hdb_lab < 0).mean()),
                          "min_cluster_size": sc["hdb_min"], "min_samples": 5, "fit_tren": int(n_s)}
    log(f"HDBSCAN: {hdb_lab.max() + 1} cụm, nhiễu {(hdb_lab < 0).mean():.1%}")
    E, emb_status = minilm(text.tolist(), ENRICHED_DATA / f"emb_minilm_{sc['pham_vi']}_train.npy", train["review_id"])
    summary["embedding_minilm"] = emb_status
    log(f"MiniLM: {emb_status}")
    if E is not None:
        kme, times["KMeans (MiniLM)"] = timed(lambda: KMeans(K_KM, n_init=10, random_state=SEED).fit(E))
        algo["KMeans (MiniLM)"] = kme.labels_

    rows = []
    for name_a in ["KMeans", "GMM", "Agglomerative (Ward)", "HDBSCAN", "KMeans (MiniLM)"]:
        if name_a == "HDBSCAN":
            keep = hdb_lab >= 0
            lab_e, ids, Xi, lab_i = hdb_lab[keep], smp[keep], Xs, hdb_lab
        elif name_a in algo:
            lab_e, ids = algo[name_a], np.arange(n)
            Xi, lab_i = (E[smp] if name_a == "KMeans (MiniLM)" else Xs), algo[name_a][smp]
        else:
            continue
        r = {"thuat_toan": name_a, "k": int(len(np.unique(lab_e))) if len(lab_e) else 0, "giay_fit": times[name_a],
             "danh_gia_ngoai_tren": "toàn train" if name_a != "HDBSCAN" else f"mẫu {n_s:,} bỏ nhiễu",
             "ty_le_nhieu": float((hdb_lab < 0).mean()) if name_a == "HDBSCAN" else 0.0,
             "bieu_dien": "MiniLM" if "MiniLM" in name_a else "TF-IDF+SVD", **internal(Xi, lab_i)}
        for tag, ref in ext.items():
            if len(lab_e) == 0:            # HDBSCAN dồn hết vào nhiễu
                continue
            for m, v in external_scores(ref[ids], lab_e).items():
                r[f"{m}_{tag}"] = v
        rows.append(r)
    danh_gia = pd.DataFrame(rows)
    danh_gia.to_csv(out / "danh_gia_cum_noi_bo_ben_ngoai.csv", index=False)

    # ---------------------------------------------------------------- 4. hồ sơ cụm + nghiệp vụ + trực quan
    T = tfidf.transform(text)
    terms = np.array(tfidf.get_feature_names_out())
    nchar = text.str.len().to_numpy()
    prof = []
    for c in range(K_KM):
        m = algo["KMeans"] == c
        w = np.asarray(T[m].mean(0)).ravel()
        r = {"cum": c, "n": int(m.sum()), "ty_trong": float(m.mean()), f"ty_le_{sc['pos']}": float(y[m].mean()),
             "do_dai_tb": float(nchar[m].mean()), "top_tu": ", ".join(terms[np.argsort(-w)[:8]])}
        for tag in sc["ext"]:
            vc = pd.Series(ext[tag][m]).value_counts(normalize=True)
            r[f"{tag}_chinh"] = f"{vc.index[0]} ({vc.iloc[0]:.0%})"
        prof.append(r)
    ho_so = pd.DataFrame(prof)
    ho_so.to_csv(out / "ho_so_cum_kmeans.csv", index=False)
    nv = []
    for name_a in [a for a in ["KMeans", "GMM", "Agglomerative (Ward)", "KMeans (MiniLM)"] if a in algo]:
        lab = algo[name_a]
        for c in np.unique(lab):
            m = lab == c
            nv.append({"thuat_toan": name_a, "cum": int(c), "n": int(m.sum()), f"ty_le_{sc['pos']}": float(y[m].mean())})
    nv = pd.DataFrame(nv)
    nv.to_csv(out / "ty_le_nhan_theo_cum.csv", index=False)

    n_pca = min(5000, n_s)
    p2 = PCA(2, random_state=SEED).fit_transform(Xs[:n_pca])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a, lab, title in [(ax[0], algo["KMeans"][smp[:n_pca]], f"KMeans k={K_KM}"),
                          (ax[1], hdb_lab[:n_pca], "HDBSCAN (xám = nhiễu)")]:
        a.scatter(p2[:, 0], p2[:, 1], c=np.where(lab < 0, -1, lab), cmap="tab10", s=5, alpha=.6,
                  vmin=-1, vmax=max(9, lab.max()))
        a.set_title(title)
    lbl = ext["nhan"][smp[:n_pca]] if name != "t2_deception" else np.char.add(
        np.char.add(ext["linh_vuc"][smp[:n_pca]].astype(str), "-"), ext["nhan"][smp[:n_pca]].astype(str))
    for g in np.unique(lbl):
        m = lbl == g
        ax[2].scatter(p2[m, 0], p2[m, 1], s=5, alpha=.5, label=g)
    ax[2].legend(markerscale=3, fontsize=8); ax[2].set_title("Nhãn thật (chỉ để xem, không dùng khi gom)")
    fig.suptitle(f"{sc['pham_vi']}: PCA 2D của TF-IDF+SVD")
    fig.tight_layout(); fig.savefig(out / "pca_2d.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- 5. bàn giao OOF
    kw = dict(lof_fit_n=20000, min_df=sc["min_df"])
    (oof, ref, align_log), t_oof = timed(lambda: oof_features(train, K_KM, K_GMM, SEED, **kw))
    val_feat = ref.transform(val)
    handoff = pd.concat([
        pd.concat([train[["review_id", "fold"]].assign(split="train"), oof], axis=1),
        pd.concat([val[["review_id"]].assign(fold=-1, split="val"), val_feat], axis=1),
    ], ignore_index=True)
    fcols = handoff.select_dtypes("float").columns
    handoff[fcols] = handoff[fcols].round(10)      # bỏ sai số 1e-16 của BLAS đa luồng để hash tái lập
    handoff.insert(0, "pham_vi", sc["pham_vi"])
    handoff.insert(1, "data_version", sc["data_version"])
    joblib.dump(ref, ENRICHED_DATA / f"cluster_pipeline_{sc['pham_vi']}.joblib")
    align_log.to_csv(out / "oof_can_chinh_hungarian.csv", index=False)
    summary["ban_giao"] = {"n_train": int(n), "n_val": int(len(val)), "k_kmeans": K_KM, "k_gmm": K_GMM,
                           "giay": t_oof, "km_trung_id_min": float(align_log.km_trung_id.min()),
                           "gmm_trung_id_min": float(align_log.gmm_trung_id.min()),
                           "pipeline": f"04_Data/enriched/cluster_pipeline_{sc['pham_vi']}.joblib"}
    log(f"OOF xong ({t_oof:.0f}s); Hungarian trùng id min KM={align_log.km_trung_id.min():.3f}")

    # ---------------------------------------------------------------- 6. đánh giá ngoại lai (trên điểm OOF)
    sus = pd.read_csv(sc["cleanlab"], usecols=["tang", "review_id"])
    y_sus = train["review_id"].isin(sus.loc[sus["tang"] == sc["tang"], "review_id"]).to_numpy().astype(int)
    SC = {"IsolationForest": oof["if_score"].to_numpy(), "LOF (novelty)": oof["lof_score"].to_numpy(),
          "Khoảng cách tâm KMeans": oof["km_dist"].to_numpy(),
          "IQR độ dài": oof["iqr_len_flag"].to_numpy().astype(float)}
    TG = {f"{sc['ten_pos']} ({sc['tang']})": y, f"cleanlab nghi sai {sc['tang']}": y_sus}
    rows = []
    for sname, s_ in SC.items():
        binary = set(np.unique(s_)) <= {0.0, 1.0}
        for tname, yt in TG.items():
            if yt.sum() == 0:
                continue
            base = float(yt.mean())
            r = {"phuong_phap": sname, "muc_tieu": tname, "n": int(n), "ty_le_nen": base}
            if binary:
                flag = s_ > 0
                r.update({"n_canh_bao": int(flag.sum()),
                          "precision_canh_bao": float(yt[flag].mean()) if flag.any() else np.nan})
                r["lift"] = r["precision_canh_bao"] / base if flag.any() else np.nan
            else:
                k1 = max(10, int(0.01 * n))
                r.update({"roc_auc": float(roc_auc_score(yt, s_)), "pr_auc_ap": float(average_precision_score(yt, s_)),
                          "p_at_top1pct_hoac_10": precision_at_k(yt, s_, k1)})
                r["lift"] = r["p_at_top1pct_hoac_10"] / base
            rows.append(r)
    ngoai_lai = pd.DataFrame(rows)
    ngoai_lai.to_csv(out / "danh_gia_ngoai_lai.csv", index=False)
    k1 = max(10, int(0.01 * n))
    top = {nm: set(np.argsort(-SC[nm])[:k1]) for nm in ["IsolationForest", "LOF (novelty)", "Khoảng cách tâm KMeans"]}
    top["IQR độ dài"] = set(np.flatnonzero(SC["IQR độ dài"] > 0))
    names = list(top)
    pd.DataFrame([[len(top[a] & top[b]) / max(1, len(top[a] | top[b])) for b in names] for a in names],
                 index=names, columns=names).to_csv(out / "ngoai_lai_jaccard_top1pct.csv")
    ex = train[["review_id", sc["y"]]].assign(text=text.str.slice(0, 160), if_score=SC["IsolationForest"],
                                               lof_score=SC["LOF (novelty)"], nghi_sai=y_sus)
    pd.concat([ex.nlargest(10, "if_score").assign(theo="IsolationForest"),
               ex.nlargest(10, "lof_score").assign(theo="LOF (novelty)")]).to_csv(out / "vi_du_ngoai_lai.csv", index=False)
    summary["ngoai_lai"] = {"ty_le_canh_bao_iqr_do_dai": float(SC["IQR độ dài"].mean()),
                            "rao_iqr_len_log": list(ref.len_fence_)}

    # ---------------------------------------------------------------- 7. khung 5 tiêu chí
    k5 = pd.DataFrame(K5, columns=["thuat_toan", "thoi_gian_ra_doi", "loai_mo_hinh", "y_tuong", "uu_diem", "nhuoc_diem"])
    _, times["IsolationForest"] = timed(lambda: IsolationForest(n_estimators=200, random_state=SEED, n_jobs=1).fit(X))
    li = np.random.default_rng(SEED).choice(n, min(20000, n), replace=False)
    _, times["LOF (novelty)"] = timed(lambda: LocalOutlierFactor(20, novelty=True, algorithm="brute").fit(X[li]))
    _, times["IQR (Tukey)"] = timed(lambda: np.percentile(oof["len_log"], [25, 75]))
    k5["giay_fit_do_duoc"] = k5["thuat_toan"].map(times).round(3)
    k5.to_csv(out / "khung_5_tieu_chi.csv", index=False)

    best = danh_gia.set_index("thuat_toan")
    summary["cum"] = {a: {c: (None if pd.isna(best.loc[a, c]) else float(best.loc[a, c]))
                          for c in best.columns if c.startswith(("silhouette", "ari_", "nmi_", "purity_"))}
                      for a in best.index}
    summary["giay_tong"] = time.time() - t_start
    (out / "phan_tich_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    del X, Xs, T, E
    gc.collect()
    return handoff, summary


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pham-vi", choices=[*SCOPES, "all"], default="all")
    which = ap.parse_args(argv).pham_vi
    names = list(SCOPES) if which == "all" else [which]
    ENRICHED_DATA.mkdir(parents=True, exist_ok=True)
    parts, summaries = {}, {}
    for nm in names:                                # lần lượt, không song song (giới hạn RAM)
        parts[nm], summaries[nm] = run_scope(nm)
        parts[nm].to_parquet(ENRICHED_DATA / f"cluster_oof_{SCOPES[nm]['pham_vi']}.parquet", index=False)
    if which == "all":
        handoff = pd.concat(parts.values(), ignore_index=True)
        path = ENRICHED_DATA / "cluster_oof.parquet"
        handoff.to_parquet(path, index=False)
        gmm_cols = sorted([c for c in handoff.columns if c.startswith("gmm_p")], key=lambda c: int(c[5:]))
        meta = {
            "task": 29, "nguoi_tao": "Lên", "file": "04_Data/enriched/cluster_oof.parquet",
            "content_sha256": content_sha256(handoff), "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": SEED, "so_dong_theo_pham_vi": handoff.groupby(["pham_vi", "split"]).size().unstack().to_dict(orient="index"),
            "pham_vi": {SCOPES[k]["pham_vi"]: {"data_version": SCOPES[k]["data_version"],
                                               "train_sha256": summaries[k]["train_sha256"],
                                               "val_sha256": summaries[k]["val_sha256"],
                                               **summaries[k]["ban_giao"]} for k in names},
            "cot": [c for c in handoff.columns if c not in gmm_cols] + gmm_cols,
            "cach_tinh": "Mỗi phạm vi fit riêng chỉ trên văn bản (model_input -> preprocess_text_series). train: OOF theo "
                         "cột fold (fit 4 fold, gán fold còn lại), id cụm ánh xạ về mô hình toàn train bằng Hungarian; "
                         "val: mô hình fit trên toàn train. Test chưa chấm: dùng cluster_pipeline_<pham_vi>.joblib "
                         "(.transform(df_test)) đúng 1 lần ở T6.",
            "dong_y_nghia_cot": {
                "pham_vi": "T1_S2_v1_opspam (Tầng 1, S2), T2_v1_opspam (Tầng 2, OpSpam), T2_v1_deception (Tầng 2, Deception)",
                "km_cluster": "id cụm KMeans", "km_dist": "khoảng cách Euclid (trên vector L2) tới tâm gần nhất",
                "gmm_cluster": "id thành phần GMM", "gmm_maxprob": "xác suất thành phần lớn nhất",
                "gmm_p{j}": "xác suất từng thành phần; số cột theo k của phạm vi, cột thừa để trống",
                "if_score": "-score_samples IsolationForest (lớn = bất thường)",
                "lof_score": "-score_samples LOF novelty (≈1 bình thường, lớn = bất thường)",
                "len_log": "log(1+số ký tự) của văn bản đã chuẩn hoá", "iqr_len_flag": "ngoài rào Tukey 1,5·IQR của len_log"},
            "doi_so_voi_v0": ["Bỏ rating_dev, iqr_rating_flag: S1 v1 không có rating (plan task 29).",
                              "Thêm cột pham_vi, data_version; mỗi phạm vi fit riêng (PRE_REGISTRATION U1).",
                              "File v0 đổi tên thành cluster_oof__v0-s1-hollenbeck.parquet."],
            "luu_y": ["Không có cột tỷ lệ Giả theo cụm: đó là đặc trưng E_Nhóm của task 30, cần tính OOF riêng.",
                      "Lọc theo pham_vi trước khi dùng: id cụm của các phạm vi không liên quan nhau."],
        }
        (B5 / "cluster_oof_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"bàn giao {path} ({len(handoff):,} dòng), hash {meta['content_sha256'][:12]}")
    return summaries


if __name__ == "__main__":
    main()
