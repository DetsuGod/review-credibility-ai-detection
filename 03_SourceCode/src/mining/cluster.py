"""Bước 5 (task 29): biểu diễn văn bản, gom cụm, ngoại lai, đánh giá, bàn giao OOF.

Mọi bộ sinh đặc trưng (TF-IDF, SVD, KMeans, GMM, IsolationForest, LOF, rào IQR,
rating trung bình sản phẩm) chỉ fit trên phần train được đưa vào ``fit``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

UNKNOWN_PRODUCT = "__khong_ro__"


def make_representation(seed: int, n_components: int = 128, max_features: int = 50000):
    """TF-IDF(1-2gram) -> SVD -> chuẩn hoá L2 (Euclid trên vector L2 tương đương cosine, C8 §7.8)."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features, sublinear_tf=True),
        TruncatedSVD(n_components=n_components, random_state=seed),
        Normalizer(copy=False),
    )


def iqr_fences(x: np.ndarray, whisker: float = 1.5) -> tuple[float, float]:
    """Rào Tukey; tứ phân vị theo nội suy tuyến tính (numpy mặc định, vị trí (n-1)p)."""
    q1, q3 = np.percentile(np.asarray(x, dtype=float), [25, 75])
    return float(q1 - whisker * (q3 - q1)), float(q3 + whisker * (q3 - q1))


def text_length(text: pd.Series) -> np.ndarray:
    """log(1 + số ký tự): độ dài lệch phải mạnh nên rào IQR đặt trên thang log."""
    return np.log1p(text.fillna("").str.len().to_numpy(dtype=float))


def purity_entropy(labels_true, labels_pred) -> tuple[float, float]:
    ct = pd.crosstab(pd.Series(labels_pred, name="c"), pd.Series(labels_true, name="t")).to_numpy(float)
    n = ct.sum()
    purity = ct.max(axis=1).sum() / n
    p = ct / ct.sum(axis=1, keepdims=True)
    h = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(axis=1)
    return float(purity), float((ct.sum(axis=1) / n * h).sum())


def external_scores(labels_true, labels_pred) -> dict[str, float]:
    pur, ent = purity_entropy(labels_true, labels_pred)
    return {"purity": pur, "entropy": ent,
            "ari": float(adjusted_rand_score(labels_true, labels_pred)),
            "nmi": float(normalized_mutual_info_score(labels_true, labels_pred))}


def hungarian_map(ref: np.ndarray, new: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Ánh xạ id cụm ``new`` -> id cụm ``ref`` (C8 §3.16) bằng bảng tiếp liên trên cùng các dòng.

    Trả về (mapping, tỷ lệ dòng trùng id sau ánh xạ).
    """
    ct = np.zeros((k, k))
    np.add.at(ct, (new, ref), 1)
    rows, cols = linear_sum_assignment(-ct)
    mapping = np.empty(k, dtype=int)
    mapping[rows] = cols
    return mapping, float(ct[rows, cols].sum() / len(ref))


def precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    top = np.argsort(-score, kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


class ClusterPipeline:
    """Pipeline bàn giao cho task 30: fit trên train (hoặc 4 fold), ``transform`` cho dòng bất kỳ.

    Cột ra: km_cluster, km_dist, gmm_cluster, gmm_maxprob, gmm_p{j}, if_score, lof_score,
    len_log, iqr_len_flag, rating_dev, iqr_rating_flag. Điểm ngoại lai: càng lớn càng bất thường.
    """

    def __init__(self, k_km: int, k_gmm: int, seed: int, lof_fit_n: int = 20000,
                 lof_neighbors: int = 20, n_components: int = 128):
        self.k_km, self.k_gmm, self.seed = k_km, k_gmm, seed
        self.lof_fit_n, self.lof_neighbors, self.n_components = lof_fit_n, lof_neighbors, n_components

    def fit(self, df: pd.DataFrame) -> "ClusterPipeline":
        self.rep_ = make_representation(self.seed, self.n_components)
        X = self.rep_.fit_transform(df["text"].fillna(""))
        self.km_ = KMeans(self.k_km, n_init=10, random_state=self.seed).fit(X)
        self.gmm_ = GaussianMixture(self.k_gmm, covariance_type="diag", random_state=self.seed,
                                    reg_covar=1e-5).fit(X)
        self.if_ = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=1).fit(X)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), min(self.lof_fit_n, len(X)), replace=False)
        self.lof_ = LocalOutlierFactor(n_neighbors=self.lof_neighbors, novelty=True, algorithm="brute").fit(X[idx])
        self.len_fence_ = iqr_fences(text_length(df["text"]))
        r = df["rating"].astype(float)
        self.prod_mean_ = r.groupby(self._product_key(df)).mean()
        self.global_mean_ = float(r.mean())
        self.rdev_fence_ = iqr_fences(self._rating_dev(df).dropna())
        return self

    @staticmethod
    def _product_key(df: pd.DataFrame) -> pd.Series:
        # Dòng không có product_id (toàn bộ S2) gom vào một nhóm riêng; nếu lấy trung bình
        # toàn train làm mặc định thì độ lệch của S1 thành hằng số khác 0, tức một chỉ báo nguồn.
        return df["product_id"].fillna(UNKNOWN_PRODUCT)

    def _rating_dev(self, df: pd.DataFrame) -> pd.Series:
        mean = self._product_key(df).map(self.prod_mean_).astype(float).fillna(self.global_mean_)
        return df["rating"].astype(float) - mean.to_numpy()

    def embed(self, df: pd.DataFrame) -> np.ndarray:
        return self.rep_.transform(df["text"].fillna(""))

    def transform(self, df: pd.DataFrame, X: np.ndarray | None = None) -> pd.DataFrame:
        X = self.embed(df) if X is None else X
        out = pd.DataFrame(index=df.index)
        d = self.km_.transform(X)
        out["km_cluster"] = d.argmin(axis=1)
        out["km_dist"] = d.min(axis=1)
        p = self.gmm_.predict_proba(X)
        out["gmm_cluster"] = p.argmax(axis=1)
        out["gmm_maxprob"] = p.max(axis=1)
        for j in range(self.k_gmm):
            out[f"gmm_p{j}"] = p[:, j]
        out["if_score"] = -self.if_.score_samples(X)
        out["lof_score"] = -self.lof_.score_samples(X)
        ln = text_length(df["text"])
        out["len_log"] = ln
        out["iqr_len_flag"] = ((ln < self.len_fence_[0]) | (ln > self.len_fence_[1])).astype(int)
        rd = self._rating_dev(df)
        out["rating_dev"] = rd.to_numpy()
        out["iqr_rating_flag"] = ((rd < self.rdev_fence_[0]) | (rd > self.rdev_fence_[1])).fillna(False).astype(int).to_numpy()
        return out

    def relabel(self, out: pd.DataFrame, km_map: np.ndarray, gmm_map: np.ndarray) -> pd.DataFrame:
        """Đổi id cụm theo ánh xạ Hungarian; hoán vị cột xác suất GMM cho khớp."""
        out = out.copy()
        out["km_cluster"] = km_map[out["km_cluster"].to_numpy()]
        out["gmm_cluster"] = gmm_map[out["gmm_cluster"].to_numpy()]
        cols = [f"gmm_p{j}" for j in range(self.k_gmm)]
        old = out[cols].to_numpy().copy()
        new = np.empty_like(old)
        new[:, gmm_map] = old
        out[cols] = new
        return out


def oof_features(train: pd.DataFrame, k_km: int, k_gmm: int, seed: int,
                 ref: ClusterPipeline | None = None, **kw) -> tuple[pd.DataFrame, ClusterPipeline, pd.DataFrame]:
    """OOF theo cột ``fold``: fit trên 4 fold, gán cho fold còn lại.

    Id cụm của mô hình fold được ánh xạ về id của mô hình tham chiếu (fit toàn train) bằng
    Hungarian trên chính các dòng train của fold (gán bởi cả hai mô hình), vì mỗi fold có
    không gian SVD riêng nên không so tâm cụm trực tiếp được.
    """
    if ref is None:
        ref = ClusterPipeline(k_km, k_gmm, seed, **kw).fit(train)
    parts, logs = [], []
    for f in sorted(train["fold"].unique()):
        tr, te = train[train["fold"] != f], train[train["fold"] == f]
        m = ClusterPipeline(k_km, k_gmm, seed, **kw).fit(tr)
        X_tr = m.embed(tr)
        own_km, own_gmm = m.km_.predict(X_tr), m.gmm_.predict(X_tr)
        X_ref = ref.embed(tr)
        km_map, km_ov = hungarian_map(ref.km_.predict(X_ref), own_km, k_km)
        gmm_map, gmm_ov = hungarian_map(ref.gmm_.predict(X_ref), own_gmm, k_gmm)
        parts.append(m.relabel(m.transform(te), km_map, gmm_map))
        logs.append({"fold": int(f), "n_fit": len(tr), "n_gan": len(te),
                     "km_trung_id": km_ov, "gmm_trung_id": gmm_ov})
    return pd.concat(parts).loc[train.index], ref, pd.DataFrame(logs)
