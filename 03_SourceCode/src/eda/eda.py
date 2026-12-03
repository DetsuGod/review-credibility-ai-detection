"""Task 12 — từ điển dữ liệu, EDA 9 hình, bảng tiền xử lý (plan mục 3.7).

Quy ước:
- Mọi hình dùng **train** (``load_split("train")``), trừ hình 1 lấy số đếm từ
  ``06_Results/b3_eda/split_strata.csv`` do task 11 ghi. Không đọc ``test.parquet``.
- Mọi con số trong báo cáo lấy từ dict ``stats`` do các hàm ``fig_*`` trả về,
  không gõ tay. Đổi split -> chạy lại notebook là báo cáo tự cập nhật.
- Tầng (``stratum``) có 4 giá trị: Thật, Giả (S1), AI, OR (S2). So sánh Tầng 1
  luôn đặt AI cạnh OR (cùng nguồn) để tách hiệu ứng nội dung khỏi hiệu ứng nguồn.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from src.data.leak import CURLY, HTML_ENTITY  # noqa: E402

ORDER = ["Human_Authentic", "Human_Fake", "AI_Generated", "S2_OR"]
NAME = {"Human_Authentic": "Thật (S1)", "Human_Fake": "Giả (S1)",
        "AI_Generated": "AI (S2-CG)", "S2_OR": "Người (S2-OR)"}
COLOR = {"Human_Authentic": "#2a9d8f", "Human_Fake": "#e76f51",
         "AI_Generated": "#6a4c93", "S2_OR": "#8ab17d"}
PNG_META = {"Software": None}          # PNG không ghi phiên bản matplotlib; byte chỉ ổn định trên cùng máy/font


# ------------------------------------------------------------------ tiện ích
def vn(x, nd: int = 0) -> str:
    """Định dạng số kiểu Việt Nam: 12.345,6."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, nd: int = 1) -> str:
    return vn(100 * x, nd) + "%"


def stratum(df: pd.DataFrame) -> pd.Series:
    return df["y_3lop"].fillna("S2_OR")


def text_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["text"].astype(str)
    return pd.DataFrame({
        "so_tu": t.str.split().str.len(),
        "dau_cau_cuoi": t.str.strip().str[-1:].isin(list(".!?")),
        "hai_khoang_trang": t.str.contains("  ", regex=False),
        "xuong_dong": t.str.contains("\n", regex=False),
        "nhay_cong": t.str.contains(CURLY),
        "html_entity": t.str.contains(HTML_ENTITY),
    }, index=df.index)


def _save(fig, out_dir: Path, name: str) -> str:
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight", metadata=PNG_META)
    plt.close(fig)
    return path.name


# ------------------------------------------------------------------ từ điển dữ liệu
# (ý nghĩa, loại dữ liệu, nguồn, dùng ở Tầng 1, dùng ở Tầng 2, ghi chú)
DICT_META = {
    "review_id": ("Khoá dòng, duy nhất; tiền tố S1_/S2_", "structured", "Dẫn xuất", "Không", "Không", "Khoá nối, không phải đặc trưng"),
    "source": ("Nguồn dữ liệu S1/S2", "structured", "Dẫn xuất", "Cấm", "Không", "Lớp AI chỉ ở S2: dùng là học nguồn"),
    "text": ("Nội dung review", "unstructured", "S1, S2", "Có", "Có", "Đầu vào chính của cả hai tầng"),
    "review_title": ("Tiêu đề review", "unstructured", "S1", "Cấm", "Có (bản văn bản + metadata)", "S2 không có: thiếu = nguồn"),
    "rating": ("Số sao 1–5", "structured", "S1, S2", "Cấm", "Không", "S1 luôn 5 sao: rating < 5 = S2"),
    "vp": ("Verified purchase Y/N", "structured", "Không nguồn nào có", "Không", "Không", "Trống 100% ở cả hai nguồn"),
    "category_raw": ("Danh mục sản phẩm", "structured", "S2", "Cấm", "Không", "S1 không có: danh mục = mã nguồn"),
    "product_id": ("Mã sản phẩm (ASIN)", "structured", "S1", "Không", "Không", "Khoá nhóm khi chia tập; sản phẩm S1 thuần một nhãn"),
    "product_title": ("Tên sản phẩm", "unstructured", "S1", "Cấm", "Không", "Định danh sản phẩm -> lộ nhãn qua sản phẩm"),
    "review_date": ("Ngày đăng (YYYY-MM-DD)", "semi-structured", "S1", "Cấm", "Không dùng ngày thô", "AUC quý đăng -> y_t2 = 0,70"),
    "n_helpful": ("Số lượt 'hữu ích'", "structured", "S1", "Cấm", "Có (bản văn bản + metadata)", "S2 không có"),
    "n_photos": ("Số ảnh kèm review", "structured", "S1", "Cấm", "Có (bản văn bản + metadata)", "S2 không có"),
    "label_raw": ("Nhãn gốc của nguồn (That/Gia/CG/OR)", "structured", "S1, S2", "Nhãn", "Nhãn", "Chỉ để truy vết"),
    "y_t1": ("Nhãn Tầng 1: AI / Nguoi", "structured", "Dẫn xuất", "Nhãn", "Không", "Bảng plan 3.2"),
    "y_t2": ("Nhãn Tầng 2: That / Gia (chỉ S1)", "structured", "Dẫn xuất", "Không", "Nhãn", "S2 trống có chủ đích"),
    "y_3lop": ("Nhãn 3 lớp (S1 + S2-CG)", "structured", "Dẫn xuất", "Không", "Không", "S2-OR trống có chủ đích (không biết thật/giả)"),
    "cluster_dup_id": ("Mã cụm gần trùng của S2", "structured", "Dẫn xuất", "Không", "Không", "Dùng để gom nhóm khi chia tập"),
    "group_id": ("Nhóm chia tập: P_<asin> hoặc C_<cụm>", "structured", "Dẫn xuất", "Không", "Không", "Khoá nhóm cho bootstrap và OOF"),
    "fold": ("Fold OOF 0–4 (chỉ train)", "structured", "Dẫn xuất", "Không", "Không", "Chỉ có trong train.parquet"),
}
INTENTIONAL_MISSING = {"y_t2", "y_3lop", "cluster_dup_id", "fold"}   # trống theo thiết kế (plan 3.2)


def _missing_kind(c: str, s1: float, s2: float) -> str:
    if c in INTENTIONAL_MISSING and max(s1, s2) > 0:
        return "có chủ đích (thiết kế nhãn/nhóm)"
    if s1 == 1 and s2 == 1:
        return "trống toàn bộ"
    if {s1, s2} & {1.0} and min(s1, s2) < 1:
        return "theo nguồn (cấu trúc)"
    return "không thiếu" if max(s1, s2) == 0 else "thiếu một phần"


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        mean, kind, src, t1, t2, note = DICT_META.get(c, ("(chưa mô tả)", "", "", "", "", ""))
        miss = df.groupby("source")[c].apply(lambda s: s.isna().mean())
        ex = df[c].dropna()
        ex = "" if ex.empty else str(ex.iloc[0]).replace("\n", " ")[:60]
        rows.append(dict(cot=c, kieu=str(df[c].dtype), loai=kind, y_nghia=mean, nguon=src,
                         thieu_S1=round(float(miss.get("S1", np.nan)), 4),
                         thieu_S2=round(float(miss.get("S2", np.nan)), 4),
                         loai_thieu=_missing_kind(c, float(miss.get("S1", 0)), float(miss.get("S2", 0))),
                         vi_du=ex, tang_1=t1, tang_2=t2, ghi_chu=note))
    rows.append(dict(cot="split", kieu="(tên file)", loai="structured",
                     y_nghia="Plan 3.3 có cột split; thực tế split là tên file train/val/test.parquet",
                     nguon="Dẫn xuất", thieu_S1=np.nan, thieu_S2=np.nan, loai_thieu="", vi_du="train",
                     tang_1="Không", tang_2="Không", ghi_chu="Đọc bằng load_split(name)"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 9 hình
def fig01_labels(strata_csv: Path, out_dir: Path) -> dict:
    s = pd.read_csv(strata_csv).set_index("y_3lop").drop(index="Tong")[["train", "val", "test"]].loc[ORDER]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bottom = np.zeros(3)
    for k in ORDER:
        ax[0].bar(s.columns, s.loc[k], bottom=bottom, color=COLOR[k], label=NAME[k])
        bottom += s.loc[k].to_numpy()
    ax[0].set_title("Số review theo split và tầng nhãn"); ax[0].legend(fontsize=8)
    share = s["train"] / s["train"].sum()
    ax[1].barh([NAME[k] for k in ORDER], share, color=[COLOR[k] for k in ORDER])
    for i, v in enumerate(share):
        ax[1].text(v, i, " " + pct(v), va="center")
    ax[1].set_title("Tỷ lệ từng tầng trong train"); ax[1].set_xlim(0, share.max() * 1.25)
    st = {"hinh": _save(fig, out_dir, "eda_01_label_distribution"),
          "dem": {k: {sp_: int(s.loc[k, sp_]) for sp_ in s.columns} for k in ORDER},
          "tong": {sp_: int(s[sp_].sum()) for sp_ in s.columns},
          "ty_le_train": {k: float(share[k]) for k in ORDER},
          "ty_le_split": {sp_: float(s[sp_].sum() / s.to_numpy().sum()) for sp_ in s.columns},
          "s1": int(s.loc[["Human_Authentic", "Human_Fake"], "train"].sum()),
          "s2": int(s.loc[["AI_Generated", "S2_OR"], "train"].sum())}
    st["that_tren_gia"] = st["dem"]["Human_Authentic"]["train"] / st["dem"]["Human_Fake"]["train"]
    return st


def fig02_length(df: pd.DataFrame, out_dir: Path) -> dict:
    st_ = stratum(df); n = text_features(df)["so_tu"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.logspace(0, np.log10(n.max() + 1), 50)
    for k in ORDER:
        ax[0].hist(n[st_ == k], bins=bins, histtype="step", lw=1.6, color=COLOR[k], label=NAME[k], density=True)
    ax[0].set_xscale("log"); ax[0].set_xlabel("số từ (thang log)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Phân bố độ dài theo tầng")
    ax[1].boxplot([n[st_ == k] for k in ORDER], showfliers=False)
    ax[1].set_xticks(range(1, 5), [NAME[k] for k in ORDER], fontsize=8)
    ax[1].set_title("Độ dài (không vẽ điểm ngoại lai)"); ax[1].set_ylabel("số từ")
    d = {k: {"median": float(n[st_ == k].median()), "p95": float(n[st_ == k].quantile(.95)),
             "max": int(n[st_ == k].max()), "tren_256": float((n[st_ == k] > 256).mean())} for k in ORDER}
    return {"hinh": _save(fig, out_dir, "eda_02_text_length"), "theo_tang": d,
            "tren_256_train": float((n > 256).mean()), "tren_512_train": float((n > 512).mean())}


def fig03_rating(df: pd.DataFrame, out_dir: Path) -> dict:
    st_ = stratum(df)
    tab = pd.crosstab(st_, df["rating"].astype(int), normalize="index").reindex(index=ORDER, columns=range(1, 6), fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.2
    for i, k in enumerate(ORDER):
        ax.bar(np.arange(1, 6) + (i - 1.5) * w, tab.loc[k], width=w, color=COLOR[k], label=NAME[k])
    ax.set_xlabel("số sao"); ax.set_ylabel("tỷ lệ trong tầng"); ax.legend(fontsize=8)
    ax.set_title("Phân bố rating theo tầng")
    s2 = tab.loc[["AI_Generated", "S2_OR"]]
    return {"hinh": _save(fig, out_dir, "eda_03_rating"),
            "ty_le_5_sao": {k: float(tab.loc[k, 5]) for k in ORDER},
            "s1_chi_5_sao": bool((df.loc[df.source == "S1", "rating"] == 5).all()),
            "s2_duoi_5_sao": float((df.loc[df.source == "S2", "rating"] < 5).mean()),
            "lech_max_ai_or": float((s2.loc["AI_Generated"] - s2.loc["S2_OR"]).abs().max()),
            "tb": {k: float(df.loc[st_ == k, "rating"].mean()) for k in ORDER}}


MISS_COLS = ["vp", "category_raw", "review_title", "product_id", "product_title", "review_date", "n_helpful", "n_photos"]


def fig04_missing(df: pd.DataFrame, out_dir: Path) -> dict:
    st_ = stratum(df)
    m = df[MISS_COLS].isna().groupby(st_).mean().loc[ORDER]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(m.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(MISS_COLS)), MISS_COLS, rotation=30, ha="right")
    ax.set_yticks(range(4), [NAME[k] for k in ORDER])
    for i in range(4):
        for j in range(len(MISS_COLS)):
            v = m.iat[i, j]
            ax.text(j, i, pct(v, 0), ha="center", va="center", color="white" if v > .5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="tỷ lệ thiếu")
    ax.set_title("Tỷ lệ thiếu theo cột và tầng (VP trống ở cả hai nguồn)")
    by_src = df[MISS_COLS].isna().groupby(df["source"]).mean()
    chi_mot_nguon = [c for c in MISS_COLS if {round(by_src.loc["S1", c]), round(by_src.loc["S2", c])} == {0, 1}]
    return {"hinh": _save(fig, out_dir, "eda_04_missing_by_source"),
            "thieu_theo_nguon": {s: {c: float(by_src.loc[s, c]) for c in MISS_COLS} for s in ("S1", "S2")},
            "vp_trong_ca_hai": bool(df["vp"].isna().all()),
            "cot_chi_mot_nguon_co": chi_mot_nguon,
            "lech_trong_s1_max": float((m.loc["Human_Authentic"] - m.loc["Human_Fake"]).abs().max()),
            "cot_lech_s1_max": str((m.loc["Human_Authentic"] - m.loc["Human_Fake"]).abs().idxmax()),
            "thieu_s1_theo_nhan": {k: {c: float(m.loc[k, c]) for c in MISS_COLS} for k in ("Human_Authentic", "Human_Fake")},
            "lech_trong_s2_max": float((m.loc["AI_Generated"] - m.loc["S2_OR"]).abs().max())}


def fig05_category(df: pd.DataFrame, out_dir: Path) -> dict:
    s2 = df[df.source == "S2"]
    tab = pd.crosstab(s2["category_raw"], stratum(s2)).reindex(columns=["AI_Generated", "S2_OR"])
    tab = tab.loc[tab.sum(axis=1).sort_values().index]
    share = tab / tab.sum()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(tab))
    for i, k in enumerate(["AI_Generated", "S2_OR"]):
        ax.barh(y + (i - .5) * .4, tab[k], height=.4, color=COLOR[k], label=NAME[k])
    ax.set_yticks(y, tab.index, fontsize=8); ax.legend(fontsize=8)
    ax.set_title("Danh mục trong S2 (S1 không có danh mục: 100% trống)")
    return {"hinh": _save(fig, out_dir, "eda_05_category"),
            "so_danh_muc_s2": int(len(tab)),
            "s1_thieu": float(df.loc[df.source == "S1", "category_raw"].isna().mean()),
            "lech_ty_le_ai_or_max": float((share["AI_Generated"] - share["S2_OR"]).abs().max()),
            "danh_muc_lon_nhat": str(tab.sum(axis=1).idxmax()),
            "ty_le_ai_trong_s2": float(tab["AI_Generated"].sum() / tab.to_numpy().sum())}


FMT = ["dau_cau_cuoi", "hai_khoang_trang", "xuong_dong", "nhay_cong", "html_entity"]
FMT_NAME = {"dau_cau_cuoi": "kết thúc bằng . ! ?", "hai_khoang_trang": "có 2 khoảng trắng liền",
            "xuong_dong": "có xuống dòng", "nhay_cong": "có nháy cong ‘ ’ “ ”", "html_entity": "có HTML entity"}


def fig06_format(df: pd.DataFrame, out_dir: Path) -> dict:
    r = text_features(df)[FMT].groupby(stratum(df)).mean().loc[ORDER]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(FMT)); w = .2
    for i, k in enumerate(ORDER):
        ax.bar(x + (i - 1.5) * w, r.loc[k], width=w, color=COLOR[k], label=NAME[k])
    ax.set_xticks(x, [FMT_NAME[f] for f in FMT], fontsize=8)
    ax.set_ylabel("tỷ lệ review"); ax.legend(fontsize=8)
    ax.set_title("Dấu câu cuối và đặc điểm định dạng theo tầng")
    return {"hinh": _save(fig, out_dir, "eda_06_format"),
            "ty_le": {f: {k: float(r.loc[k, f]) for k in ORDER} for f in FMT}}


def fig07_groups(df: pd.DataFrame, out_dir: Path) -> dict:
    s1 = df[df.source == "S1"]
    g = s1.groupby("product_id").agg(n=("review_id", "size"), k=("y_t2", "nunique"), y=("y_t2", "first"))
    c = df[df.source == "S2"].groupby("group_id").size()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.logspace(0, np.log10(g.n.max() + 1), 30)
    for y_, key in (("That", "Human_Authentic"), ("Gia", "Human_Fake")):
        ax[0].hist(g.n[g.y == y_], bins=bins, color=COLOR[key], alpha=.6, label=NAME[key])
    ax[0].set_xscale("log"); ax[0].set_xlabel("số review / sản phẩm (log)"); ax[0].set_ylabel("số sản phẩm")
    ax[0].legend(fontsize=8); ax[0].set_title("S1: số review trên mỗi sản phẩm")
    vc = c.value_counts().sort_index()
    ax[1].bar(vc.index.astype(str), vc.to_numpy(), color=COLOR["S2_OR"]); ax[1].set_yscale("log")
    ax[1].set_xlabel("số review / nhóm S2"); ax[1].set_title("S2: cỡ nhóm (cụm gần trùng)")
    top = g.n.sort_values(ascending=False)
    k1 = max(1, int(np.ceil(0.01 * len(g))))
    return {"hinh": _save(fig, out_dir, "eda_07_reviews_per_product"),
            "so_san_pham": int(len(g)), "san_pham_2_nhan": int((g.k > 1).sum()),
            "so_sp": {y_: int((g.y == y_).sum()) for y_ in ("That", "Gia")},
            "median_theo_nhan": {y_: float(g.n[g.y == y_].median()) for y_ in ("That", "Gia")},
            "median": float(g.n.median()), "p90": float(g.n.quantile(.9)), "max": int(g.n.max()),
            "sp_1_review": float((g.n == 1).mean()),
            "top1pct_so_sp": k1, "top1pct_ty_le_review": float(top.head(k1).sum() / len(s1)),
            "s2_so_nhom": int(len(c)), "s2_nhom_1_review": float((c == 1).mean()), "s2_nhom_max": int(c.max())}


def ngram_contrast(s1: pd.DataFrame, min_df: int = 20, min_products: int = 20) -> pd.DataFrame:
    """So n-gram Thật/Giả **ở mức sản phẩm** (S1).

    Sản phẩm S1 thuần một nhãn, nên đếm theo review sẽ trả về tên sản phẩm/thương hiệu.
    Cách làm: mỗi sản phẩm có tỷ lệ review chứa n-gram; so trung bình tỷ lệ đó giữa sản phẩm
    Giả và sản phẩm Thật (mỗi sản phẩm nặng như nhau), z kiểu Welch. Chỉ giữ n-gram xuất hiện
    ở >= ``min_products`` sản phẩm **mỗi lớp**. Văn bản chuẩn hoá khoảng trắng, chữ thường, bỏ stopword.
    """
    t = s1["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    cv = CountVectorizer(ngram_range=(1, 2), binary=True, min_df=min_df, stop_words="english",
                         token_pattern=r"(?u)\b[a-z][a-z']+\b")
    X = cv.fit_transform(t).tocsr()
    codes, uniq = pd.factorize(s1["product_id"])
    P = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    n = np.asarray(P.sum(axis=1)).ravel()
    cnt = (P @ X).toarray()
    R = cnt / n[:, None]
    gia = (s1.groupby("product_id")["y_t2"].first().reindex(uniq) == "Gia").to_numpy()
    pres = cnt > 0
    mg, mt = R[gia].mean(axis=0), R[~gia].mean(axis=0)
    se = np.sqrt(R[gia].var(axis=0, ddof=1) / gia.sum() + R[~gia].var(axis=0, ddof=1) / (~gia).sum() + 1e-12)
    out = pd.DataFrame({"ngram": cv.get_feature_names_out(), "ty_le_gia": mg, "ty_le_that": mt,
                        "z": (mg - mt) / se, "sp_gia": pres[gia].sum(axis=0), "sp_that": pres[~gia].sum(axis=0)})
    out = out[(out.sp_gia >= min_products) & (out.sp_that >= min_products)]
    return out.sort_values("z", ascending=False).reset_index(drop=True)


BAND = (20, 60)   # khoảng số từ để so n-gram khi đã khớp độ dài


def fig08_ngrams(df: pd.DataFrame, out_dir: Path, top: int = 12) -> dict:
    s1 = df[df.source == "S1"]
    ng = ngram_contrast(s1)
    ng.to_csv(out_dir / "eda_08_ngram_contrast.csv", index=False)
    g, t = ng.head(top), ng.tail(top).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].barh(t.ngram[::-1], -t.z[::-1], color=COLOR["Human_Authentic"]); ax[0].set_title("Nghiêng về Thật (|z|)")
    ax[1].barh(g.ngram[::-1], g.z[::-1], color=COLOR["Human_Fake"]); ax[1].set_title("Nghiêng về Giả (z)")
    fig.suptitle("Top n-gram phân biệt Thật/Giả, tính ở mức sản phẩm (S1, train)")
    n_words = text_features(s1)["so_tu"]
    z_bonf = float(norm.isf(0.05 / 2 / len(ng)))           # ngưỡng Bonferroni, alpha 0,05 hai phía
    band = s1[(n_words >= BAND[0]) & (n_words <= BAND[1])]
    nb = ngram_contrast(band)
    nb.to_csv(out_dir / "eda_08_ngram_contrast_cung_do_dai.csv", index=False)
    zb = float(norm.isf(0.05 / 2 / len(nb)))
    nbw = text_features(band)["so_tu"]
    rec = lambda d: [{"ngram": r.ngram, "z": round(float(r.z), 2), "gia": float(r.ty_le_gia),  # noqa: E731
                      "that": float(r.ty_le_that)} for r in d.itertuples()]
    return {"hinh": _save(fig, out_dir, "eda_08_top_ngrams"), "so_ngram_xet": int(len(ng)),
            "top_gia": rec(g), "top_that": rec(t), "z_bonferroni": z_bonf,
            "so_vuot_nguong": {"Gia": int((ng.z >= z_bonf).sum()), "That": int((ng.z <= -z_bonf).sum())},
            "z_that_manh_nhat": float(ng.z.min()),
            "cung_do_dai": {"khoang_tu": list(BAND), "so_review": int(len(band)),
                            "median_tu": {y_: float(nbw[band.y_t2 == y_].median()) for y_ in ("That", "Gia")},
                            "so_ngram_xet": int(len(nb)), "z_bonferroni": zb,
                            "vuot_gia": rec(nb[nb.z >= zb]), "vuot_that": rec(nb[nb.z <= -zb].iloc[::-1]),
                            "top_that": rec(nb.tail(top).iloc[::-1])},
            "median_tu": {y_: float(n_words[s1.y_t2 == y_].median()) for y_ in ("That", "Gia")}}


def fig09_date(df: pd.DataFrame, out_dir: Path, s_leak_csv: Path | None = None) -> dict:
    s1 = df[df.source == "S1"]
    q = pd.to_datetime(s1["review_date"]).dt.to_period("Q").astype(str)
    tab = pd.crosstab(q, s1["y_t2"]).reindex(columns=["That", "Gia"], fill_value=0)
    share_that = tab["That"] / tab.sum(axis=1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(tab.index, tab["That"], color=COLOR["Human_Authentic"], label=NAME["Human_Authentic"])
    ax.bar(tab.index, tab["Gia"], bottom=tab["That"], color=COLOR["Human_Fake"], label=NAME["Human_Fake"])
    for i, v in enumerate(share_that):
        ax.text(i, tab.iloc[i].sum(), pct(v, 0), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("số review"); ax.legend(fontsize=8)
    ax.set_title("S1: số review theo quý đăng (số trên cột = tỷ lệ Thật)")
    auc = None
    if s_leak_csv is not None and Path(s_leak_csv).exists():
        sl = pd.read_csv(s_leak_csv)
        hit = sl[(sl.dich == "y_t2") & (sl.dac_diem == "quy_dang")]
        auc = float(hit.auc.iloc[0]) if len(hit) else None
    return {"hinh": _save(fig, out_dir, "eda_09_date_by_label"),
            "quy": list(tab.index), "so_review_theo_quy": {k: int(v) for k, v in tab.sum(axis=1).items()},
            "ty_le_that_theo_quy": {k: float(v) for k, v in share_that.items()},
            "ty_le_that_min": float(share_that.min()), "ty_le_that_max": float(share_that.max()),
            "quy_min": str(share_that.idxmin()), "quy_max": str(share_that.idxmax()),
            "nam": sorted(set(int(x[:4]) for x in tab.index)), "auc_quy_y_t2_task10": auc}


# ------------------------------------------------------------------ bảng tiền xử lý
def preprocessing_table(s: dict) -> pd.DataFrame:
    f6 = s["eda_06"]["ty_le"]
    rows = [
        ("VP trống 100% ở cả S1 và S2 (hình 4)",
         "Bỏ VP khỏi mọi mô hình. Baseline quy tắc hiện trạng 'VP = N thì Giả' (plan mục 6) không chạy được, task 14 cần quy tắc khác",
         "Không có dữ liệu, không phải lỗi xử lý"),
        (f"S1 có 100% review 5 sao; S2 có {pct(s['eda_03']['s2_duoi_5_sao'])} dưới 5 sao (hình 3)",
         "Cấm rating ở Tầng 1; ở Tầng 2 rating là hằng số nên không dùng",
         "rating < 5 đồng nghĩa với S2 -> lối tắt nguồn cho Tầng 1"),
        (f"category chỉ S2 có (S1 trống {pct(s['eda_05']['s1_thieu'], 0)}); trong S2 AI và OR chia đều mọi danh mục (lệch tối đa {pct(s['eda_05']['lech_ty_le_ai_or_max'], 2)}) (hình 5)",
         "Cấm category ở Tầng 1; không có ở Tầng 2",
         "Danh mục chỉ mã hoá nguồn, không mang tín hiệu AI/Người trong cùng nguồn"),
        ("review_title, product_title, review_date, n_helpful, n_photos chỉ S1 có (hình 4)",
         "Cấm ở Tầng 1, kể cả cờ 'thiếu X'. Tầng 2 chỉ dùng ở bản 'văn bản + metadata'",
         "Thiếu có cấu trúc theo nguồn, s_leak AUC 0,97–1,0 khi đoán nguồn"),
        (f"Hai khoảng trắng liền: Thật {pct(f6['hai_khoang_trang']['Human_Authentic'], 0)} vs Giả {pct(f6['hai_khoang_trang']['Human_Fake'], 0)} (hình 6)",
         "Gộp khoảng trắng về 1 trong serve/preprocess.py, áp dụng như nhau cho train, đánh giá, demo",
         "Dấu vết định dạng khi thu thập, không phải nội dung"),
        (f"Xuống dòng và HTML entity chỉ có ở S2 (S1: {pct(f6['xuong_dong']['Human_Fake'], 0)} xuống dòng); nháy cong chỉ có ở S1 (S2: {pct(f6['nhay_cong']['AI_Generated'], 0)}) (hình 6)",
         "Đổi xuống dòng thành khoảng trắng, giải mã HTML entity, đổi nháy cong thành nháy thẳng",
         "Ba đặc điểm này chỉ mã hoá nguồn"),
        (f"Kết thúc bằng dấu câu: AI {pct(f6['dau_cau_cuoi']['AI_Generated'], 0)} vs OR {pct(f6['dau_cau_cuoi']['S2_OR'], 0)} (cùng nguồn S2) (hình 6)",
         "Giữ trong văn bản nhưng Tầng 1 phải báo thêm bản bỏ dấu câu cuối (ablation)",
         "Nhiều khả năng do GPT-2 bị cắt giữa câu; tín hiệu thật trong dữ liệu nhưng không tổng quát cho LLM hiện đại"),
        (f"Độ dài: {pct(s['eda_02']['tren_256_train'])} review train dài hơn 256 từ (hình 2)",
         "Không cắt tay văn bản; chọn max_length khi huấn luyện dựa trên tỷ lệ này",
         "Giữ nguyên dữ liệu, quyết định cắt thuộc mô hình"),
        (f"Sản phẩm S1 thuần một nhãn ({s['eda_07']['san_pham_2_nhan']}/{s['eda_07']['so_san_pham']} sản phẩm có cả hai nhãn); top 1% sản phẩm chiếm {pct(s['eda_07']['top1pct_ty_le_review'])} review S1 (hình 7)",
         "Đã chia theo nhóm (task 11). Bootstrap CI theo group_id; đặc trưng theo sản phẩm chỉ tính trên OOF",
         "Biết sản phẩm là biết nhãn -> rò rỉ thực thể"),
        (f"Ngày đăng S1 gắn với nhãn: tỷ lệ Thật theo quý từ {pct(s['eda_09']['ty_le_that_min'])} đến {pct(s['eda_09']['ty_le_that_max'])} (hình 9)",
         "Không dùng ngày thô ở Tầng 2; không chia tập theo thời gian",
         "Lối tắt thời điểm thu thập, không tổng quát khi triển khai"),
    ]
    return pd.DataFrame(rows, columns=["phat_hien", "hanh_dong", "ly_do"])


# ------------------------------------------------------------------ báo cáo
def build_report(s: dict, meta: dict) -> str:
    e1, e2, e3, e4, e5, e6, e7, e8, e9 = (s[f"eda_0{i}"] for i in range(1, 10))
    L = lambda k: NAME[k]  # noqa: E731
    d2 = e2["theo_tang"]; f6 = e6["ty_le"]
    top_g = ", ".join(f"`{r['ngram']}`" for r in e8["top_gia"][:8])
    top_t = ", ".join(f"`{r['ngram']}`" for r in e8["top_that"][:8])
    cd = e8["cung_do_dai"]
    cd_g = ", ".join(f"`{r['ngram']}`" for r in cd["vuot_gia"][:8]) or "không có"
    cd_t = ", ".join(f"`{r['ngram']}`" for r in cd["vuot_that"][:8]) or "không có"
    src = "`notebooks/03_eda.ipynb` → `06_Results/b3_eda/eda_summary.json`"
    out = [
        "# Báo cáo EDA — Bước 3 (task 12)", "",
        f"- Người thực hiện: {meta['nguoi_tao']}",
        f"- Dữ liệu: `load_split('train')` ({vn(e1['tong']['train'])} dòng), trừ hình 1 dùng số đếm cả 3 split từ `split_strata.csv` (task 11). Không đọc test.",
        f"- Hash train: `{meta['train_sha256']}`",
        f"- Thư viện: {meta['thu_vien']}",
        f"- Nguồn số: {src}. File này do `src/eda/eda.py::build_report` sinh ra, không sửa tay.",
        "- Tầng nhãn: Thật, Giả (S1); AI = S2-CG, Người S2-OR. Hình nào so Tầng 1 cũng đặt AI cạnh OR (cùng nguồn) để tách nội dung khỏi nguồn.",
        "", "## Phân tích 9 hình", "",
        "### eda_01_label_distribution",
        "- Câu hỏi: Các tầng nhãn phân bố thế nào theo nguồn và theo split?",
        f"- Số: train/val/test = {vn(e1['tong']['train'])} / {vn(e1['tong']['val'])} / {vn(e1['tong']['test'])} ({pct(e1['ty_le_split']['train'])} / {pct(e1['ty_le_split']['val'])} / {pct(e1['ty_le_split']['test'])}). Train: "
        + "; ".join(f"{L(k)} {vn(e1['dem'][k]['train'])} ({pct(e1['ty_le_train'][k])})" for k in ORDER)
        + f". S1 {vn(e1['s1'])}, S2 {vn(e1['s2'])} dòng. Thật/Giả = {vn(e1['that_tren_gia'], 2)}.",
        f"- Nhận định nghiệp vụ: Mọi tầng giữ đúng 70/15/15 nên số đo trên val đại diện được cho test. Tầng 2 lệch lớp (Giả gấp {vn(1 / e1['that_tren_gia'], 1)} lần Thật): mô hình đoán toàn 'Giả' đã đạt Accuracy {pct(1 / (1 + e1['that_tren_gia']))}, nên Accuracy không phản ánh khả năng bắt review Thật (tức là khả năng không tố oan).",
        "- Hành động: Tầng 2 báo Macro-F1, Balanced Accuracy và FPR tố oan thay cho Accuracy (harness task 13). Không cân bằng lại split; nếu cần thì dùng class weight trong train.",
        f"- Nguồn số: `06_Results/b3_eda/split_strata.csv` → `eda_summary.json` › `eda_01` (`{e1['hinh']}`).", "",
        "### eda_02_text_length",
        "- Câu hỏi: Độ dài review khác nhau thế nào giữa các tầng, và `max_length` nên đặt bao nhiêu?",
        "- Số: Số từ (median / p95 / max): " + "; ".join(f"{L(k)} {vn(d2[k]['median'])} / {vn(d2[k]['p95'])} / {vn(d2[k]['max'])}" for k in ORDER)
        + f". Dài hơn 256 từ: {pct(e2['tren_256_train'])} train, dài hơn 512 từ: {pct(e2['tren_512_train'], 2)}.",
        f"- Nhận định nghiệp vụ: Trong S1, review Giả dài hơn Thật (median {vn(d2['Human_Fake']['median'])} so với {vn(d2['Human_Authentic']['median'])} từ). Độ dài là tín hiệu Tầng 2 nhưng cũng là lối tắt dễ học: review thật ngắn kiểu 'great product' sẽ bị đẩy về Thật bất kể nội dung. Ở S2, AI và OR có median gần nhau ({vn(d2['AI_Generated']['median'])} vs {vn(d2['S2_OR']['median'])}) nhưng AI bị chặn trần {vn(d2['AI_Generated']['max'])} từ.",
        f"- Hành động: Không cắt tay văn bản. `max_length` 256 token phủ khoảng {pct(1 - e2['tren_256_train'], 0)} review (số từ ≤ 256; token thường nhiều hơn từ nên cần kiểm lại bằng tokenizer). Phân tích lỗi Tầng 2 phải tách theo nhóm độ dài.",
        f"- Nguồn số: `eda_summary.json` › `eda_02` (`{e2['hinh']}`).", "",
        "### eda_03_rating",
        "- Câu hỏi: Rating khác nhau giữa các tầng không, có dùng làm đặc trưng được không?",
        "- Số: Tỷ lệ 5 sao: " + "; ".join(f"{L(k)} {pct(e3['ty_le_5_sao'][k])}" for k in ORDER)
        + f". S1 chỉ có review 5 sao: {'có' if e3['s1_chi_5_sao'] else 'không'}. S2 dưới 5 sao: {pct(e3['s2_duoi_5_sao'])}. Lệch tỷ lệ từng mức sao giữa AI và OR tối đa {pct(e3['lech_max_ai_or'], 2)}.",
        "- Nhận định nghiệp vụ: Luật nhãn S1 (task 10, `NGUON.md`) chỉ lấy review 5 sao ở cả hai lớp để số sao không thành lối tắt Thật/Giả. Hệ quả: mọi review dưới 5 sao đều là S2. Trong S2, AI và OR có phân bố sao gần như trùng. Rating vì thế chỉ còn là mã nguồn.",
        "- Hành động: Cấm rating ở Tầng 1 (lối tắt nguồn). Không dùng ở Tầng 2 (hằng số). Chỉ dùng làm chiều phân tích trên BI. Ghi giới hạn: hệ thống chưa được kiểm trên review dưới 5 sao của người thật.",
        f"- Nguồn số: `eda_summary.json` › `eda_03` (`{e3['hinh']}`).", "",
        "### eda_04_missing_by_source",
        "- Câu hỏi (thay cho 'VP × nhãn' của plan, vì VP trống toàn bộ): Tỷ lệ thiếu của các cột metadata phụ thuộc vào nguồn hay vào nhãn?",
        f"- Số: VP trống ở cả hai nguồn: {'có' if e4['vp_trong_ca_hai'] else 'không'}. Cột chỉ một nguồn có: {', '.join('`' + c + '`' for c in e4['cot_chi_mot_nguon_co'])}. Lệch tỷ lệ thiếu giữa AI và OR tối đa {pct(e4['lech_trong_s2_max'], 2)}. Giữa Thật và Giả lệch lớn nhất ở `{e4['cot_lech_s1_max']}` ({pct(e4['thieu_s1_theo_nhan']['Human_Authentic'][e4['cot_lech_s1_max']])} vs {pct(e4['thieu_s1_theo_nhan']['Human_Fake'][e4['cot_lech_s1_max']])}).",
        f"- Nhận định nghiệp vụ: Thiếu dữ liệu chủ yếu là thiếu có cấu trúc theo nguồn: mọi đặc trưng 'thiếu X' là cờ nguồn, dùng cho Tầng 1 là học S1/S2 thay vì AI/Người (khớp s_leak AUC 0,97–1,0). Trong S1, `{e4['cot_lech_s1_max']}` thiếu theo sản phẩm (cột mức sản phẩm), mà sản phẩm gắn với nhãn, nên cờ thiếu cột này cũng lộ nhãn qua sản phẩm.",
        "- Hành động: Tầng 1 chỉ dùng văn bản. Tầng 2 chạy hai bản (chỉ văn bản; văn bản + metadata S1), bản metadata không dùng cờ thiếu `product_title`. Baseline 'VP = N thì Giả' không thực hiện được, báo task 14.",
        f"- Nguồn số: `eda_summary.json` › `eda_04` (`{e4['hinh']}`).", "",
        "### eda_05_category",
        "- Câu hỏi: Danh mục sản phẩm phân bố thế nào theo nguồn, có gây rò rỉ không?",
        f"- Số: S1 trống category {pct(e5['s1_thieu'], 0)}. S2 có {e5['so_danh_muc_s2']} danh mục (lớn nhất `{e5['danh_muc_lon_nhat']}`), AI chiếm {pct(e5['ty_le_ai_trong_s2'])} S2; lệch tỷ lệ một danh mục giữa AI và OR tối đa {pct(e5['lech_ty_le_ai_or_max'], 2)}.",
        "- Nhận định nghiệp vụ: Có category hay không chính là S1 hay S2, nên category rò nguồn hoàn toàn. Trong S2, AI và OR chia đều mọi danh mục, nên category không giúp phân biệt AI với người viết. Đây là lý do plan đưa S2-OR vào lớp Người.",
        "- Hành động: Cấm category ở Tầng 1. Báo cáo kết quả Tầng 1 tách riêng trên S2 (AI vs OR) để chứng minh mô hình không dựa vào nguồn.",
        f"- Nguồn số: `eda_summary.json` › `eda_05` (`{e5['hinh']}`).", "",
        "### eda_06_format",
        "- Câu hỏi: Dấu câu cuối và các đặc điểm định dạng khác nhau thế nào giữa các tầng?",
        "- Số: " + "; ".join(f"{FMT_NAME[f]}: " + " / ".join(f"{L(k)} {pct(f6[f][k], 1)}" for k in ORDER) for f in FMT) + ".",
        f"- Nhận định nghiệp vụ: Có hai loại tín hiệu. (1) Trong cùng S2, AI kết thúc bằng dấu câu ít hơn hẳn OR ({pct(f6['dau_cau_cuoi']['AI_Generated'], 0)} vs {pct(f6['dau_cau_cuoi']['S2_OR'], 0)}) nhiều khả năng vì GPT-2 bị cắt giữa câu khi sinh: đúng với dữ liệu này nhưng không tổng quát cho LLM hiện đại. (2) Xuống dòng và HTML entity chỉ S2 có, nháy cong chỉ S1 có, hai khoảng trắng lệch giữa Thật và Giả ({pct(f6['hai_khoang_trang']['Human_Authentic'], 0)} vs {pct(f6['hai_khoang_trang']['Human_Fake'], 0)}): đây là dấu vết thu thập.",
        "- Hành động: Chuẩn hoá trong `serve/preprocess.py` (gộp khoảng trắng, xuống dòng thành khoảng trắng, giải mã HTML entity, nháy cong thành nháy thẳng). Tầng 1 báo thêm bản bỏ dấu câu cuối.",
        f"- Nguồn số: `eda_summary.json` › `eda_06` (`{e6['hinh']}`); đối chiếu `s_leak.csv` (task 10).", "",
        "### eda_07_reviews_per_product",
        "- Câu hỏi: Mỗi sản phẩm (S1) và mỗi nhóm (S2) có bao nhiêu review, và nhãn có gắn với sản phẩm không?",
        f"- Số: S1 train có {vn(e7['so_san_pham'])} sản phẩm ({vn(e7['so_sp']['That'])} Thật, {vn(e7['so_sp']['Gia'])} Giả); {e7['san_pham_2_nhan']} sản phẩm có cả hai nhãn. Review/sản phẩm: median {vn(e7['median'])} (Thật {vn(e7['median_theo_nhan']['That'])}, Giả {vn(e7['median_theo_nhan']['Gia'])}), p90 {vn(e7['p90'])}, max {vn(e7['max'])}; {pct(e7['sp_1_review'])} sản phẩm chỉ có 1 review; top 1% ({e7['top1pct_so_sp']} sản phẩm) chiếm {pct(e7['top1pct_ty_le_review'])} review S1. S2: {vn(e7['s2_so_nhom'])} nhóm, {pct(e7['s2_nhom_1_review'])} nhóm 1 review, lớn nhất {e7['s2_nhom_max']}.",
        f"- Nhận định nghiệp vụ: Nhãn S1 gắn theo sản phẩm: biết sản phẩm là biết nhãn. Sản phẩm Giả cũng đông review hơn (median {vn(e7['median_theo_nhan']['Gia'])} so với {vn(e7['median_theo_nhan']['That'])}), nên 'số review của sản phẩm' tự nó đã là đặc trưng lộ nhãn. Một số ít sản phẩm lớn chiếm phần đáng kể dữ liệu, nên CI tính theo review sẽ hẹp giả tạo. S2 gần như toàn nhóm 1 review, chỉ vài cụm gần trùng.",
        "- Hành động: Giữ chia tập theo `group_id` (task 11). Bootstrap CI theo `group_id` (harness task 13). Đặc trưng theo sản phẩm (target encoding, đếm review/sản phẩm) chỉ tính trên OOF. Phân tích lỗi báo thêm Macro-F1 trung bình theo sản phẩm.",
        f"- Nguồn số: `eda_summary.json` › `eda_07` (`{e7['hinh']}`).", "",
        "### eda_08_top_ngrams",
        "- Câu hỏi: Những từ và cụm từ nào phân biệt review Thật với Giả, khi đã loại ảnh hưởng của sản phẩm?",
        f"- Số: Tính ở mức sản phẩm (mỗi sản phẩm nặng như nhau), chỉ xét {vn(e8['so_ngram_xet'])} n-gram có mặt ở ≥ 20 sản phẩm mỗi lớp, bỏ stopword. Ngưỡng Bonferroni (α = 0,05, hai phía) là |z| ≥ {vn(e8['z_bonferroni'], 2)}: {e8['so_vuot_nguong']['Gia']} n-gram nghiêng Giả vượt ngưỡng, {e8['so_vuot_nguong']['That']} n-gram nghiêng Thật vượt ngưỡng (mạnh nhất |z| = {vn(-e8['z_that_manh_nhat'], 2)}). Nghiêng về Giả: {top_g}. Nghiêng về Thật (chưa vượt ngưỡng): {top_t}. "
        f"Kiểm lại trên review cùng khoảng {cd['khoang_tu'][0]}–{cd['khoang_tu'][1]} từ ({vn(cd['so_review'])} review, median Giả {vn(cd['median_tu']['Gia'])} / Thật {vn(cd['median_tu']['That'])} từ; ngưỡng |z| ≥ {vn(cd['z_bonferroni'], 2)}): vượt ngưỡng phía Giả {len(cd['vuot_gia'])} n-gram ({cd_g}); phía Thật {len(cd['vuot_that'])} ({cd_t}). Bảng đủ: `eda_08_ngram_contrast.csv`, `eda_08_ngram_contrast_cung_do_dai.csv`.",
        f"- Nhận định nghiệp vụ: Phía Giả có tín hiệu rõ và vẫn còn khi đã khớp độ dài: review Giả dùng nhiều từ mô tả tính năng, chất lượng sản phẩm (easy, quality, easy use, material, comes), phù hợp (giả thuyết, chưa kiểm) với việc review được viết theo yêu cầu của người bán. Phía Thật yếu: trên toàn bộ không n-gram nào vượt ngưỡng, và nhiều từ đứng đầu chỉ là khen chung (great product, works great). Khi khớp độ dài, phía Thật nổi lên các từ về thời gian dùng và việc mua (months, years, ago, purchased) nhưng z gần ngưỡng, chỉ nên coi là gợi ý. Chênh lệch trên toàn bộ một phần do độ dài (median Giả {vn(e8['median_tu']['Gia'])} từ, Thật {vn(e8['median_tu']['That'])} từ).",
        "- Hành động: Đặc trưng n-gram/TF-IDF chỉ fit trong fold (OOF). Đưa 'tỷ lệ từ mô tả tính năng' và 'nhắc tới thời gian dùng' vào danh sách ứng viên làm giàu (Bước 5), phải qua kiểm định trước khi dùng. Khi so mô hình Tầng 2, báo thêm kết quả trên tập con cùng khoảng độ dài.",
        f"- Nguồn số: `eda_summary.json` › `eda_08`, `eda_08_ngram_contrast.csv` (`{e8['hinh']}`).", "",
        "### eda_09_date_by_label (thêm ngoài danh sách plan)",
        "- Câu hỏi: Ngày đăng của S1 có gắn với nhãn Thật/Giả không?",
        f"- Số: S1 có ngày trong các năm {', '.join(map(str, e9['nam']))}. Tỷ lệ Thật theo quý từ {pct(e9['ty_le_that_min'])} ({e9['quy_min']}, {vn(e9['so_review_theo_quy'][e9['quy_min']])} review) đến {pct(e9['ty_le_that_max'])} ({e9['quy_max']}, {vn(e9['so_review_theo_quy'][e9['quy_max']])} review)."
        + (f" AUC của riêng quý đăng khi đoán `y_t2` (task 10, toàn bộ dữ liệu trước khi chia): {vn(e9['auc_quy_y_t2_task10'], 2)}." if e9["auc_quy_y_t2_task10"] is not None else ""),
        "- Nhận định nghiệp vụ: Plan 3.5 giả định không có ngày đăng; thực tế S1 có. Tỷ lệ Thật đổi mạnh theo quý vì luật nhãn: lớp Giả chỉ tính review từ ngày bắt đầu chiến dịch thuê review (sớm nhất 10/2019, `NGUON.md`), nên quý đầu gần như toàn Thật. Mô hình dùng ngày sẽ học luật gán nhãn thay vì cách review được viết.",
        "- Hành động: Không dùng ngày thô ở Tầng 2. Không chia theo thời gian (S2 không có ngày). Ghi rủi ro rò rỉ thời gian ở Bước 8.",
        f"- Nguồn số: `eda_summary.json` › `eda_09` (`{e9['hinh']}`).", "",
        "## Bảng tiền xử lý (phát hiện – hành động – lý do)", "",
        "| Phát hiện | Hành động | Lý do |", "|---|---|---|",
    ]
    for r in preprocessing_table(s).itertuples():
        out.append(f"| {r.phat_hien} | {r.hanh_dong} | {r.ly_do} |")
    out += ["", "Bảng đủ: `tien_xu_ly.csv`. Từ điển dữ liệu: `tu_dien_du_lieu.csv`.", ""]
    return "\n".join(out)


# ------------------------------------------------------------------ chạy trọn
def run_eda(train: pd.DataFrame, out_dir: Path, strata_csv: Path, meta: dict,
            s_leak_csv: Path | None = None) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    s = {"eda_01": fig01_labels(strata_csv, out_dir), "eda_02": fig02_length(train, out_dir),
         "eda_03": fig03_rating(train, out_dir), "eda_04": fig04_missing(train, out_dir),
         "eda_05": fig05_category(train, out_dir), "eda_06": fig06_format(train, out_dir),
         "eda_07": fig07_groups(train, out_dir), "eda_08": fig08_ngrams(train, out_dir),
         "eda_09": fig09_date(train, out_dir, s_leak_csv)}
    data_dictionary(train).to_csv(out_dir / "tu_dien_du_lieu.csv", index=False, encoding="utf-8")
    preprocessing_table(s).to_csv(out_dir / "tien_xu_ly.csv", index=False, encoding="utf-8")
    summary = {"meta": meta, **s}
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "BAO_CAO_EDA.md").write_text(build_report(s, meta), encoding="utf-8")
    return summary
