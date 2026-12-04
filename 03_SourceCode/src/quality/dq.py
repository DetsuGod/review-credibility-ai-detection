"""Sáu khía cạnh CLDL ở mức hạt = 1 review (task 21, plan mục 7.1–7.2; Notebook GV C4 §2.2–2.4, §4).

Mỗi hàm ``<khia_canh>(df)`` trả về ``pd.Series`` điểm từng dòng trong [0; 1] (NaN = điều kiện
không áp dụng cho dòng đó, bị bỏ khỏi mẫu số — quy ước C4 §9). Điểm tổng của bảng là trung bình
các dòng áp dụng (``grain_mean``). ``score_quality(df)`` gom cả 6 khía cạnh.

Bộ quy tắc đầy đủ (mã Q-xx, ngưỡng, mức độ) ở ``06_Results/b4_cldl/QUALITY_RULES.csv``;
mã quy tắc được ghi trong docstring từng hàm.

Lưu ý lược đồ (thay_doi_so_voi_plan.md dòng 8): S1 mới không có VP nên các ví dụ VP của plan
được thay bằng các cột chỉ một nguồn có (tiêu đề, helpful/photos, category).
"""
from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd

from src.data.build import ALLOWED_LABELS, LABEL_MAP, dedup_exact, dedup_near

DIMENSIONS = ["Completeness", "Uniqueness", "Timeliness", "Validity", "Accuracy", "Consistency"]

# Q-01..Q-04: cột bắt buộc theo nguồn. S2 không có tiêu đề/sản phẩm/ngày/helpful; S1 không có category.
REQUIRED = {
    "S1": ["text", "review_title", "rating", "product_id", "product_title", "review_date",
           "n_helpful", "n_photos", "label_raw"],
    "S2": ["text", "rating", "category_raw", "label_raw"],
}

MIN_WORDS = 3                      # Q-14: văn bản ngắn hơn 3 từ không đủ để phân loại
CURLY = re.compile("[‘’“”]")
HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+);")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Q-20 Timeliness của nguồn sinh (Pipino: max(0; 1 − tuổi/độ biến động)).
# Lớp AI của S2 sinh bằng GPT-2 (Salminen et al., 2022) — GPT-2 công bố 02/2019 (Radford et al., 2019).
# Độ biến động = chu kỳ thế hệ LLM của OpenAI: GPT-2 (02/2019) -> GPT-3 (05/2020, Brown et al.)
# -> GPT-4 (03/2023, OpenAI) -> trung bình (1,25 + 2,83)/2 ≈ 2,0 năm.
GENERATOR_YEAR = 2019.1
VOLATILITY_YEARS = 2.0
REFERENCE_YEAR = 2026.92           # 04/12/2026 — ngày đo

# Q-18: hài hoà category (cải thiện 4). S2 ghi "<Tên>_5" (hậu tố 5-core của Amazon 2018).
CATEGORY_VOCAB = {
    "Books", "Clothing_Shoes_and_Jewelry", "Electronics", "Home_and_Kitchen", "Kindle_Store",
    "Movies_and_TV", "Pet_Supplies", "Sports_and_Outdoors", "Tools_and_Home_Improvement", "Toys_and_Games",
}


def _present(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "fc":
        return s.notna()
    return s.notna() & (s.astype(str).str.strip() != "")


# --------------------------------------------------------------------------- Completeness (Q-01..Q-04)
def completeness(df: pd.DataFrame) -> pd.Series:
    """Q-01..Q-04: 1 − ô thiếu / ô bắt buộc của dòng; cột bắt buộc khác nhau theo nguồn."""
    out = pd.Series(np.nan, index=df.index)
    for src, cols in REQUIRED.items():
        m = df["source"] == src
        if m.any():
            out[m] = np.mean([_present(df.loc[m, c]).to_numpy() for c in cols], axis=0)
    return out


def missing_matrix(df: pd.DataFrame, cols=("review_title", "product_title", "review_date",
                                            "n_helpful", "n_photos", "category_raw")) -> pd.DataFrame:
    """Chỉ báo thiếu (1 = thiếu) của các cột metadata — đầu vào probe ``s_leak`` (Q-19)."""
    return pd.DataFrame({c: (~_present(df[c])).astype(int) for c in cols if c in df}, index=df.index)


# --------------------------------------------------------------------------- Uniqueness (Q-05..Q-08)
DEDUP_DEFAULT = dict(k=5, threshold=0.9, num_perm=128, seed=317)   # giống task 10 (configs/data.yaml)


def duplicate_flags(df: pd.DataFrame, near: bool = True, **dedup) -> pd.DataFrame:
    """Cờ trùng của từng dòng bằng đúng hàm khử trùng của task 10.

    Cột: ``trung_chinh_xac`` (bản trùng bị bỏ), ``gan_trung`` (bản gần trùng bị bỏ),
    ``mau_thuan`` (nằm trong nhóm trùng mà khác nhãn — Q-08).
    """
    p = {**DEDUP_DEFAULT, **dedup}
    d = df.reset_index().rename(columns={"index": "_idx"})
    if "y_t1" not in d:
        d = add_labels(d)
    ex = dedup_exact(d)
    flags = pd.DataFrame(False, index=df.index, columns=["trung_chinh_xac", "gan_trung", "mau_thuan"])
    flags.loc[ex.removed["_idx"].to_numpy(), "trung_chinh_xac"] = True
    flags.loc[ex.conflict["_idx"].to_numpy(), "mau_thuan"] = True
    if near:
        nr = dedup_near(ex.kept, p["k"], p["threshold"], p["num_perm"], p["seed"])
        flags.loc[nr.removed["_idx"].to_numpy(), "gan_trung"] = True
        flags.loc[nr.conflict["_idx"].to_numpy(), "mau_thuan"] = True
    return flags


def uniqueness(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.Series:
    """Q-05, Q-06, Q-08: 1 nếu dòng không phải bản trùng bị bỏ và không nằm trong nhóm mâu thuẫn nhãn."""
    f = duplicate_flags(df) if flags is None else flags
    return (~f.any(axis=1)).astype(float)


# --------------------------------------------------------------------------- Timeliness (Q-09, Q-20)
def timeliness(df: pd.DataFrame, reference_year: float = REFERENCE_YEAR,
               volatility: float = VOLATILITY_YEARS) -> pd.Series:
    """Q-20: max(0; 1 − tuổi/độ biến động) cho dòng do mô hình sinh (S2-CG, GPT-2).

    Review người viết không có "nguồn sinh" để lỗi thời -> không áp dụng (NaN), bỏ khỏi mẫu số.
    """
    out = pd.Series(np.nan, index=df.index)
    ai = (df["source"] == "S2") & (df["label_raw"] == "CG")
    out[ai] = max(0.0, 1.0 - (reference_year - GENERATOR_YEAR) / volatility)
    return out


# --------------------------------------------------------------------------- Validity (Q-10..Q-15)
def validity_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Từng điều kiện hợp lệ (True/False; NaN = không áp dụng)."""
    text = df["text"]
    is_str = text.map(lambda t: isinstance(t, str))
    t = text.where(is_str, "").astype(str)
    r = pd.to_numeric(df["rating"], errors="coerce")
    ok_label = pd.Series([lab in ALLOWED_LABELS.get(s, set()) for s, lab in zip(df["source"], df["label_raw"])],
                         index=df.index)
    checks = pd.DataFrame({
        "Q-10 rating 1..5": r.isin([1, 2, 3, 4, 5]),
        "Q-11 nhãn hợp lệ theo nguồn": ok_label,
        "Q-12 UTF-8 sạch": is_str & ~t.str.contains("�", regex=False) & ~t.str.contains(CTRL),
        "Q-13 không HTML entity": ~t.str.contains(HTML_ENTITY),
        "Q-14 ≥ 3 từ": t.str.split().str.len() >= MIN_WORDS,
        "Q-15 khoảng trắng/nháy chuẩn": ~(t.str.contains(r"\s{2,}|\n") | t.str.contains(CURLY)
                                         | (t != t.str.strip())),
    }, index=df.index).astype(float)
    if "vp" in df and df["vp"].notna().any():          # chỉ áp dụng khi nguồn có VP (S1 cũ)
        checks["vp ∈ {Y,N}"] = df["vp"].isin(["Y", "N"]).astype(float).where(df["vp"].notna())
    return checks


def validity(df: pd.DataFrame) -> pd.Series:
    """Q-10..Q-15: tỷ lệ điều kiện hợp lệ đạt trên số điều kiện áp dụng của dòng."""
    return validity_checks(df).mean(axis=1, skipna=True)


# --------------------------------------------------------------------------- Consistency (Q-16..Q-18)
def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    triples = [LABEL_MAP.get((s, lab), (None, None, None)) for s, lab in zip(d["source"], d["label_raw"])]
    for i, c in enumerate(["y_t1", "y_t2", "y_3lop"]):
        d[c] = pd.Series([t[i] for t in triples], index=d.index, dtype="object")
    return d


def harmonize_category(s: pd.Series) -> pd.Series:
    """Cải thiện 4: bỏ hậu tố ``_5`` (5-core) để về từ vựng danh mục chung."""
    return s.where(s.isna(), s.astype(str).str.replace(r"_5$", "", regex=True))


def consistency_checks(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    d = df if "y_t1" in df else add_labels(df)
    expect = [LABEL_MAP.get((s, lab), (None,)) for s, lab in zip(d["source"], d["label_raw"])]
    label_ok = pd.Series([e[0] is not None and e[0] == y for e, y in zip(expect, d["y_t1"])], index=d.index)
    r = pd.to_numeric(d["rating"], errors="coerce")
    cat = d["category_raw"]
    out = pd.DataFrame({
        "Q-16 nhãn tầng khớp ánh xạ nguồn": label_ok.astype(float),
        "Q-17 rating số nguyên cùng thang": ((r % 1) == 0).astype(float).where(r.notna()),
        "Q-18 category thuộc từ vựng chung": cat.isin(CATEGORY_VOCAB).astype(float).where(cat.notna()),
    }, index=d.index)
    if flags is not None:
        out["Q-08 không mâu thuẫn nhãn"] = (~flags["mau_thuan"]).astype(float)
    return out


def consistency(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.Series:
    """Q-16..Q-18 (+ Q-08 khi có cờ trùng): tỷ lệ điều kiện nhất quán đạt."""
    return consistency_checks(df, flags).mean(axis=1, skipna=True)


# --------------------------------------------------------------------------- Accuracy (Q-16, Q-21)
def label_issues(y_true: np.ndarray, p_pos: np.ndarray) -> np.ndarray:
    """Confident learning (cleanlab) trên xác suất OOF nhị phân; ``p_pos`` = P(lớp 1)."""
    from cleanlab.filter import find_label_issues

    p = np.clip(np.asarray(p_pos, dtype=float), 1e-6, 1 - 1e-6)
    return find_label_issues(labels=np.asarray(y_true, dtype=int), pred_probs=np.column_stack([1 - p, p]), n_jobs=1)


def accuracy(df: pd.DataFrame, issue_ids: set[str] | None = None) -> pd.Series:
    """Accuracy mức hạt = (1) nhãn khớp đặc tả nguồn × (2) không bị confident learning nghi sai nhãn.

    Dòng không có xác suất OOF (val/test hoặc ``issue_ids=None``) chỉ dùng điều kiện (1).
    Chỉ đo, không sửa nhãn.
    """
    spec = consistency_checks(df)["Q-16 nhãn tầng khớp ánh xạ nguồn"]
    if issue_ids is None:
        return spec
    return spec * (~df["review_id"].isin(issue_ids)).astype(float)


# --------------------------------------------------------------------------- gom
def score_quality(df: pd.DataFrame, issue_ids: set[str] | None = None, near_dup: bool = True,
                  flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Điểm 6 khía cạnh CLDL cho từng review (hàm bàn giao cho trang BI, task 43).

    Tham số
    -------
    df : bảng theo lược đồ hợp nhất (``review_id, source, text, review_title, rating, category_raw,
         product_id, product_title, review_date, n_helpful, n_photos, label_raw``; ``y_t1`` nếu có).
    issue_ids : tập ``review_id`` bị confident learning nghi sai nhãn (xem ``label_issues``); None = bỏ qua.
    near_dup : có chạy khử trùng gần (MinHash, chậm hơn) khi tính Uniqueness không.
    flags : cờ trùng đã tính sẵn (``duplicate_flags``) để khỏi tính lại.

    Trả về
    ------
    DataFrame cùng index với ``df``: ``review_id, source`` + 6 cột điểm trong [0; 1] (NaN = không áp dụng).
    Điểm bảng: ``summarize(score_quality(df))``.

    Ví dụ
    -----
    >>> from src.quality import score_quality, summarize
    >>> s = score_quality(df_lo_moi, near_dup=False)
    >>> summarize(s, by="source")
    """
    f = duplicate_flags(df, near=near_dup) if flags is None else flags
    return pd.DataFrame({
        "review_id": df["review_id"], "source": df["source"],
        "Completeness": completeness(df), "Uniqueness": uniqueness(df, f),
        "Timeliness": timeliness(df), "Validity": validity(df),
        "Accuracy": accuracy(df, issue_ids), "Consistency": consistency(df, f),
    }, index=df.index)


def summarize(scores: pd.DataFrame, by: str | pd.Series | None = None) -> pd.DataFrame | pd.Series:
    """Điểm bảng = trung bình các dòng áp dụng (grain_mean, C4 §4.2); ``by`` = cột/Series để nhóm."""
    s = scores[DIMENSIONS]
    if by is None:
        return s.mean()
    key = scores[by] if isinstance(by, str) else by
    return s.groupby(key).mean()


def simulated_batches(df: pd.DataFrame, n: int = 10) -> pd.Series:
    """Lô GIẢ LẬP: sắp theo ``review_id`` rồi chia ``n`` phần bằng nhau (dữ liệu không có trục thời gian nạp)."""
    order = df["review_id"].rank(method="first").to_numpy() - 1
    return pd.Series((order * n // len(df)).astype(int), index=df.index, name="lo")


# --------------------------------------------------------------------------- cải thiện (plan 7.4)
def normalize_text(t):
    """Cải thiện 2: HTML unescape, Unicode NFC, nháy cong -> thẳng, gộp khoảng trắng, bỏ ký tự điều khiển."""
    if not isinstance(t, str):
        return t
    t = unicodedata.normalize("NFC", html.unescape(t))
    t = t.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    t = CTRL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def impute_column(df: pd.DataFrame, col: str, method: str, seed: int = 317,
                  donor: pd.Series | None = None) -> pd.Series:
    """Cải thiện 1: điền khuyết ``col``. ``method`` ∈ {mode, hang_so, tru_1, phan_phoi_nguoi}.

    - ``mode``: giá trị phổ biến nhất; ``hang_so``: chuỗi "(khong co)"; ``tru_1``: "-1" (cách thông thường);
    - ``phan_phoi_nguoi``: rút ngẫu nhiên từ phân phối giá trị của lớp Người có cột này (``donor``).
    """
    s = df[col].copy()
    miss = ~_present(s)
    if method == "mode":
        s[miss] = s[~miss].mode().iloc[0]
    elif method == "hang_so":
        s[miss] = "(khong co)"
    elif method == "tru_1":
        s[miss] = "-1"
    elif method == "phan_phoi_nguoi":
        pool = (donor if donor is not None else s[~miss]).dropna().to_numpy()
        s[miss] = np.random.default_rng(seed).choice(pool, int(miss.sum()))
    else:
        raise ValueError(method)
    return s
