"""Sáu khía cạnh CLDL ở mức hạt = 1 review cho lược đồ v1-opspam và v1-deception (task 21; plan
mục 7.1–7.2; Notebook GV C4 §2.2–2.4, §4).

Mỗi hàm ``<khia_canh>(df)`` trả về ``pd.Series`` điểm từng dòng trong [0; 1] (NaN = điều kiện
không áp dụng cho dòng đó, bỏ khỏi mẫu số — quy ước C4 §9). Điểm bảng là trung bình các dòng
áp dụng (``summarize``). ``score_quality(df)`` gom cả 6 khía cạnh.

Bộ quy tắc (mã Q-xx, ngưỡng, mức độ) ở ``06_Results/b4_cldl/<phiên bản>/QUALITY_RULES.csv``
(``QUALITY_RULES`` bên dưới là nguồn duy nhất, script ghi ra CSV từ đây).

Đổi so với bản v0 (S1 cũ): bỏ các quy tắc gắn với metadata S1 cũ (tiêu đề, sản phẩm, ngày đăng,
helpful/ảnh, 5 sao); thêm độ dài ≥ 150 ký tự (tiêu chí chọn review của Ott 2011), cân bằng 20 review
mỗi ô khách sạn × cực tính × nhãn, ký tự lạ, khớp kiểu người viết với nhãn; Timeliness đo ở mức
nguồn theo năm thu thập.
"""
from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd

from src.data.build import dedup_exact, dedup_near

DIMENSIONS = ["Completeness", "Uniqueness", "Timeliness", "Validity", "Accuracy", "Consistency"]

ALLOWED_LABELS = {"S1": {"deceptive", "truthful"}, "S2": {"CG", "OR"}}
# Nhãn gốc -> (y_t1, y_t2, y_3lop), giống src.data.build_v1.LABEL_MAP (plan mục 3.2)
LABEL_MAP = {
    ("S1", "truthful"): ("Nguoi", "That", "Human_Authentic"),
    ("S1", "deceptive"): ("Nguoi", "Gia", "Human_Fake"),
    ("S2", "CG"): ("AI", None, "AI_Generated"),
    ("S2", "OR"): ("Nguoi", None, None),
}
# Kiểu người viết hợp lệ theo nhãn gốc (đặc tả thu thập của Ott 2011, Li 2014, Salminen 2022)
WRITER_BY_LABEL = {
    "deceptive": {"turker", "employee", "turker_or_employee"},
    "truthful": {"customer"},
    "CG": {"gpt2"},
    "OR": {"customer"},
}

MIN_WORDS = 3                      # Q-14
MIN_CHARS_OTT = 150                # Q-21: Ott 2011 chỉ giữ review ≥ 150 ký tự
OPSPAM_CELL = 20                   # Q-23: OpSpam 20 review mỗi ô khách sạn × cực tính × nhãn
CURLY = re.compile("[‘’“”]")
HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+);")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
ODD_CHAR = re.compile(r"[^\x20-\x7E\s]")      # Q-22: ký tự ngoài ASCII in được

# Q-09/Q-20 Timeliness ở mức nguồn (Pipino: max(0; 1 − tuổi/độ biến động)).
# Năm thu thập: OpSpam 2011 (Ott et al. 2011), Deception 2013 (Li et al. 2014 thu năm 2013),
# S2-OR: Amazon Review Data 2018 (Ni et al. 2019), S2-CG: sinh bằng GPT-2 (02/2019, Radford et al. 2019).
# Độ biến động = chu kỳ thế hệ LLM của OpenAI: GPT-2 (02/2019) -> GPT-3 (05/2020) -> GPT-4 (03/2023)
# -> trung bình (1,25 + 2,83)/2 ≈ 2,0 năm. Dùng chung cho mọi nguồn vì bài toán là nhận diện review
# trong bối cảnh LLM: dữ liệu trước một thế hệ LLM không còn đại diện cho cách viết review giả hiện nay.
COLLECT_YEAR = {"opspam": 2011.0, "deception": 2013.0, ("s2", "OR"): 2018.0, ("s2", "CG"): 2019.1}
VOLATILITY_YEARS = 2.0
REFERENCE_YEAR = 2026.93           # 07/12/2026 — ngày đo

# Q-18: S2 ghi "<Tên>_5" (hậu tố 5-core của Amazon 2018)
CATEGORY_VOCAB = {
    "Books", "Clothing_Shoes_and_Jewelry", "Electronics", "Home_and_Kitchen", "Kindle_Store",
    "Movies_and_TV", "Pet_Supplies", "Sports_and_Outdoors", "Tools_and_Home_Improvement", "Toys_and_Games",
}

# cột bắt buộc theo (benchmark, phạm vi). Deception: khách sạn khối OpSpam mới có entity, ott_fold.
REQUIRED = {
    "opspam": ["text", "label_raw", "entity", "polarity", "writer_type", "ott_fold"],
    "s2": ["text", "label_raw", "rating", "category_raw", "writer_type", "polarity"],
    "deception": ["text", "label_raw", "domain", "polarity", "writer_type"],
    "deception_opspam": ["text", "label_raw", "domain", "polarity", "writer_type", "entity", "ott_fold"],
}

QUALITY_RULES = [
    # quality_id, dimension, column, rule, formula, threshold, severity, action
    ("Q-01", "completeness", "text", "text không null, không rỗng sau trim (mọi nguồn)", "count(text có mặt)/n", "=1.0", "block", "reject_row"),
    ("Q-02", "completeness", "label_raw", "nhãn gốc không null (mọi nguồn)", "count(label_raw có mặt)/n", "=1.0", "block", "reject_split"),
    ("Q-03", "completeness", "entity;polarity;writer_type;ott_fold", "cột bắt buộc của S1 OpSpam có mặt; Deception: domain, polarity, writer_type (entity, ott_fold chỉ với khối OpSpam)", "mean_hạt(ô có mặt/ô bắt buộc)", ">=0.99", "warn", "report_only"),
    ("Q-04", "completeness", "rating;category_raw;writer_type;polarity", "cột bắt buộc của S2 có mặt; polarity là cột của lược đồ chung mà S2 không có (thiếu 100% -> lộ nguồn, xem cải thiện 4)", "mean_hạt(ô có mặt/ô bắt buộc)", ">=0.99", "warn", "report_only"),
    ("Q-05", "uniqueness", "text", "không trùng chính xác sau chuẩn hoá (chữ thường, gộp khoảng trắng)", "1 - dòng_trùng_bị_bỏ/n", ">=0.99", "info", "flag_dup"),
    ("Q-06", "uniqueness", "text", "không gần trùng (MinHash 5 từ, Jaccard >= 0,9, num_perm 128, seed 317 — như task 10)", "1 - dòng_gần_trùng_bị_bỏ/n", ">=0.99", "info", "flag_dup"),
    ("Q-07", "uniqueness", "review_id;text", "không trùng giữa train-val-test (row_hashes.csv.gz của task 11, không mở test)", "count(khoá chung)", "=0", "block", "investigate"),
    ("Q-08", "uniqueness", "label", "trùng văn bản nhưng khác nhãn (khác y_t1, hoặc cùng biết y_t2 mà khác)", "count(dòng mâu thuẫn)/n", "=0.0", "block", "drop_group"),
    ("Q-09", "timeliness", "benchmark", "tính kịp thời của review người viết theo năm thu thập ở mức nguồn (OpSpam 2011, Deception 2013, S2-OR 2018); S1 không có ngày từng review", "max(0, 1 - (2026,93 - năm_thu)/2,0)", ">=0.5", "warn", "report_limitation"),
    ("Q-10", "validity", "rating", "rating thuộc {1..5} (chỉ S2; S1 không có rating)", "count(in_set)/n_áp_dụng", "=1.0", "block", "reject_row"),
    ("Q-11", "validity", "label_raw", "nhãn gốc hợp lệ theo nguồn: S1 {truthful, deceptive}; S2 {CG, OR}", "count(valid)/n", "=1.0", "block", "reject_row"),
    ("Q-12", "validity", "text", "UTF-8 sạch: không ký tự thay thế U+FFFD, không ký tự điều khiển", "count(OK)/n", "=1.0", "block", "reject_row"),
    ("Q-13", "validity", "text", "không còn HTML entity (&amp; &#39; ...)", "count(OK)/n", ">=0.999", "warn", "normalize"),
    ("Q-14", "validity", "text", "văn bản >= 3 từ", "count(n_tu>=3)/n", ">=0.99", "warn", "report_only"),
    ("Q-15", "validity", "text", "không 2+ khoảng trắng liền, không xuống dòng, không nháy cong, không khoảng trắng đầu/cuối (dấu vết định dạng lộ nguồn)", "count(OK)/n", ">=0.99", "warn", "normalize"),
    ("Q-16", "accuracy", "y_t1;y_t2;y_3lop", "nhãn tầng khớp đặc tả ánh xạ nguồn (plan 3.2: S1 truthful/deceptive -> Người, That/Gia; S2 CG -> AI; S2 OR -> Người)", "count(khớp LABEL_MAP)/n", "=1.0", "block", "reject_split"),
    ("Q-17", "consistency", "rating", "rating là số nguyên thang 1–5 (chỉ S2)", "count(rating % 1 == 0)/n_áp_dụng", "=1.0", "block", "reject_split"),
    ("Q-18", "consistency", "category_raw", "category thuộc từ vựng chung 10 danh mục (bỏ hậu tố _5)", "count(in_vocab)/n_áp_dụng", "=1.0", "warn", "harmonize"),
    ("Q-19", "accuracy/leak", "cột không phải văn bản", "rò rỉ theo nhãn: probe LR chỉ học trên cột không phải văn bản (chỉ báo thiếu, polarity, writer_type) không đoán được nhãn (s_leak = 1 − AUC_probe; 0,5 = không lối tắt); chặn bằng src/data/columns.py model_input()", "1 - AUC(LR(cột) -> nhãn)", ">=0.40", "block", "route_or_drop_feature"),
    ("Q-20", "timeliness", "source;label_raw", "tính kịp thời của nguồn sinh lớp AI (GPT-2, 02/2019); độ biến động = chu kỳ thế hệ LLM ≈ 2,0 năm (GPT-2 02/2019 -> GPT-3 05/2020 -> GPT-4 03/2023; Radford et al. 2019, Brown et al. 2020, OpenAI 2023)", "max(0, 1 - (2026,93 - 2019,1)/2,0)", ">=0.5", "warn", "report_limitation"),
    ("Q-21", "validity", "text", "review OpSpam dài >= 150 ký tự (tiêu chí chọn review của Ott et al. 2011; chỉ dòng thuộc OpSpam)", "count(len>=150)/n_áp_dụng", "=1.0", "warn", "report_only"),
    ("Q-22", "validity", "text", "không ký tự lạ (ngoài ASCII in được, ví dụ mojibake 'û', 'í')", "count(OK)/n", ">=0.999", "info", "normalize"),
    ("Q-23", "consistency", "entity;polarity;label_raw", "ô OpSpam khách sạn × cực tính × nhãn đủ 20 review như thiết kế Ott 2011/2013 (chỉ dòng OpSpam, đo trên toàn bảng)", "count(dòng ở ô đủ 20)/n_áp_dụng", "=1.0", "warn", "report_only"),
    ("Q-24", "consistency", "writer_type;label_raw", "kiểu người viết khớp nhãn gốc (turker/employee/turker_or_employee <-> deceptive; customer <-> truthful, OR; gpt2 <-> CG)", "count(khớp)/n", "=1.0", "block", "investigate"),
    ("Q-25", "accuracy", "y_t1;y_t2", "tỷ lệ nghi sai nhãn bằng confident learning (cleanlab.find_label_issues) trên xác suất OOF của baseline task 13 (Tầng 1, S2) và task 14 (Tầng 2, chỉ văn bản); chỉ đo, không sửa nhãn", "1 - n_nghi_sai/n_có_OOF", ">=0.95", "warn", "report_only"),
]
RULE_COLUMNS = ["quality_id", "dimension", "column", "rule", "formula", "threshold", "severity", "action"]


def rules_table() -> pd.DataFrame:
    return pd.DataFrame(QUALITY_RULES, columns=RULE_COLUMNS)


def _present(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "fciu":
        return s.notna()
    return s.notna() & (s.astype(str).str.strip() != "")


def _col(df: pd.DataFrame, c: str) -> pd.Series:
    return df[c] if c in df else pd.Series(pd.NA, index=df.index, dtype="object")


def _is_opspam(df: pd.DataFrame) -> pd.Series:
    """Dòng thuộc OpSpam: benchmark opspam, hoặc dòng Deception khớp OpSpam."""
    b = _col(df, "benchmark")
    return (b == "opspam") | ((b == "deception") & _present(_col(df, "opspam_review_id")))


def _scope(df: pd.DataFrame) -> pd.Series:
    b = _col(df, "benchmark").astype("object")
    out = b.copy()
    out[(b == "deception") & _present(_col(df, "opspam_review_id"))] = "deception_opspam"
    return out


# --------------------------------------------------------------------------- Completeness (Q-01..Q-04)
def completeness(df: pd.DataFrame) -> pd.Series:
    """Q-01..Q-04: 1 − ô thiếu / ô bắt buộc của dòng; cột bắt buộc khác nhau theo nguồn."""
    out = pd.Series(np.nan, index=df.index)
    sc = _scope(df)
    for key, cols in REQUIRED.items():
        m = sc == key
        if m.any():
            out[m] = np.mean([_present(_col(df.loc[m], c)).to_numpy() for c in cols], axis=0)
    return out


MISSING_COLS = ("rating", "category_raw", "entity", "polarity", "ott_fold")


def missing_matrix(df: pd.DataFrame, cols=MISSING_COLS) -> pd.DataFrame:
    """Chỉ báo thiếu (1 = thiếu) của các cột không phải văn bản — đầu vào probe ``s_leak`` (Q-19)."""
    return pd.DataFrame({c: (~_present(df[c])).astype(int) for c in cols if c in df}, index=df.index)


# --------------------------------------------------------------------------- Uniqueness (Q-05..Q-08)
DEDUP_DEFAULT = dict(k=5, threshold=0.9, num_perm=128, seed=317)   # giống task 10 (configs/data.yaml)


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm y_t1, y_t2, y_3lop theo LABEL_MAP (Deception không có cột y_t1 -> thêm "Nguoi")."""
    d = df.copy()
    triples = [LABEL_MAP.get((s, lab), (None, None, None)) for s, lab in zip(d["source"], d["label_raw"])]
    for i, c in enumerate(["y_t1", "y_t2", "y_3lop"]):
        if c not in d:
            d[c] = pd.Series([t[i] for t in triples], index=d.index, dtype="object")
    return d


def duplicate_flags(df: pd.DataFrame, near: bool = True, **dedup) -> pd.DataFrame:
    """Cờ trùng của từng dòng bằng đúng hàm khử trùng của task 10.

    Cột: ``trung_chinh_xac`` (bản trùng bị bỏ), ``gan_trung`` (bản gần trùng bị bỏ),
    ``mau_thuan`` (nằm trong nhóm trùng mà khác nhãn — Q-08).
    """
    p = {**DEDUP_DEFAULT, **dedup}
    d = add_labels(df.reset_index().rename(columns={"index": "_idx"}))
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
def collect_year(df: pd.DataFrame) -> pd.Series:
    b, lab = _col(df, "benchmark"), _col(df, "label_raw")
    y = pd.Series(np.nan, index=df.index)
    y[b == "opspam"] = COLLECT_YEAR["opspam"]
    y[b == "deception"] = COLLECT_YEAR["deception"]
    y[(b == "s2") & (lab == "OR")] = COLLECT_YEAR[("s2", "OR")]
    y[(b == "s2") & (lab == "CG")] = COLLECT_YEAR[("s2", "CG")]
    return y


def timeliness(df: pd.DataFrame, reference_year: float = REFERENCE_YEAR,
               volatility: float = VOLATILITY_YEARS) -> pd.Series:
    """Q-09, Q-20: max(0; 1 − tuổi/độ biến động), tuổi tính từ năm thu thập/sinh của nguồn."""
    age = reference_year - collect_year(df)
    return (1 - age / volatility).clip(lower=0)


# --------------------------------------------------------------------------- Validity (Q-10..Q-15, Q-21, Q-22)
def validity_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Từng điều kiện hợp lệ (1/0; NaN = không áp dụng)."""
    text = df["text"]
    is_str = text.map(lambda t: isinstance(t, str))
    t = text.where(is_str, "").astype(str)
    s2 = (df["source"] == "S2").to_numpy()
    r = pd.to_numeric(_col(df, "rating"), errors="coerce")
    ok_label = pd.Series([lab in ALLOWED_LABELS.get(s, set()) for s, lab in zip(df["source"], df["label_raw"])],
                         index=df.index)
    ops = _is_opspam(df)
    checks = pd.DataFrame({
        "Q-10 rating 1..5": r.isin([1, 2, 3, 4, 5]).astype(float).where(s2),
        "Q-11 nhãn hợp lệ theo nguồn": ok_label.astype(float),
        "Q-12 UTF-8 sạch": (is_str & ~t.str.contains("�", regex=False) & ~t.str.contains(CTRL)).astype(float),
        "Q-13 không HTML entity": (~t.str.contains(HTML_ENTITY)).astype(float),
        "Q-14 ≥ 3 từ": (t.str.split().str.len() >= MIN_WORDS).astype(float),
        "Q-15 khoảng trắng/nháy chuẩn": (~(t.str.contains(r"\s{2,}|\n") | t.str.contains(CURLY)
                                          | (t != t.str.strip()))).astype(float),
        "Q-21 OpSpam ≥ 150 ký tự": (t.str.len() >= MIN_CHARS_OTT).astype(float).where(ops),
        "Q-22 không ký tự lạ": (~t.str.contains(ODD_CHAR)).astype(float),
    }, index=df.index)
    return checks


def validity(df: pd.DataFrame) -> pd.Series:
    """Q-10..Q-15, Q-21, Q-22: tỷ lệ điều kiện hợp lệ đạt trên số điều kiện áp dụng của dòng."""
    return validity_checks(df).mean(axis=1, skipna=True)


# --------------------------------------------------------------------------- Consistency (Q-08, Q-17, Q-18, Q-23, Q-24)
def harmonize_category(s: pd.Series) -> pd.Series:
    """Bỏ hậu tố ``_5`` (5-core) để về từ vựng danh mục chung."""
    return s.where(s.isna(), s.astype(str).str.replace(r"_5$", "", regex=True))


def label_spec_ok(df: pd.DataFrame) -> pd.Series:
    """Q-16: nhãn tầng có trong bảng khớp với LABEL_MAP của nhãn gốc."""
    d = add_labels(df)
    ok = []
    for s, lab, y1, y2 in zip(d["source"], d["label_raw"], d["y_t1"], d["y_t2"]):
        e = LABEL_MAP.get((s, lab))
        ok.append(e is not None and e[0] == y1 and (e[1] is None or e[1] == y2))
    return pd.Series(ok, index=df.index).astype(float)


def cell_balance(df: pd.DataFrame, size: int = OPSPAM_CELL) -> pd.Series:
    """Q-23: dòng OpSpam nằm trong ô khách sạn × cực tính × nhãn có đúng ``size`` review."""
    ops = _is_opspam(df)
    out = pd.Series(np.nan, index=df.index)
    if ops.any():
        d = df.loc[ops]
        n = d.groupby(["entity", "polarity", "label_raw"], dropna=False)["review_id"].transform("size")
        out[ops] = (n == size).astype(float).to_numpy()
    return out


def writer_ok(df: pd.DataFrame) -> pd.Series:
    w = _col(df, "writer_type")
    return pd.Series([float(x in WRITER_BY_LABEL.get(lab, set())) for x, lab in zip(w, df["label_raw"])],
                     index=df.index)


def consistency_checks(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    r = pd.to_numeric(_col(df, "rating"), errors="coerce")
    cat = _col(df, "category_raw")
    out = pd.DataFrame({
        "Q-17 rating số nguyên": ((r % 1) == 0).astype(float).where(r.notna()),
        "Q-18 category thuộc từ vựng chung": cat.isin(CATEGORY_VOCAB).astype(float).where(_present(cat)),
        "Q-23 ô OpSpam đủ 20": cell_balance(df),
        "Q-24 người viết khớp nhãn": writer_ok(df),
    }, index=df.index)
    if flags is not None:
        out["Q-08 không mâu thuẫn nhãn"] = (~flags["mau_thuan"]).astype(float)
    return out


def consistency(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.Series:
    """Q-17, Q-18, Q-23, Q-24 (+ Q-08 khi có cờ trùng): tỷ lệ điều kiện nhất quán đạt."""
    return consistency_checks(df, flags).mean(axis=1, skipna=True)


# --------------------------------------------------------------------------- Accuracy (Q-16, Q-25)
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
    spec = label_spec_ok(df)
    if issue_ids is None:
        return spec
    return spec * (~df["review_id"].isin(issue_ids)).astype(float)


# --------------------------------------------------------------------------- gom
def score_quality(df: pd.DataFrame, issue_ids: set[str] | None = None, near_dup: bool = True,
                  flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Điểm 6 khía cạnh CLDL cho từng review (hàm bàn giao cho trang BI, task 43).

    Tham số
    -------
    df : bảng theo lược đồ v1 (``review_id, source, benchmark, text, label_raw`` bắt buộc; ``rating,
         category_raw, entity, polarity, writer_type, ott_fold, opspam_review_id, y_t1, y_t2`` nếu có).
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
    """Cải thiện 1: HTML unescape, Unicode NFC, nháy cong -> thẳng, gộp khoảng trắng, bỏ ký tự điều khiển."""
    if not isinstance(t, str):
        return t
    t = unicodedata.normalize("NFC", html.unescape(t))
    t = t.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    t = CTRL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def polarity_from_rating(rating: pd.Series, seed: int = 317) -> pd.Series:
    """Cực tính suy từ số sao theo cách Ott 2013 chọn review thật: 4–5 sao = pos, 1–2 sao = neg.

    3 sao không thuộc cực nào trong thiết kế OpSpam -> rút ngẫu nhiên pos/neg (seed cố định).
    """
    r = pd.to_numeric(rating, errors="coerce")
    out = pd.Series(pd.NA, index=rating.index, dtype="object")
    out[r >= 4] = "pos"
    out[r <= 2] = "neg"
    mid = r == 3
    out[mid] = np.random.default_rng(seed).choice(["pos", "neg"], int(mid.sum()))
    return out


def impute_column(df: pd.DataFrame, col: str, method: str, seed: int = 317,
                  donor: pd.Series | None = None) -> pd.Series:
    """Cải thiện 4: điền khuyết ``col``. ``method`` ∈ {mode, hang_so, tru_1, phan_phoi_nguon_co, tu_rating}.

    - ``mode``: giá trị phổ biến nhất; ``hang_so``: chuỗi "(khong co)"; ``tru_1``: "-1" (cách thông thường);
    - ``phan_phoi_nguon_co``: rút ngẫu nhiên từ phân phối giá trị của nguồn có cột này (``donor``);
    - ``tu_rating``: chỉ cho ``polarity`` — suy từ rating (``polarity_from_rating``).
    """
    s = df[col].astype("object").copy()
    miss = ~_present(df[col])
    if method == "mode":
        s[miss] = s[~miss].mode().iloc[0]
    elif method == "hang_so":
        s[miss] = "(khong co)"
    elif method == "tru_1":
        s[miss] = "-1"
    elif method in ("phan_phoi_nguon_co", "phan_phoi_nguoi"):
        pool = (donor if donor is not None else s[~miss]).dropna().to_numpy()
        s[miss] = np.random.default_rng(seed).choice(pool, int(miss.sum()))
    elif method == "tu_rating":
        if col != "polarity":
            raise ValueError("tu_rating chỉ dùng cho polarity")
        s[miss] = polarity_from_rating(df.loc[miss, "rating"], seed=seed)
    else:
        raise ValueError(method)
    return s
