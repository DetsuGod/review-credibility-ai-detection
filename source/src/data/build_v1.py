"""Dựng bộ dữ liệu v1-opspam: S1a = OpSpam v1.4 + S2 Salminen (task 10, đổi dữ liệu T2).

Thứ tự giống bản v0 (``build.py``): kiểm hash -> chuẩn hoá về lược đồ v1 -> kiểm tra hợp lệ
-> gán nhãn theo tầng -> khử trùng chính xác -> gần trùng (MinHash/LSH) -> gom nhóm cho task 11.
Dùng lại các hàm khử trùng của ``build.py`` (ưu tiên S1 rồi ``review_id`` nhỏ nhất, nên trong
4 cặp trùng của OpSpam bản có số thứ tự nhỏ hơn được giữ).

Lược đồ v1 khác v0: bỏ các cột S1 cũ không còn (VP, ngày, sản phẩm, helpful, ảnh, tiêu đề);
thêm ``benchmark``, ``data_version``, ``domain``, ``polarity``, ``entity``, ``writer_type``,
``ott_fold``. ``group_id`` của S1 = ``H_<khách sạn>`` (task 11 chia theo khách sạn).
Deception (S1b) sau này dựng thành file riêng, không gộp vào đây.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.build import assign_groups, dedup_exact, dedup_near, normalize_s2
from src.data.raw import (OPSPAM_DIR, OPSPAM_ZIP, load_opspam, load_raw, raw_path,
                          sha256_file)
from src.paths import RAW_DATA

DATA_VERSION = "v1-opspam"

V1_COLUMNS = [
    "review_id", "source", "benchmark", "data_version", "domain", "text", "rating",
    "category_raw", "entity", "polarity", "writer_type", "ott_fold",
    "label_raw", "y_t1", "y_t2", "y_3lop", "cluster_dup_id", "group_id",
]

ALLOWED_LABELS = {"S1": {"deceptive", "truthful"}, "S2": {"CG", "OR"}}

# Nhãn gốc -> (y_t1, y_t2, y_3lop) theo plan mục 3.2 (giữ tên lớp như v0).
LABEL_MAP = {
    ("S1", "truthful"): ("Nguoi", "That", "Human_Authentic"),
    ("S1", "deceptive"): ("Nguoi", "Gia", "Human_Fake"),
    ("S2", "CG"): ("AI", None, "AI_Generated"),
    ("S2", "OR"): ("Nguoi", None, None),
}


def verify_hashes(expected: dict[str, str]) -> dict[str, str]:
    """``expected`` có khoá ``S1a_zip`` (zip OpSpam) và ``S2``; lệch thì dừng."""
    paths = {"S1a_zip": RAW_DATA / OPSPAM_ZIP, "S2": raw_path("S2")}
    got = {}
    for key, want in expected.items():
        h = sha256_file(paths[key])
        if h != want:
            raise ValueError(f"SHA-256 {key} lệch: {h} != {want} (xem NGUON.md)")
        got[key] = h
    return got


def normalize_opspam(raw: pd.DataFrame) -> pd.DataFrame:
    """OpSpam -> lược đồ v1. ``review_id`` = S1_<pos|neg>_<tên file>, vd. S1_neg_t_monaco_17."""
    n = len(raw)
    pol = raw["polarity"].str[:3]
    return pd.DataFrame({
        "review_id": "S1_" + pol + "_" + raw["file"].str.rsplit("/", n=1).str[-1].str.removesuffix(".txt"),
        "source": "S1",
        "benchmark": "opspam",
        "domain": "hotel",
        "text": raw["text"].values,
        "rating": pd.array([pd.NA] * n, dtype="Int64"),
        "category_raw": pd.NA,
        "entity": raw["hotel"].values,
        "polarity": pol.values,
        "writer_type": np.where(raw["label"] == "deceptive", "turker", "customer"),
        "ott_fold": raw["fold"].astype("Int64").values,
        "label_raw": raw["label"].values,
    })


def normalize_s2_v1(raw: pd.DataFrame) -> pd.DataFrame:
    """S2 -> lược đồ v1; ``review_id`` giữ đúng như v0 (S2_ + số dòng) để task 11 giữ split cũ."""
    s2 = normalize_s2(raw)
    n = len(s2)
    return pd.DataFrame({
        "review_id": s2["review_id"],
        "source": "S2",
        "benchmark": "s2",
        "domain": "product",
        "text": s2["text"],
        "rating": s2["rating"],
        "category_raw": s2["category_raw"],
        "entity": s2["category_raw"],
        "polarity": pd.NA,
        "writer_type": np.where(s2["label_raw"] == "CG", "gpt2", "customer"),
        "ott_fold": pd.array([pd.NA] * n, dtype="Int64"),
        "label_raw": s2["label_raw"],
    })


def validate_v1(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hợp lệ: văn bản UTF-8 không rỗng; nhãn thuộc tập cho phép; rating 1..5 (chỉ S2)."""
    reasons = pd.Series("", index=df.index, dtype="object")

    def flag(mask, why):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        reasons.loc[mask] = reasons.loc[mask].map(lambda r: why if r == "" else f"{r};{why}")

    is_str = df["text"].map(lambda t: isinstance(t, str))
    flag(~is_str | (df["text"].astype(str).str.strip() == ""), "text_rong")
    flag(is_str & df["text"].astype(str).str.contains("�", regex=False), "text_loi_encoding")
    r = pd.to_numeric(df["rating"], errors="coerce")
    flag((df["source"] == "S2") & ~r.isin([1, 2, 3, 4, 5]), "rating_ngoai_1_5")
    ok = [lab in ALLOWED_LABELS.get(s, set()) for s, lab in zip(df["source"], df["label_raw"])]
    flag(~pd.Series(ok, index=df.index), "nhan_khong_hop_le")
    bad = reasons != ""
    valid = df.loc[~bad].copy()
    valid["rating"] = pd.to_numeric(valid["rating"]).astype("Int64")
    invalid = df.loc[bad].copy()
    invalid.insert(0, "ly_do", reasons[bad])
    return valid.reset_index(drop=True), invalid.reset_index(drop=True)


def check_opspam_cells(df: pd.DataFrame) -> None:
    """Mỗi ô khách sạn × cực tính × nhãn đúng 20 review (trước khử trùng); lệch thì dừng."""
    s1 = df[df["source"] == "S1"]
    cells = s1.groupby(["entity", "polarity", "label_raw"]).size()
    if len(cells) != 80 or not (cells == 20).all():
        raise ValueError(f"Cấu trúc OpSpam lệch: {cells[cells != 20].to_dict()}")


def assign_labels_v1(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    triples = [LABEL_MAP[(s, lab)] for s, lab in zip(df["source"], df["label_raw"])]
    for i, col in enumerate(["y_t1", "y_t2", "y_3lop"]):
        df[col] = pd.Series([t[i] for t in triples], index=df.index, dtype="object")
    return df


def assign_groups_v1(df: pd.DataFrame, prefix_words: int) -> tuple[pd.DataFrame, dict]:
    """S2: cụm tiền tố CG/OR như v0. S1: group_id = H_<khách sạn>."""
    tmp = df.assign(product_id=df["entity"])
    out, stats = assign_groups(tmp, prefix_words)
    s1 = out["source"] == "S1"
    out.loc[s1, "group_id"] = "H_" + out.loc[s1, "entity"].astype(str)
    stats.pop("s1_so_san_pham", None)
    stats["s1_so_khach_san"] = int(out.loc[s1, "entity"].nunique())
    return out.drop(columns="product_id"), stats


@dataclass
class BuildResult:
    data: pd.DataFrame
    invalid: pd.DataFrame
    duplicates: pd.DataFrame
    conflicts: pd.DataFrame
    near_pairs: pd.DataFrame
    summary: dict


def build_dataset_v1(cfg: dict, log=print) -> BuildResult:
    dd, gp = cfg["dedup"], cfg["grouping"]
    summary: dict = {"data_version": DATA_VERSION}

    summary["raw_sha256"] = verify_hashes(cfg["v1_opspam"]["raw_sha256"])
    log(f"[1] SHA-256 khớp NGUON.md: {list(summary['raw_sha256'])}")

    raw1, raw2 = load_opspam(RAW_DATA / OPSPAM_DIR), load_raw("S2")
    df = pd.concat([normalize_opspam(raw1), normalize_s2_v1(raw2)], ignore_index=True)
    df["data_version"] = DATA_VERSION
    if df["review_id"].duplicated().any():
        raise ValueError("review_id trùng sau chuẩn hoá")
    summary["b2_tho"] = {"S1": len(raw1), "S2": len(raw2)}
    log(f"[2] Thô S1 (OpSpam)={len(raw1):,} S2={len(raw2):,}; tổng {len(df):,}")

    df, invalid = validate_v1(df)
    check_opspam_cells(df)
    summary["b3_khong_hop_le"] = int(len(invalid))
    summary["b3_ly_do"] = invalid["ly_do"].value_counts().to_dict() if len(invalid) else {}
    log(f"[3] Không hợp lệ: {len(invalid):,} {summary['b3_ly_do']}; ô OpSpam đủ 20; còn {len(df):,}")

    df = assign_labels_v1(df)

    ex = dedup_exact(df)
    summary["b4_trung_chinh_xac"] = ex.stats
    summary["b4_trung_chinh_xac_theo_nguon"] = ex.removed["source"].value_counts().sort_index().to_dict()
    log(f"[4a] Trùng chính xác: {ex.stats} theo nguồn {summary['b4_trung_chinh_xac_theo_nguon']}; còn {len(ex.kept):,}")
    nr = dedup_near(ex.kept, dd["shingle_words"], dd["jaccard"], dd["num_perm"], dd["minhash_seed"])
    summary["b4_gan_trung"] = nr.stats
    summary["b4_gan_trung_theo_nguon"] = nr.removed["source"].value_counts().sort_index().to_dict()
    log(f"[4b] Gần trùng (Jaccard >= {dd['jaccard']}): {nr.stats}; còn {len(nr.kept):,}")

    data, gstats = assign_groups_v1(nr.kept, gp["s2_prefix_words"])
    summary["b6_gom_nhom"] = gstats
    data = data[V1_COLUMNS].sort_values("review_id", kind="mergesort").reset_index(drop=True)
    summary["ket_qua_so_dong"] = int(len(data))
    summary["ket_qua_theo_nguon"] = data["source"].value_counts().sort_index().to_dict()
    summary["ket_qua_theo_y_3lop"] = data["y_3lop"].fillna("(trong: S2-OR)").value_counts().sort_index().to_dict()
    summary["ket_qua_S1_cuc_tinh_x_nhan"] = {f"{p}|{y}": int(n) for (p, y), n in
                                              data[data["source"] == "S1"].groupby(["polarity", "y_t2"]).size().items()}
    log(f"[5] Kết quả: {len(data):,} dòng; {summary['ket_qua_theo_nguon']}; y_3lop={summary['ket_qua_theo_y_3lop']}")

    dups = pd.concat([ex.removed, nr.removed], ignore_index=True)
    confs = pd.concat([ex.conflict, nr.conflict], ignore_index=True)
    return BuildResult(data, invalid, dups, confs, nr.pairs, summary)
