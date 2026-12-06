"""Dựng bộ Deception (S1b, Li et al. 2014) thành file riêng (task 10, đổi dữ liệu T2).

Đo riêng, không gộp với v1-opspam: bộ này chứa trọn 1.600 review OpSpam. Mỗi dòng mang
``opspam_review_id`` (khoá ``review_id`` bên v1-opspam) để task 11 và các thí nghiệm chéo lĩnh vực
loại được phần trùng. Thứ tự: kiểm hash -> đọc, gán khối (``load_li2014``) -> khớp OpSpam -> lược đồ
-> hợp lệ -> nhãn -> khử trùng chính xác, gần trùng -> gom nhóm.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.data.build import dedup_exact, dedup_near
from src.data.build_v1 import LABEL_MAP, BuildResult, normalize_opspam, validate_v1
from src.data.raw import (LI2014_FILE, LI2014_SHA256, OPSPAM_DIR, load_li2014, load_opspam,
                          sha256_file)
from src.paths import RAW_DATA

DATA_VERSION = "v1-deception"

DECEPTION_COLUMNS = [
    "review_id", "source", "benchmark", "data_version", "domain", "text", "entity", "polarity",
    "writer_type", "ott_fold", "opspam_review_id", "label_raw", "y_t2", "cluster_dup_id", "group_id",
]


def _alnum(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def match_opspam(li: pd.DataFrame, ops: pd.DataFrame) -> pd.DataFrame:
    """Gắn review_id, khách sạn, fold OpSpam cho dòng khớp văn bản (chuẩn hoá chữ–số).

    Văn bản trùng trong OpSpam (4 cặp) -> lấy review_id nhỏ nhất, giống luật khử trùng v1-opspam.
    Dừng nếu không khớp đủ 1.600 dòng hoặc dòng khớp nằm ngoài khối OpSpam.
    """
    o = normalize_opspam(ops).assign(_k=lambda d: d["text"].map(_alnum)).sort_values("review_id")
    o = o.drop_duplicates("_k")[["_k", "review_id", "entity", "ott_fold"]]
    out = li.assign(_k=li["text"].map(_alnum)).merge(o, on="_k", how="left").drop(columns="_k")
    hit = out["review_id"].notna()
    in_block = (out["domain"] == "hotel") & out["writer_type"].isin(["turker", "customer"])
    if hit.sum() != len(ops) or not (hit == in_block).all():
        raise ValueError(f"Khớp OpSpam lệch: {int(hit.sum())} dòng, ngoài khối {int((hit != in_block).sum())}")
    return out.rename(columns={"review_id": "opspam_review_id"})


def normalize_deception(li: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "review_id": "S1b_" + li["pid"].map("{:04d}".format),
        "source": "S1",
        "benchmark": "deception",
        "domain": li["domain"].values,
        "text": li["text"].values,
        "rating": pd.array([pd.NA] * len(li), dtype="Int64"),
        "entity": li["entity"].values,
        "polarity": li["polarity"].values,
        "writer_type": li["writer_type"].values,
        "ott_fold": li["ott_fold"].astype("Int64").values,
        "opspam_review_id": li["opspam_review_id"].values,
        "label_raw": li["label"].values,
    })


def assign_groups_deception(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Khách sạn OpSpam -> H_<khách sạn>; nhân viên khách sạn (không rõ khách sạn) -> HE_<review>;
    nhà hàng, bác sĩ -> R_/D_<review> (không có tên thực thể). cluster_dup_id = review_id."""
    df = df.copy()
    pre = {"restaurant": "R_", "doctor": "D_", "hotel": "HE_"}
    df["group_id"] = np.where(df["entity"].notna(), "H_" + df["entity"].astype(str),
                              df["domain"].map(pre) + df["review_id"])
    df["cluster_dup_id"] = df["review_id"]
    return df, {"so_nhom": int(df["group_id"].nunique()),
                "so_khach_san_opspam": int(df["entity"].nunique())}


def build_deception(cfg: dict, log=print) -> BuildResult:
    dd = cfg["dedup"]
    summary: dict = {"data_version": DATA_VERSION}
    h = sha256_file(RAW_DATA / LI2014_FILE)
    if h != cfg["v1_deception"]["raw_sha256"] or h != LI2014_SHA256:
        raise ValueError(f"SHA-256 Deception lệch: {h} (xem NGUON.md)")
    summary["raw_sha256"] = {"S1b": h}
    log("[1] SHA-256 khớp NGUON.md")

    li = match_opspam(load_li2014(), load_opspam(RAW_DATA / OPSPAM_DIR))
    df = normalize_deception(li)
    df["data_version"] = DATA_VERSION
    summary["b2_tho"] = int(len(df))
    summary["b2_khop_opspam"] = int(df["opspam_review_id"].notna().sum())
    summary["b2_khoi"] = {f"{d}|{p}|{l}|{w}": int(n) for (d, p, l, w), n in
                          df.groupby(["domain", "polarity", "label_raw", "writer_type"]).size().items()}
    log(f"[2] Thô {len(df):,} dòng; khớp OpSpam {summary['b2_khop_opspam']:,}")

    df, invalid = validate_v1(df)
    summary["b3_khong_hop_le"] = int(len(invalid))
    log(f"[3] Không hợp lệ: {len(invalid)}; còn {len(df):,}")

    df["y_t1"] = "Nguoi"
    df["y_t2"] = [LABEL_MAP[("S1", lab)][1] for lab in df["label_raw"]]
    ex = dedup_exact(df)
    summary["b4_trung_chinh_xac"] = ex.stats
    nr = dedup_near(ex.kept, dd["shingle_words"], dd["jaccard"], dd["num_perm"], dd["minhash_seed"])
    summary["b4_gan_trung"] = nr.stats
    log(f"[4] Trùng chính xác {ex.stats}; gần trùng {nr.stats}; còn {len(nr.kept):,}")

    data, gstats = assign_groups_deception(nr.kept)
    summary["b6_gom_nhom"] = gstats
    data = data[DECEPTION_COLUMNS].sort_values("review_id", kind="mergesort").reset_index(drop=True)
    summary["ket_qua_so_dong"] = int(len(data))
    summary["ket_qua_linh_vuc_x_nhan"] = {f"{d}|{y}": int(n) for (d, y), n in
                                          data.groupby(["domain", "y_t2"]).size().items()}
    summary["ket_qua_khong_thuoc_opspam"] = int(data["opspam_review_id"].isna().sum())
    log(f"[5] Kết quả {len(data):,} dòng; {summary['ket_qua_linh_vuc_x_nhan']}")

    dups = pd.concat([ex.removed, nr.removed], ignore_index=True)
    confs = pd.concat([ex.conflict, nr.conflict], ignore_index=True)
    return BuildResult(data, invalid, dups, confs, nr.pairs, summary)
