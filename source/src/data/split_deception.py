"""Chia bộ Deception (S1b) — task 11, cách chia Lên chốt 06/12/2026.

- 1.596 dòng OpSpam (``opspam_review_id`` có giá trị): giữ đúng tập và fold OOF của v1-opspam
  (tập lấy từ sổ ``row_hashes.csv.gz``, fold từ ``train.parquet`` của v1-opspam; không mở test).
  Mô hình train trên OpSpam không gặp lại review đó trong val/test của Deception và ngược lại.
- 1.236 dòng còn lại (nhân viên khách sạn, nhà hàng, bác sĩ; không có tên thực thể): chia ngẫu nhiên
  phân tầng theo lĩnh vực × nhãn, tỉ lệ ``ratios`` (train/val/test); fold OOF trong train chia đều
  theo tầng, 5 fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .build import norm_text
from .split import SPLITS


def deception_stratum(df: pd.DataFrame) -> pd.Series:
    return df["domain"].astype(str) + "|" + df["y_t2"].astype(str)


def make_split_deception(df: pd.DataFrame, op_split: pd.Series, op_fold: pd.Series, cfg: dict,
                         seed: int) -> tuple[dict[str, pd.DataFrame], dict]:
    """``op_split``/``op_fold``: index = review_id bên v1-opspam."""
    df = df.sort_values("review_id", kind="mergesort").reset_index(drop=True)
    is_op = df["opspam_review_id"].notna()
    which = pd.Series(index=df.index, dtype=object)
    fold = pd.Series(np.nan, index=df.index)
    which[is_op] = df.loc[is_op, "opspam_review_id"].map(op_split)
    if which[is_op].isna().any():
        raise ValueError("có dòng OpSpam không có trong split v1-opspam")
    tr_op = is_op & (which == "train")
    fold[tr_op] = df.loc[tr_op, "opspam_review_id"].map(op_fold)

    rng = np.random.default_rng(seed)
    r_tr, r_va, _ = cfg["ratios"]
    n_folds = cfg["n_folds"]
    rest = df[~is_op]
    for _, idx in rest.groupby(deception_stratum(rest), sort=True).groups.items():
        idx = np.array(sorted(idx))[rng.permutation(len(idx))]
        n_tr, n_va = round(len(idx) * r_tr), round(len(idx) * r_va)
        which[idx[:n_tr]] = "train"
        which[idx[n_tr:n_tr + n_va]] = "val"
        which[idx[n_tr + n_va:]] = "test"
        fold[idx[:n_tr]] = np.arange(n_tr) % n_folds

    out = {}
    for name in SPLITS:
        part = df[which.to_numpy() == name].copy()
        if name == "train":
            if part.index.map(fold).isna().any():
                raise ValueError("có dòng train không có fold")
            part["fold"] = fold[part.index].astype(int).to_numpy()
        out[name] = part.reset_index(drop=True)
    meta = {"ratios_phan_ngoai_opspam": cfg["ratios"], "n_folds": n_folds,
            "opspam_giu_tap_v1": {k: int((which[is_op] == k).sum()) for k in SPLITS},
            "ngoai_opspam": {k: int((which[~is_op] == k).sum()) for k in SPLITS}}
    return out, meta


def check_split_deception(splits: dict[str, pd.DataFrame], n_input: int, op_split: pd.Series) -> dict:
    res: dict = {"so_dong": {k: len(v) for k, v in splits.items()}}
    res["du_dong"] = sum(res["so_dong"].values()) == n_input
    pairs = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]]

    def overlap(fn):
        sets = {k: set(fn(v)) for k, v in splits.items()}
        return sum(len(sets[a] & sets[b]) for a, b in pairs)
    res["review_id_trung"] = overlap(lambda v: v["review_id"])
    res["van_ban_trung"] = overlap(lambda v: v["text"].map(norm_text))
    res["nhom_trung"] = overlap(lambda v: v["group_id"])
    res["khach_san_trung"] = overlap(lambda v: v["entity"].dropna())
    res["opspam_lech_tap_v1"] = int(sum(
        (v["opspam_review_id"].dropna().map(op_split) != k).sum() for k, v in splits.items()))
    res["fold_chi_trong_train"] = all("fold" not in splits[k] for k in ("val", "test"))
    res["fold_gia_tri"] = sorted(int(x) for x in splits["train"]["fold"].unique())
    res["tang"] = {k: deception_stratum(v).value_counts().sort_index().to_dict() for k, v in splits.items()}
    res["ok"] = bool(res["du_dong"] and res["review_id_trung"] == 0 and res["van_ban_trung"] == 0
                     and res["nhom_trung"] == 0 and res["khach_san_trung"] == 0
                     and res["opspam_lech_tap_v1"] == 0 and res["fold_chi_trong_train"])
    return res
