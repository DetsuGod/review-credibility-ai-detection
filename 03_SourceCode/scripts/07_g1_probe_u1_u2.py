"""Task 31 (bổ sung) — cổng G1 (probe rò rỉ) cho U1 E_Nhóm và U2 E_HQ của task 30.

Chạy sau 05_enrich_b5.py:
    $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/07_g1_probe_u1_u2.py

Cùng cách đo với U3 ở 05_thu_nhanh_lam_giau.py (PRE_REGISTRATION §3.2): LR 5-fold OOF theo ``fold`` trên train,
chỉ dùng các cột mới, đúng bộ cột đã đưa vào G3 ở 06_thu_nhanh_g3.py.
- U1 ở Tầng 1 (bỏ 4 cột rating/nhãn), mọi dòng: probe ``source``, ``y_t1`` và ``source`` trong dòng Người.
- U1 ở Tầng 2 và U2: chỉ dùng trên S1, nên ``source`` hằng và ``y_t1`` hằng (toàn Người); G1 như định nghĩa
  không áp dụng. Probe ``y_t2`` chỉ để tham khảo (``cluster_fake_rate_*`` là mã hoá nhãn OOF nên cao là chủ ý).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.split import load_split  # noqa: E402
from src.enrich.candidates import probe_auc  # noqa: E402
from src.paths import ENRICHED_DATA, RESULTS  # noqa: E402

OUT = RESULTS / "h1_nang_cao" / "thu_nhanh"
DROP_T1 = ("rating_dev", "iqr_rating_flag", "cluster_fake_rate_km", "cluster_fake_rate_gmm")


def ket_luan(auc: float, tham_khao: bool = False) -> str:
    if np.isnan(auc):
        return "không áp dụng"
    if tham_khao:
        return "tham khảo"
    return "CHẶN (≥ 0,90)" if auc >= 0.90 else ("cần giải thích (0,70–0,90)" if auc >= 0.70 else "ĐẠT (< 0,70)")


train = load_split("train")[["review_id", "source", "y_t1", "y_t2", "fold"]]
rows = []
for ma, ten in [("U1", "e_nhom"), ("U2", "e_hq")]:
    e = pd.read_parquet(ENRICHED_DATA / f"{ten}.parquet")
    d = train.merge(e[e["split"] == "train"].drop(columns="split"), on="review_id", how="inner", validate="1:1")
    assert len(d) == len(train), f"{ten}: thiếu dòng train"
    cols = [c for c in e.columns if c not in ("split", "review_id")]
    if ma == "U1":
        X, f = d[[c for c in cols if c not in DROP_T1]], d["fold"].to_numpy()
        hm = (d["y_t1"] == "Nguoi").to_numpy()
        for probe, auc in [
            ("Tầng 1: source (S1/S2), mọi dòng", probe_auc(X, (d["source"] == "S2").to_numpy(), f)),
            ("Tầng 1: y_t1 (AI/Người)", probe_auc(X, (d["y_t1"] == "AI").to_numpy(), f)),
            ("Tầng 1: source trong dòng Người", probe_auc(X[hm], (d.loc[hm, "source"] == "S2").to_numpy(), f[hm])),
        ]:
            rows.append({"ung_vien": ma, "probe": probe, "auc": auc, "ket_luan_g1": ket_luan(auc)})
    s1 = d[d["source"] == "S1"].reset_index(drop=True)
    auc = probe_auc(s1[cols], (s1["y_t2"] == "Gia").to_numpy(), s1["fold"].to_numpy())
    rows.append({"ung_vien": ma, "probe": "Tầng 2 (S1): y_t2 (Giả/Thật), tham khảo, không phải rò rỉ", "auc": auc,
                 "ket_luan_g1": ket_luan(auc, tham_khao=True)})
    rows.append({"ung_vien": ma, "probe": "Tầng 2 (S1): source, y_t1 (hằng trong S1)", "auc": np.nan,
                 "ket_luan_g1": ket_luan(np.nan)})

g1 = pd.DataFrame(rows)
g1.to_csv(OUT / "g1_probe_u1_u2.csv", index=False, encoding="utf-8")
print(g1.to_string())
