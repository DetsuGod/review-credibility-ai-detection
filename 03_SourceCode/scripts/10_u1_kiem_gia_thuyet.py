"""Hồ sơ U1, phần 3: kiểm chứng giả thuyết cơ chế P1–P4 (HO_SO_U1.md mục 3).

CHỈ CHẠY SAU KHI KIỆT DUYỆT giả thuyết trong ``08_QuanLyNhom/nhat_ky_thay_doi.md``. Nếu Kiệt sửa giả thuyết,
sửa script này cho khớp trước khi chạy. Script tự dừng nếu chưa có biến môi trường ``U1_GIA_THUYET_DA_DUYET=1``.
    $env:PYTHONPATH="03_SourceCode"; $env:U1_GIA_THUYET_DA_DUYET="1"; python 03_SourceCode/scripts/10_u1_kiem_gia_thuyet.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, seed  # noqa: E402
from src.enrich.h1_t1 import fit_predict, t1_frames  # noqa: E402
from src.paths import RESULTS  # noqa: E402

if os.environ.get("U1_GIA_THUYET_DA_DUYET") != "1":
    sys.exit("Giả thuyết U1 chưa được Kiệt duyệt: không chạy (xem HO_SO_U1.md mục 3).")

SEEDS = [int(s) for s in load_config("seeds")["stability"]]
OUT = RESULTS / "h1_nang_cao" / "u1_ho_so"
B, SEED = 2000, seed()


def mf1(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="macro", zero_division=0)


tr, va, U1 = t1_frames()
y = (va["y_t1"] == "AI").to_numpy(int)
nw_tr = tr["text"].astype(str).str.split().str.len()
nw_va = va["text"].astype(str).str.split().str.len()
q1, q2 = np.quantile(nw_tr, [1 / 3, 2 / 3])
bin_ = np.where(nw_va <= q1, "ngan", np.where(nw_va <= q2, "vua", "dai"))
P = {(c, s): fit_predict(tr, va, cols, s) for s in SEEDS for c, cols in [("raw", ["txt_score"]), ("u1", ["txt_score", *U1])]}

# P1, P2: Δ theo nhóm độ dài (TB 5 seed) + bootstrap theo group_id trên seed 2026
rows = []
for b in ("ngan", "vua", "dai"):
    k = bin_ == b
    d = [mf1(y[k], P[("u1", s)][k]) - mf1(y[k], P[("raw", s)][k]) for s in SEEDS]
    rows.append({"nhom_do_dai": b, "n": int(k.sum()), "delta_tb_5seed": float(np.mean(d))})
g = va["group_id"].to_numpy()
ug = np.unique(g)
idx_by_g = pd.Series(np.arange(len(g))).groupby(g).apply(np.array).to_dict()
rng = np.random.default_rng(SEED)
p0, p1 = P[("raw", SEEDS[0])], P[("u1", SEEDS[0])]
boot = {"ngan": [], "dai": [], "ngan_tru_dai": []}
for _ in range(B):
    ii = np.concatenate([idx_by_g[x] for x in rng.choice(ug, len(ug), replace=True)])
    dd = {}
    for b in ("ngan", "dai"):
        k = ii[bin_[ii] == b]
        dd[b] = mf1(y[k], p1[k]) - mf1(y[k], p0[k])
        boot[b].append(dd[b])
    boot["ngan_tru_dai"].append(dd["ngan"] - dd["dai"])
ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in boot.items()}
bang = pd.DataFrame(rows)

# P3, P4: đếm ca được sửa / bị làm hỏng (seed 2026, ngưỡng 0,5)
h0, h1 = (p0 >= 0.5).astype(int), (p1 >= 0.5).astype(int)
sua, hong = (h0 != y) & (h1 == y), (h0 == y) & (h1 != y)
s2 = (va["source"] == "S2").to_numpy()
ket = {
    "nguong_do_dai_train": [float(q1), float(q2)],
    "P1_ci_ngan_tru_dai": ci["ngan_tru_dai"], "P1_dat": ci["ngan_tru_dai"][0] > 0,
    "P2_ci_dai": ci["dai"], "P2_dat": ci["dai"][0] <= 0 <= ci["dai"][1],
    "P3_s2_sua_ai_bo_sot": int((sua & s2 & (y == 1)).sum()), "P3_s2_sua_nguoi_to_oan": int((sua & s2 & (y == 0)).sum()),
    "P4_so_ca_sua": int(sua.sum()), "P4_so_ca_hong": int(hong.sum()),
}
ket["P3_dat"] = ket["P3_s2_sua_ai_bo_sot"] > ket["P3_s2_sua_nguoi_to_oan"]
ket["P4_dat"] = ket["P4_so_ca_sua"] >= 1.5 * max(ket["P4_so_ca_hong"], 1)
ket["co_che_kiem_chung"] = bool(ket["P1_dat"] and ket["P2_dat"])
bang.to_csv(OUT / "gia_thuyet_theo_do_dai.csv", index=False, encoding="utf-8")
(OUT / "gia_thuyet_ket_qua.json").write_text(json.dumps(ket, ensure_ascii=False, indent=2), encoding="utf-8")
va.loc[sua | hong, ["review_id", "source", "y_t1", "text"]].assign(
    loai=np.where(sua[sua | hong], "duoc_sua", "bi_hong"), p_raw=p0[sua | hong], p_u1=p1[sua | hong]
).to_csv(OUT / "ca_sua_hong_seed2026.csv", index=False, encoding="utf-8")
print(bang.to_string()); print(json.dumps(ket, ensure_ascii=False, indent=2))
