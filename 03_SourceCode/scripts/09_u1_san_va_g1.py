"""Hồ sơ U1, phần 1–2: G4-S_san+ và phép thử phân định G1 (cách đo và luật đọc: HO_SO_U1.md mục 1–2).

    $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/09_u1_san_va_g1.py
Không mở test. Không tách kết quả theo độ dài/loại lỗi (dành cho giả thuyết mục 3, chưa được duyệt).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.enrich.h1_t1 import fit_predict, t1_frames  # noqa: E402
from src.eval import bootstrap_ci, evaluate  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.quality import acctempo as at  # noqa: E402

SEEDS = [int(s) for s in load_config("seeds")["stability"]]
OUT = RESULTS / "h1_nang_cao" / "u1_ho_so"
OUT.mkdir(parents=True, exist_ok=True)

tr, va, U1 = t1_frames()
y = (va["y_t1"] == "AI").to_numpy(int)
prior = np.bincount((tr["y_t1"] == "AI").to_numpy(int), minlength=2) / len(tr)
s2, s1 = (va["source"] == "S2").to_numpy(), (va["source"] == "S1").to_numpy()
ARMS = {"Raw": ["txt_score"], "Raw+U1": ["txt_score", *U1]}

san_rows, disc_rows, preds = [], [], {}
for s in SEEDS:
    for arm, cols in ARMS.items():
        p = fit_predict(tr, va, cols, s)
        preds[(arm, s)] = p
        row = at.config_row(y, np.column_stack([1 - p, p]), prior, s_eff_val=1.0, s_leak_val=0.5)
        san_rows.append({"seed": s, "nhanh": arm, **{k: row[k] for k in [*at.SAN_KEYS, "S_san", "S_perf", "MacroF1"]}})
        pdf = pd.DataFrame({"review_id": va["review_id"], "y_true": va["y_t1"], "p": p})
        m2 = evaluate(pdf[s2], pos_label="AI", neg_label="Nguoi")
        fpr_s1 = float(((p >= 0.5) & s1).sum() / s1.sum())  # S1 toàn Người: FPR = tỷ lệ bị đoán AI
        disc_rows.append({"seed": s, "nhanh": arm, "macro_f1_S2": float(m2["Macro-F1"]), "fpr_S1": fpr_s1})

san = pd.DataFrame(san_rows)
disc = pd.DataFrame(disc_rows)
san_tb = san.groupby("nhanh")[[*at.SAN_KEYS, "S_san", "S_perf", "MacroF1"]].mean()
disc_tb = disc.groupby("nhanh")[["macro_f1_S2", "fpr_S1"]].mean()

# Luật đọc mục 1
if (san_tb["s_ent"] < 0.01).all():
    g4 = "không phân biệt được (s_ent < 0,01 ở cả hai nhánh)"
else:
    g4 = "ĐẠT" if san_tb.loc["Raw+U1", "S_san"] >= san_tb.loc["Raw", "S_san"] else "TRƯỢT"

# Luật đọc mục 2: CI ghép cặp theo group_id trên dòng S2, seed 2026
s0 = SEEDS[0]
mk = lambda arm: pd.DataFrame({"review_id": va["review_id"], "y_true": va["y_t1"], "p": preds[(arm, s0)],  # noqa: E731
                               "group_id": va["group_id"]})[s2]
ci = bootstrap_ci(mk("Raw+U1"), mk("Raw"), pos_label="AI", n_boot=2000, seed=317, group_col="group_id")
d_s2 = disc_tb.loc["Raw+U1", "macro_f1_S2"] - disc_tb.loc["Raw", "macro_f1_S2"]
d_fpr = disc_tb.loc["Raw+U1", "fpr_S1"] - disc_tb.loc["Raw", "fpr_S1"]
if d_s2 > 0 and ci["ci_low"] > 0:
    g1 = "Ủng hộ giải thích nội dung: U1 có lợi ngay trong S2"
elif (ci["ci_low"] <= 0 or d_s2 <= 0) and d_fpr < 0:
    g1 = "Lối tắt nguồn: lợi đến từ nhận ra dòng S1"
else:
    g1 = "Không kết luận được"

san.to_csv(OUT / "san_plus_tung_seed.csv", index=False, encoding="utf-8")
disc.to_csv(OUT / "g1_phan_dinh_tung_seed.csv", index=False, encoding="utf-8")
ket = {"g4_san_plus": g4, "san_plus_tb": san_tb.round(6).to_dict(orient="index"),
       "g1_phan_dinh": g1, "delta_macro_f1_S2_tb5seed": float(d_s2),
       "ci95_delta_S2_seed2026": [float(ci["ci_low"]), float(ci["ci_high"])],
       "delta_fpr_S1_tb5seed": float(d_fpr), "phan_dinh_tb": disc_tb.round(6).to_dict(orient="index"),
       "n_val_S2": int(s2.sum()), "n_val_S1": int(s1.sum()), "seeds": SEEDS}
(OUT / "u1_san_g1_ket_qua.json").write_text(json.dumps(ket, ensure_ascii=False, indent=2), encoding="utf-8")
pd.set_option("display.width", 200)
print(san_tb.round(6).to_string()); print(disc_tb.round(6).to_string())
print(json.dumps({k: v for k, v in ket.items() if k not in ("san_plus_tb", "phan_dinh_tb")}, ensure_ascii=False, indent=2))
