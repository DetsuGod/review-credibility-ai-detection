"""Đọc số liệu cho trang 05 Làm giàu (task 53). Chỉ đọc file kết quả đã commit; không gõ tay số.

Nguồn:
- Bước 5: gói bàn giao task 54 (`06_Results/b5_phan_tich_lam_giau/ban_giao_demo_task54/`).
- Hướng 1: thử nhanh task 31 bản v1 (`06_Results/h1_nang_cao/thu_nhanh/v1_*`). Không dùng `h0_h3/`
  (dữ liệu S1 cũ, không trộn với v1).
- Tương tác: dự đoán từng review val do `scripts/16_task53_tuong_tac_lam_giau_v1.py` tính trước.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "06_Results"
B5_DIR = RESULTS / "b5_phan_tich_lam_giau"
HANDOFF_DIR = B5_DIR / "ban_giao_demo_task54"
DEMO53_DIR = B5_DIR / "demo_task53"
THU_NHANH_DIR = RESULTS / "h1_nang_cao" / "thu_nhanh"
SO_LIEU_CHOT = RESULTS / "so_lieu_chot.json"

IMAGES = {
    "clusters": B5_DIR / "raw_vs_enriched" / "t37_v1_clusters_head_to_head.png",
    "h1_mechanism": RESULTS / "h1_nang_cao" / "phan_tich_vi_sao" / "t49_mechanism_analysis.png",
    "h2_gate": RESULTS / "h1_nang_cao" / "phan_tich_vi_sao" / "t49_huong2_gate_and_slices.png",
}

SCOPE_LABELS = {
    "T1_S2_v1_opspam": "Tầng 1 · S2 (AI/Người)",
    "T2_v1_opspam": "Tầng 2 · OpSpam (Giả/Thật)",
    "T2_v1_deception": "Tầng 2 · Deception (Giả/Thật)",
}
CONTEXT_LABELS = {
    "D0_Raw": "D0 Raw",
    "D1_E_Nhom": "D1 +E_Nhóm",
    "D2_E_HQ": "D2 +E_HQ",
    "D3_E_Nhom_E_HQ": "D3 +E_Nhóm +E_HQ",
}
LABEL_VI = {"AI": "AI", "Nguoi": "Người", "Gia": "Giả", "That": "Thật"}

FEATURE_INFO = {
    "km_dist": ("E_Nhóm", "Khoảng cách tới tâm cụm KMeans"),
    "gmm_maxprob": ("E_Nhóm", "Xác suất thuộc cụm GMM gần nhất"),
    "if_score": ("E_Nhóm", "Điểm ngoại lai Isolation Forest"),
    "lof_score": ("E_Nhóm", "Điểm ngoại lai LOF"),
    "len_log": ("E_Nhóm", "log độ dài review"),
    "iqr_len_flag": ("E_Nhóm", "Cờ độ dài ngoại lai (IQR)"),
    "pol_prob_oof": ("E_HQ", "Xác suất cực tính dương (OOF)"),
    "pol_conf_oof": ("E_HQ", "Độ tự tin cực tính (OOF)"),
    "pol_entropy_oof": ("E_HQ", "Entropy cực tính (OOF)"),
}


# --------------------------------------------------------------------------- Bước 5
def load_handoff_text() -> str:
    """Trả về khối trích dẫn ở mục 1 của DIEN_GIAI_BUOC5_CHO_DEMO.md (đoạn Kiệt viết để dán thẳng)."""
    md = (HANDOFF_DIR / "DIEN_GIAI_BUOC5_CHO_DEMO.md").read_text(encoding="utf-8")
    sec = md.split("## 1.", 1)[1].split("\n## ", 1)[0]
    lines = [ln[1:].lstrip() if ln.startswith(">") else None for ln in sec.splitlines()]
    return "\n".join(ln for ln in lines if ln is not None).strip()


def load_per_tier() -> pd.DataFrame:
    df = pd.read_csv(HANDOFF_DIR / "b5_demo_per_tier_d0_d3.csv")
    df["scope_label"] = df["scope"].map(SCOPE_LABELS).fillna(df["scope"])
    df["context_label"] = df["context"].map(CONTEXT_LABELS).fillna(df["context"])
    return df


def load_clusters() -> pd.DataFrame:
    df = pd.read_csv(HANDOFF_DIR / "b5_demo_2tier_clusters_c0_c5.csv")
    df["context_label"] = df["context"].map(CONTEXT_LABELS).fillna(df["context"])
    return df


def load_h1_vs_h2() -> pd.DataFrame:
    return pd.read_csv(HANDOFF_DIR / "b5_demo_h1_vs_h2_summary.csv")


# --------------------------------------------------------------------------- Hướng 1 (task 31 v1)
_CI_RE = re.compile(r"\[\s*([+-]?\d*\.?\d+)\s*;\s*([+-]?\d*\.?\d+)\s*\]")


def _parse_ci(s: object) -> tuple[float, float]:
    m = _CI_RE.search(str(s))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def load_gate_table() -> pd.DataFrame:
    """Bảng trạng thái 4 cổng của từng ứng viên (task 31 v1, OpSpam + Deception).

    G3 ở đây là thử nhanh 1 seed (317); kết luận chính thức thuộc task 36 / PRE_REGISTRATION §4.1.
    """
    frames = []
    for v in ("v1_opspam", "v1_deception"):
        p = THU_NHANH_DIR / v / "bang_thu_nhanh.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    ci = df["ci95"].map(_parse_ci)
    df["ci_low"] = [c[0] for c in ci]
    df["ci_high"] = [c[1] for c in ci]

    g1_block = df["g1"].astype(str).str.startswith("CHẶN")
    g2_fail = df["g2"].astype(str).str.startswith("TRƯỢT")
    g4_fail = df["g4_psi_lon_nhat"].fillna(0) >= 0.10
    g3_fail = ~(df["ci_low"] > 0)
    ctrl_fail = ~df["e_hon_doi_chung"].astype(bool)

    def _verdict(i: int) -> str:
        fails = [n for n, f in (("G1", g1_block[i]), ("G2", g2_fail[i]), ("G3", g3_fail[i]),
                                ("G4", g4_fail[i]), ("đối chứng", ctrl_fail[i])) if f]
        return "Qua thử nhanh 1 seed" if not fails else "Trượt " + ", ".join(fails)

    df["ket_luan_thu_nhanh"] = [_verdict(i) for i in range(len(df))]
    df["g4"] = np.where(df["g4_psi_lon_nhat"].isna(), "không áp dụng (dọc)",
                        np.where(g4_fail, "TRƯỢT (PSI ≥ 0,10)", "ĐẠT (PSI < 0,10)"))
    return df


def load_g3_contrasts() -> pd.DataFrame:
    """Δ Macro-F1 so với Raw (kèm CI95) của ứng viên và bản đối chứng, thử nhanh seed 317."""
    frames = []
    for v in ("v1_opspam", "v1_deception"):
        p = THU_NHANH_DIR / v / "g3_thu_nhanh_seed317.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["context"] != "Raw"].copy()
    df["loai"] = np.where(df["context"].str.contains("đối chứng"), "Đối chứng", "Ứng viên")
    return df


def load_t49_ablation() -> pd.DataFrame:
    """Ablation E_Nhóm Tầng 1 của task 49 (HistGBDT SVD128): chỉ cột cụm/ngoại lai so với chỉ cột độ dài."""
    df = pd.read_csv(RESULTS / "h1_nang_cao" / "phan_tich_vi_sao" / "t49_ablation_e_nhom_t1.csv")
    return df[df["model"] == "M2_HistGBDT_SVD"].set_index("variant")


# --------------------------------------------------------------------------- Tương tác
def load_review_predictions() -> pd.DataFrame | None:
    p = DEMO53_DIR / "t53_du_doan_tung_review_val.parquet"
    return pd.read_parquet(p) if p.exists() else None


def load_review_meta() -> dict:
    p = DEMO53_DIR / "t53_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def feature_rows(row: pd.Series) -> pd.DataFrame:
    """Đặc trưng làm giàu của 1 review: giá trị và phân vị so với train cùng phạm vi."""
    out = []
    for col, (group, desc) in FEATURE_INFO.items():
        if col in row.index and pd.notna(row[col]):
            out.append({"Nhóm": group, "Cột": col, "Ý nghĩa": desc,
                        "Giá trị": float(row[col]), "Phân vị so với train": float(row[f"pct_{col}"])})
    return pd.DataFrame(out)


def change_type(row: pd.Series) -> str:
    if not row["doi_du_doan"]:
        return "Không đổi"
    return "Sửa đúng" if row["dung_lam_giau"] else "Làm sai"


# --------------------------------------------------------------------------- Số liệu chốt
def load_so_lieu_chot() -> dict | None:
    """`06_Results/so_lieu_chot.json` do task 51 tạo sau khi mở test 1 lần; chưa có thì trả None."""
    if not SO_LIEU_CHOT.exists():
        return None
    return json.loads(SO_LIEU_CHOT.read_text(encoding="utf-8"))
