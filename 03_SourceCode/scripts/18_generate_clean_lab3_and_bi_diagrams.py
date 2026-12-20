"""Generate clean, publication-ready diagrams for Lab 3 and the Final Report.

Outputs:
1. 06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png
   - Clean 7-component Delta Lakehouse + BI architecture (OpSpam/Deception + Fake Reviews, 25 DQ rules, zero internal codes)
2. 08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png
   - Clean 2-tier text-only classifier diagram using tau_1, tau_2 and Vietnamese labels (AI, Người-Giả, Người-Thật)
3. BaiTap/Lab3_DS317.R11_Nhom4/hinh_so_do_chia_du_lieu.png
   - Clean data splitting & training/validation/one-time test protocol diagram for Lab 3 Section 8
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]


FONT = "DejaVu Sans"


def _canvas(width: float, height: float, xmax: float, ymax: float, title: str):
    fig, ax = plt.subplots(figsize=(width, height), dpi=220)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    ax.text(xmax / 2, ymax - 0.25, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1B365D", family=FONT)
    return fig, ax


def _box(ax, x, y, w, h, title, body, fc, ec, title_c="#1B365D", title_h=0.62, title_sz=10.5, body_sz=9.6):
    """Khung có tiêu đề ở trên, nội dung căn giữa phần còn lại."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.4))
    ax.text(x + w / 2, y + h - title_h / 2, title, ha="center", va="center", fontsize=title_sz, fontweight="bold", color=title_c, family=FONT)
    ax.text(x + w / 2, y + (h - title_h) / 2 + 0.03, body, ha="center", va="center", fontsize=body_sz, color="#1E293B", family=FONT, linespacing=1.35)


def _arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, color="#334155", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=color, lw=1.5, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=9.4, fontweight="bold", color=color, family=FONT)


def _save(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def build_7_component_bi(out_path: Path) -> None:
    fig, ax = _canvas(9.0, 4.9, 14.0, 7.6, "KIẾN TRÚC BẢY THÀNH PHẦN DELTA LAKEHOUSE VÀ HỆ THỐNG BI KIỂM DUYỆT HAI TẦNG")

    # Hàng 1: 1, 2, 3, 4 (trái sang phải)
    _box(ax, 0.1, 4.45, 3.05, 2.2, "1. Nguồn dữ liệu", "S1a: OpSpam (1.600)\nS1b: Deception (2.836)\nS2: Fake Reviews\n(40.432)", "#EFF6FF", "#1D4ED8")
    _box(ax, 3.75, 4.45, 2.95, 2.2, "2. Thu thập lô", "Nạp tăng dần theo lô\nKhóa mã băm SHA-256\nKhông đọc lặp", "#F0FDF4", "#15803D")
    _box(ax, 7.3, 4.45, 2.95, 2.2, "3. Lưu trữ Lakehouse", "Bronze: Dữ liệu thô\nSilver: Dữ liệu sạch\nGold: Lược đồ hình sao", "#FEFCE8", "#A16207")
    _box(ax, 10.85, 4.45, 3.05, 2.2, "4. Xử lý và CLDL", "Chuẩn hóa văn bản\nKhử trùng MinHash\nCổng 25 quy tắc CLDL", "#FFF7ED", "#C2410C")
    for x in (3.21, 6.76, 10.31):
        _arrow(ax, x, 5.55, x + 0.48, 5.55)

    # Hàng 2: 5, 6, 7 (phải sang trái)
    _box(ax, 9.6, 0.2, 4.3, 3.0, "5. Làm giàu và mô hình hai tầng", "Tầng 1: DeBERTa-v3-base\n(tách AI và Người)\nTầng 2: Qwen2.5-3B và cổng\n12 đặc trưng tâm lý\nHiệu chuẩn, vùng xám ±0,05", "#F5F3FF", "#6D28D9")
    _box(ax, 4.8, 0.2, 4.2, 3.0, "6. Phục vụ và trực quan BI", "Ứng dụng Web Demo 6 trang\n(CPU và GPU)\nTruy vấn OLAP\nGiám sát độ trôi PSI, JSD, KS\nvà 6 chế độ lỗi", "#ECFEFF", "#0E7490")
    _box(ax, 0.1, 0.2, 4.1, 3.0, "7. Người dùng nghiệp vụ", "Kiểm duyệt viên:\nDuyệt hàng đợi vùng xám\nQuản trị an toàn:\nTheo dõi 5 KPI và cảnh báo\nHuấn luyện lại định kỳ", "#FEF2F2", "#B91C1C")
    _arrow(ax, 12.38, 4.39, 12.38, 3.27)
    _arrow(ax, 9.54, 1.7, 9.07, 1.7)
    _arrow(ax, 4.74, 1.7, 4.27, 1.7)

    # Vòng phản hồi từ 7 về 1
    _arrow(ax, 1.6, 3.26, 1.6, 4.38, "Nhãn hậu kiểm và tái huấn luyện", 4.35, 3.82, color="#475569", ls="--")
    _save(fig, out_path)


def build_two_tier_fx(out_path: Path) -> None:
    fig, ax = _canvas(9.0, 4.4, 13.4, 6.6, "HÀM PHÂN LOẠI PHÂN CẤP HAI TẦNG THUẦN VĂN BẢN VÀ MIỀN QUYẾT ĐỊNH")

    _box(ax, 0.1, 2.15, 2.25, 1.7, "Đầu vào x", "Văn bản đánh giá\nđã chuẩn hóa", "#EFF6FF", "#1D4ED8")
    _box(ax, 2.95, 2.0, 2.7, 2.0, "Tầng 1: g₁(x)", "p_AI trong [0, 1]\nTách AI và Người\nNgưỡng τ₁, biên δ₁", "#F5F3FF", "#6D28D9")
    _box(ax, 6.65, 4.45, 2.9, 1.4, "Chặn nội dung AI", "p_AI ≥ τ₁ + δ₁\nNhãn: AI", "#FEF2F2", "#DC2626", title_c="#B91C1C", title_h=0.5)
    _box(ax, 6.65, 2.1, 2.9, 1.8, "Tầng 2: g₂(x)", "p_Giả trong [0, 1]\nTách Giả và Thật\nNgưỡng τ₂, biên δ₂", "#ECFEFF", "#0E7490", title_h=0.56)
    _box(ax, 6.65, 0.15, 2.9, 1.4, "Hàng đợi vùng xám", "|p_AI − τ₁| < δ₁ hoặc\n|p_Giả − τ₂| < δ₂", "#FEFCE8", "#CA8A04", title_c="#A16207", title_h=0.5)
    _box(ax, 10.45, 3.5, 2.85, 1.4, "Chặn đánh giá giả", "p_Giả ≥ τ₂ + δ₂\nNhãn: Người-Giả", "#FFF7ED", "#EA580C", title_c="#C2410C", title_h=0.5)
    _box(ax, 10.45, 1.1, 2.85, 1.4, "Cho phép đăng", "p_Giả ≤ τ₂ − δ₂\nNhãn: Người-Thật", "#F0FDF4", "#16A34A", title_c="#15803D", title_h=0.5)

    _arrow(ax, 2.41, 3.0, 2.88, 3.0)
    _arrow(ax, 5.71, 3.7, 6.57, 5.0, color="#B91C1C")
    _arrow(ax, 5.71, 3.0, 6.57, 3.0, "Người", 6.14, 3.28, color="#0E7490")
    _arrow(ax, 5.71, 2.3, 6.57, 1.0, color="#A16207")
    _arrow(ax, 9.61, 3.4, 10.37, 4.1, color="#C2410C")
    _arrow(ax, 9.61, 2.6, 10.37, 1.9, color="#15803D")
    _arrow(ax, 8.1, 2.04, 8.1, 1.63, color="#A16207")
    _save(fig, out_path)


def build_data_split_protocol(out_path: Path) -> None:
    fig, ax = _canvas(9.0, 4.5, 13.4, 6.75, "SƠ ĐỒ CHIA DỮ LIỆU VÀ QUY TRÌNH HUẤN LUYỆN, THẨM ĐỊNH, KIỂM THỬ")

    _box(ax, 0.1, 3.6, 3.15, 2.35, "1. Dữ liệu sạch", "S2: 40.372 bài\nOpSpam: 1.596 bài\n(20 khách sạn)\nDeception: 2.832 bài", "#EFF6FF", "#1D4ED8")
    _box(ax, 3.95, 3.6, 4.5, 2.35, "2. Chia tập (hạt giống 317)", "OpSpam: 12/4/4 khách sạn\nS2: cụm tiền tố, 70/15/15\nDeception: giữ phần OpSpam,\nphần mở rộng chia phân tầng", "#FEFCE8", "#A16207")
    _box(ax, 9.35, 4.55, 3.95, 1.4, "Tập huấn luyện", "S2: 28.259, OpSpam: 959\nDeception: 1.701", "#F0FDF4", "#15803D", title_c="#15803D", title_h=0.5)
    _box(ax, 9.35, 2.6, 3.95, 1.4, "Tập thẩm định", "S2: 6.057, OpSpam: 319\nDeception: 566", "#ECFEFF", "#0E7490", title_c="#0E7490", title_h=0.5)
    _box(ax, 9.35, 0.15, 3.95, 1.85, "Tập kiểm thử niêm phong", "S2: 6.056, OpSpam: 318\nDeception: 565\nChỉ mở một lần", "#FEF2F2", "#DC2626", title_c="#B91C1C", title_h=0.56)
    _box(ax, 0.1, 0.15, 8.35, 2.45, "3. Huấn luyện và kiểm định chống rò rỉ", "TF-IDF, SVD, chuẩn hóa đặc trưng: Chỉ khớp trên tập huấn luyện\nSiêu tham số, hiệu chuẩn, ngưỡng: Chọn trên dự đoán ngoài phân đoạn\nSo sánh mô hình: Năm hạt giống 2026 đến 2030 và Bootstrap\nghép cặp 2.000 lượt trên tập thẩm định", "#F5F3FF", "#6D28D9")

    _arrow(ax, 3.31, 4.78, 3.88, 4.78)
    _arrow(ax, 8.51, 5.25, 9.27, 5.25)
    _arrow(ax, 8.51, 4.4, 9.27, 3.5)
    _arrow(ax, 8.51, 3.65, 9.27, 1.75, color="#B91C1C")
    _arrow(ax, 4.6, 3.54, 4.6, 2.68)
    _arrow(ax, 8.51, 0.9, 9.27, 0.9, color="#6D28D9")
    _save(fig, out_path)


def main() -> None:
    build_7_component_bi(ROOT / "06_Results" / "b2_kien_truc_bi" / "kien_truc_7_thanh_phan.png")
    build_two_tier_fx(ROOT / "08_QuanLyNhom" / "ThuyetMinh" / "hinh_ham_f_x_2_tang.png")
    build_data_split_protocol(ROOT / "BaiTap" / "Lab3_DS317.R11_Nhom4" / "hinh_so_do_chia_du_lieu.png")
    print("GENERATED_3_CLEAN_DIAGRAMS_OK")


if __name__ == "__main__":
    main()
