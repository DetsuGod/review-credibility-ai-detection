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


def _box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#1B365D", title_c="#1B365D", title_sz=10.5, body_sz=9.0):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=title_sz, fontweight="bold", color=title_c, family="DejaVu Sans")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_sz, color="#1E293B", family="DejaVu Sans")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_sz, fontweight="bold", color=title_c, family="DejaVu Sans")


def _arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, color="#334155"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=color, lw=1.5),
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 + 0.16 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=8.5, fontweight="bold", color=color, family="DejaVu Sans", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))


def build_7_component_bi(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=220)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(
        7.0,
        5.82,
        "KIẾN TRÚC BẢY THÀNH PHẦN DELTA LAKEHOUSE VÀ HỆ THỐNG BI KIỂM DUYỆT HAI TẦNG",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )

    # Row 1: 1 -> 2 -> 3 -> 4 (left to right)
    _box(ax, 0.2, 3.55, 2.9, 1.75, "1. Nguồn dữ liệu", "S1a: OpSpam v1.4 (1.600)\nS1b: Deception (2.836)\nS2: Fake Reviews (40.432)", fc="#EFF6FF", ec="#1D4ED8")
    _box(ax, 3.65, 3.55, 2.9, 1.75, "2. Thu thập lô", "Nạp tăng dần theo lô\nKhóa toàn vẹn SHA-256\nKiểm soát không đọc lặp", fc="#F0FDF4", ec="#15803D")
    _box(ax, 7.1, 3.55, 3.1, 1.75, "3. Lưu trữ Lakehouse", "Bronze: Dữ liệu thô\nSilver: Dữ liệu sạch\nGold: Lược đồ hình sao", fc="#FEFCE8", ec="#A16207")
    _box(ax, 10.75, 3.55, 3.05, 1.75, "4. Xử lý và Cổng CLDL", "Chuẩn hóa văn bản chung\nKhử trùng MinHash/LSH\nCổng 25 quy tắc CLDL", fc="#FFF7ED", ec="#C2410C")

    _arrow(ax, 3.16, 4.42, 3.59, 4.42)
    _arrow(ax, 6.61, 4.42, 7.04, 4.42)
    _arrow(ax, 10.26, 4.42, 10.69, 4.42)

    # Row 2: 7 <- 6 <- 5 (right to left, flowing down from 4)
    _box(ax, 9.65, 0.85, 4.15, 1.85, "5. Làm giàu và Mô hình AI hai tầng", "Tầng 1: DeBERTa-v3-base (AI / Người)\nTầng 2: Qwen2.5-3B + Cổng 12 đặc trưng tâm lý\nHiệu chuẩn nhiệt độ và vùng xám ±0,05", fc="#F5F3FF", ec="#6D28D9")
    _box(ax, 4.85, 0.85, 4.2, 1.85, "6. Phục vụ và Trực quan BI", "Ứng dụng Web Demo 6 trang (CPU và GPU)\nTruy vấn OLAP cộng dồn biến đếm gốc\nGiám sát độ trôi PSI, JSD, KS và 6 chế độ lỗi", fc="#ECFEFF", ec="#0E7490")
    _box(ax, 0.2, 0.85, 4.05, 1.85, "7. Người dùng nghiệp vụ", "Kiểm duyệt viên: Duyệt hàng đợi vùng xám\nQuản trị an toàn: Theo dõi 5 KPI và cảnh báo\nHuấn luyện lại định kỳ và Champion-Challenger", fc="#FEF2F2", ec="#B91C1C")

    _arrow(ax, 12.25, 3.49, 12.25, 2.76)
    _arrow(ax, 9.59, 1.77, 9.11, 1.77)
    _arrow(ax, 4.79, 1.77, 4.31, 1.77)

    # Feedback arrow from 7 back to 3/5 (monitoring & retraining)
    ax.annotate(
        "",
        xy=(2.2, 3.49),
        xytext=(2.2, 2.76),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color="#64748B", lw=1.3, ls="--"),
    )
    ax.text(2.2, 3.12, "Nhãn hậu kiểm và tái huấn luyện", ha="center", va="center", fontsize=8.5, style="italic", color="#475569", family="DejaVu Sans", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_two_tier_fx(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.2), dpi=220)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(
        6.5,
        5.25,
        "SƠ ĐỒ HÀM PHÂN LOẠI PHÂN CẤP HAI TẦNG THUẦN VĂN BẢN VÀ MIỀN QUYẾT ĐỊNH",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )

    _box(ax, 0.2, 2.15, 2.35, 1.45, "Đầu vào x", "Văn bản đánh giá\nchuẩn hóa thống nhất\n(100% thuần văn bản)", fc="#EFF6FF", ec="#1D4ED8")
    _box(ax, 3.1, 2.15, 2.6, 1.45, "Tầng 1: g₁(x)", "Ước lượng p_AI ∈ [0; 1]\nTách AI và Người\n(Ngưỡng τ₁, biên δ₁)", fc="#F5F3FF", ec="#6D28D9")
    _box(ax, 6.45, 3.75, 2.75, 1.05, "Chặn nội dung AI", "p_AI ≥ τ₁ + δ₁\nNhãn: AI", fc="#FEF2F2", ec="#DC2626", title_c="#B91C1C")
    _box(ax, 6.45, 0.55, 2.75, 1.05, "Hàng đợi vùng xám", "|p_AI − τ₁| < δ₁ hoặc\n|p_Giả − τ₂| < δ₂", fc="#FEFCE8", ec="#CA8A04", title_c="#A16207")
    _box(ax, 6.45, 2.15, 2.75, 1.25, "Tầng 2: g₂(x)", "Ước lượng p_Giả ∈ [0; 1]\nTách Người-Giả / Người-Thật\n(Ngưỡng τ₂, biên δ₂)", fc="#ECFEFF", ec="#0E7490")

    _box(ax, 9.95, 3.35, 2.8, 1.05, "Chặn đánh giá giả", "p_Giả ≥ τ₂ + δ₂\nNhãn: Người-Giả", fc="#FFF7ED", ec="#EA580C", title_c="#C2410C")
    _box(ax, 9.95, 1.65, 2.8, 1.05, "Cho phép đăng", "p_Giả ≤ τ₂ − δ₂\nNhãn: Người-Thật", fc="#F0FDF4", ec="#16A34A", title_c="#15803D")

    _arrow(ax, 2.61, 2.87, 3.04, 2.87)
    _arrow(ax, 5.76, 3.35, 6.39, 4.25, "p_AI cao", lx=5.85, ly=4.05, color="#B91C1C")
    _arrow(ax, 5.76, 2.87, 6.39, 2.80, "Người", lx=6.05, ly=3.05, color="#0E7490")
    _arrow(ax, 5.76, 2.35, 6.39, 1.15, "Vùng xám", lx=5.72, ly=1.55, color="#A16207")
    _arrow(ax, 9.26, 3.05, 9.89, 3.85, "p_Giả cao", lx=9.56, ly=3.55, color="#C2410C")
    _arrow(ax, 9.26, 2.55, 9.89, 2.18, "p_Giả thấp", lx=9.56, ly=2.25, color="#15803D")
    _arrow(ax, 7.82, 2.09, 7.82, 1.66, "", color="#A16207")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_data_split_protocol(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.0), dpi=220)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(
        6.5,
        5.05,
        "SƠ ĐỒ CHIA DỮ LIỆU KHÓA MÃ BĂM VÀ QUY TRÌNH HUẤN LUYỆN – THẨM ĐỊNH – KIỂM THỬ",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )

    _box(ax, 0.2, 2.95, 3.35, 1.55, "1. Dữ liệu sạch đã khử trùng", "S2 Fake Reviews: 40.372 bài\nS1a OpSpam v1.4: 1.596 bài (20 KS)\nS1b Deception: 2.832 bài (3 miền)", fc="#EFF6FF", ec="#1D4ED8")
    _box(ax, 4.1, 2.95, 4.05, 1.55, "2. Chia tập khóa SHA-256 (Hạt giống 317)", "OpSpam: tách trọn 12 / 4 / 4 khách sạn\nS2: gom cụm tiền tố theo tỷ lệ 70 / 15 / 15\nDeception: giữ phần OpSpam, chia phân tầng phần mở rộng", fc="#FEFCE8", ec="#A16207")

    _box(ax, 8.75, 3.65, 4.0, 1.0, "Tập huấn luyện (Train)", "S2: 28.259 | OpSpam: 959 | Deception: 1.701", fc="#F0FDF4", ec="#15803D", title_c="#15803D")
    _box(ax, 8.75, 2.25, 4.0, 1.0, "Tập thẩm định (Validation)", "S2: 6.057 | OpSpam: 319 | Deception: 566", fc="#ECFEFF", ec="#0E7490", title_c="#0E7490")
    _box(ax, 8.75, 0.65, 4.0, 1.15, "Tập kiểm thử niêm phong (Test)", "S2: 6.056 | OpSpam: 318 | Deception: 565\nChỉ mở duy nhất 1 lần sau khi chốt hệ thống", fc="#FEF2F2", ec="#DC2626", title_c="#B91C1C")

    _box(ax, 0.2, 0.65, 7.95, 1.65, "3. Quy trình khớp tham số và kiểm định chống rò rỉ", "Mọi bước biến đổi (TF-IDF, SVD, chuẩn hóa đặc trưng, tinh chỉnh siêu tham số, hiệu chuẩn nhiệt độ)\nchỉ khớp trên tập huấn luyện và dự đoán ngoài phân đoạn (OOF).\nSo sánh mô hình lặp trên 5 hạt giống (2026–2030) kết hợp Bootstrap ghép cặp 2.000 lượt trên tập thẩm định.", fc="#F5F3FF", ec="#6D28D9")

    _arrow(ax, 3.61, 3.72, 4.04, 3.72)
    _arrow(ax, 8.21, 4.10, 8.69, 4.15)
    _arrow(ax, 8.21, 3.30, 8.69, 2.75)
    _arrow(ax, 8.21, 2.95, 8.69, 1.35, "Khóa kín", lx=8.45, ly=2.12, color="#B91C1C")
    _arrow(ax, 4.15, 2.89, 4.15, 2.36)
    _arrow(ax, 8.21, 1.15, 8.69, 1.15, "", color="#6D28D9")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    build_7_component_bi(ROOT / "06_Results" / "b2_kien_truc_bi" / "kien_truc_7_thanh_phan.png")
    build_two_tier_fx(ROOT / "08_QuanLyNhom" / "ThuyetMinh" / "hinh_ham_f_x_2_tang.png")
    build_data_split_protocol(ROOT / "BaiTap" / "Lab3_DS317.R11_Nhom4" / "hinh_so_do_chia_du_lieu.png")
    print("GENERATED_3_CLEAN_DIAGRAMS_OK")


if __name__ == "__main__":
    main()
