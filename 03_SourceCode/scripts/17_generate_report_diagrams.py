"""Generate clean matplotlib diagrams and placeholder frames for the DS317 Final Report.

Outputs (all saved under 01_BaoCao/hinh/):
- so_do_usecase_demo.png: Simple UML Use Case diagram for the 6-page Streamlit Demo
- demo_trang01_du_doan_placeholder.png: Temporary frame for Page 01 UI screenshot
- demo_trang03_do_do_test_placeholder.png: Temporary frame for Page 03 UI screenshot
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "01_BaoCao" / "hinh"


def draw_actor(ax, x: float, y: float, label: str) -> None:
    """Draw a minimal UML stick-figure actor."""
    head = plt.Circle((x, y + 0.55), 0.22, fill=False, edgecolor="#1B365D", linewidth=1.8)
    ax.add_patch(head)
    ax.plot([x, x], [y + 0.33, y - 0.25], color="#1B365D", linewidth=1.8)
    ax.plot([x - 0.32, x + 0.32], [y + 0.12, y + 0.12], color="#1B365D", linewidth=1.8)
    ax.plot([x, x - 0.28], [y - 0.25, y - 0.72], color="#1B365D", linewidth=1.8)
    ax.plot([x, x + 0.28], [y - 0.25, y - 0.72], color="#1B365D", linewidth=1.8)
    ax.text(
        x,
        y - 1.05,
        label,
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )


def build_usecase_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # System boundary
    boundary = FancyBboxPatch(
        (2.8, 0.45),
        6.4,
        6.3,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor="#F8FAFC",
        edgecolor="#1B365D",
        linewidth=1.6,
    )
    ax.add_patch(boundary)
    ax.text(
        6.0,
        6.48,
        "Hệ thống Demo Kiểm duyệt Đánh giá Hai tầng",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )

    # Actors
    draw_actor(ax, 1.15, 5.1, "Chuyên viên\nkiểm duyệt")
    draw_actor(ax, 1.15, 2.0, "Quản trị viên\nvận hành")
    draw_actor(ax, 10.85, 3.6, "Chuyên gia\ndữ liệu")

    # 6 Use Cases (concise labels)
    use_cases = [
        ("UC1: Dự đoán đánh giá đơn lẻ", 6.0, 5.65),
        ("UC2: Dự đoán lô và xuất báo cáo", 6.0, 4.65),
        ("UC3: Mô phỏng ngưỡng và kiểm thử", 6.0, 3.65),
        ("UC4: Tra cứu chất lượng dữ liệu", 6.0, 2.65),
        ("UC5: So sánh đặc trưng làm giàu", 6.0, 1.65),
        ("UC6: Giám sát trôi và hệ thống", 6.0, 0.85),
    ]

    uc_w, uc_h = 4.9, 0.68
    for text, cx, cy in use_cases:
        oval = Ellipse(
            (cx, cy),
            width=uc_w,
            height=uc_h,
            facecolor="#FFFFFF",
            edgecolor="#2B6CB0",
            linewidth=1.5,
        )
        ax.add_patch(oval)
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#1A202C",
            family="DejaVu Sans",
        )

    # Left actor associations
    for cy in (5.65, 4.65, 3.65):
        ax.plot([1.55, 6.0 - uc_w / 2], [5.1, cy], color="#4A5568", linewidth=1.2)
    for cy in (2.65, 0.85):
        ax.plot([1.55, 6.0 - uc_w / 2], [2.0, cy], color="#4A5568", linewidth=1.2)

    # Right actor associations
    for cy in (3.65, 2.65, 1.65, 0.85):
        ax.plot([10.45, 6.0 + uc_w / 2], [3.6, cy], color="#4A5568", linewidth=1.2)

    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_placeholder_frame(out_path: Path, title: str, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    frame = FancyBboxPatch(
        (0.25, 0.25),
        9.5,
        4.3,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
        linewidth=1.6,
        linestyle="--",
    )
    ax.add_patch(frame)

    ax.text(
        5.0,
        2.75,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1B365D",
        family="DejaVu Sans",
    )
    ax.text(
        5.0,
        2.05,
        subtitle,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
        family="DejaVu Sans",
    )

    plt.tight_layout(pad=0.15)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_usecase_diagram(OUT_DIR / "so_do_usecase_demo.png")
    build_placeholder_frame(
        OUT_DIR / "demo_trang01_du_doan_placeholder.png",
        "KHUNG TẠM CHỜ ẢNH CHỤP GIAO DIỆN DEMO TRANG 01",
        "Màn hình dự đoán đơn lẻ hai tầng và chọn nhanh cấu hình chính thức",
    )
    build_placeholder_frame(
        OUT_DIR / "demo_trang03_do_do_test_placeholder.png",
        "KHUNG TẠM CHỜ ẢNH CHỤP GIAO DIỆN DEMO TRANG 03",
        "Màn hình đối chiếu kết quả kiểm thử chính thức và mô phỏng ngưỡng vận hành",
    )
    print("GENERATED_DIAGRAMS_OK")


if __name__ == "__main__":
    main()
