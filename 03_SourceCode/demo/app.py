"""DS317 Group 4 — Executive Gateway & Shared Streamlit Application (ui-ux-pro-max, Task 42 + Task 43 v1)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from serve_service import (  # noqa: E402
    load_task47_business_value,
    verify_a5_final_test_metrics,
    verify_model_locks,
)
from src.paths import RESULTS  # noqa: E402
from src.quality.bi_metrics import compute_current_kpis  # noqa: E402
from ui_theme import (  # noqa: E402
    PALETTE,
    clean_task_refs_df,
    icon_svg,
    inject_design_system,
    render_intro_box,
    render_page_hero,
    render_section_header,
    render_sidebar_navigation,
)

st.set_page_config(
    page_title="Trang Chủ — Tổng Quan Hệ Thống | DS317 Review Guard",
    layout="wide",
)
inject_design_system()
render_sidebar_navigation("app.py")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_locks() -> list[dict]:
    return verify_model_locks()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_a5_summary() -> dict:
    return verify_a5_final_test_metrics()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_roi() -> dict:
    return load_task47_business_value()


locks = _cached_locks()
local_locks = [r for r in locks if r["scope"] == "local_ready"]
local_ok = sum(1 for r in local_locks if r["sha_verified"])
all_disk_ok = sum(1 for r in locks if r["exists"] and r["sha_verified"])
a5_info = _cached_a5_summary()
a5_verified = a5_info.get("status") == "VERIFIED"
sys05_test = (
    a5_info.get("doc", {}).get("full_pipeline_3class_v1_opspam_test", {}).get("SYS-05")
    if a5_verified
    else None
)
roi_info = _cached_roi()

# --------------------------------------------------------------------------- Sidebar: Trust Signals
with st.sidebar:
    st.caption("Trạng thái vận hành hệ thống")
    st.markdown(
        f'<span class="rg-pill rg-pill-success" role="status" aria-atomic="true">{icon_svg("lock", 13, PALETTE["success"])} '
        f"Mô hình chuẩn xác thực: {all_disk_ok} tệp trên máy</span>",
        unsafe_allow_html=True,
    )
    if a5_verified and sys05_test:
        st.markdown(
            f'<div style="margin-top:8px;"><span class="rg-pill rg-pill-success">'
            f'{icon_svg("check-circle", 13, PALETTE["success"])} '
            f"Test chính thức: F1 {sys05_test['Macro_F1']:.4f} · Tố oan {sys05_test['FPR_to_oan']*100:.2f}%</span></div>",
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------- Hero Banner
hero_pills = [
    ("Dữ liệu thuần văn bản chống rò rỉ", "info"),
    (
        f"Kiểm định toàn vẹn mô hình trên máy: {local_ok}/{len(local_locks)} bộ cục bộ · {all_disk_ok} tổng số",
        "success" if local_ok == len(local_locks) else "warn",
    ),
    (
        f"Hệ thống chính thức trên Test: Macro-F1 {sys05_test['Macro_F1']:.4f} · Tố oan {sys05_test['FPR_to_oan']*100:.2f}%"
        if (a5_verified and sys05_test)
        else "Khóa an toàn tập Test",
        "success" if a5_verified else "warn",
    ),
]
render_page_hero(
    title="Hệ Thống Kiểm Duyệt Đánh Giá Giả 2 Tầng & Giám Sát Chất Lượng Dữ Liệu",
    subtitle=(
        "Bảng điều hành tổng hợp giúp lọc nội dung do AI tạo (Tầng 1) và đánh giá giả mạo từ người viết thuê (Tầng 2), "
        "đồng bộ kết quả chấm tập Test chính thức, kiểm soát tỷ lệ tố oan khách thật dưới 10% và theo dõi sức khỏe dữ liệu."
    ),
    icon="shield",
    pills=hero_pills,
)

roi_takeaway = ""
if roi_info.get("available"):
    roi_takeaway = (
        "Hiệu quả kinh tế quy đổi trên 10.000 đánh giá (giả sử 10% là bài xấu; 1 điểm chi phí = công duyệt tay 1 bài, bỏ lọt phạt 10 điểm, tố oan phạt 20 điểm): "
        "hệ thống chính thức chỉ tốn 9.529,5 điểm — tiết kiệm 88,8% so với bộ quy tắc lọc cũ (85.259,4 điểm do tố oan quá nhiều) "
        "và rẻ hơn cả việc không kiểm duyệt gì (10.000 điểm thiệt hại do bỏ lọt toàn bộ bài xấu)."
    )
render_intro_box(
    what_it_shows=(
        "Trang chủ tóm tắt 5 chỉ số đánh giá hiệu quả quan trọng nhất, cung cấp lối tắt đến 6 màn hình nghiệp vụ "
        "và kiểm tra xem các mô hình trên máy tính đã sẵn sàng chạy trực tiếp hay chưa."
    ),
    takeaway=roi_takeaway,
)

# --------------------------------------------------------------------------- Top KPI Strip (5 cards)
render_section_header("Năm Chỉ Số Hiệu Quả Trọng Tâm (Hiện Tại So Với Mục Tiêu Đề Ra)", icon="chart-bar")
kpis = compute_current_kpis(benchmark="v1_opspam")
cols = st.columns(5)
for col, k in zip(cols, kpis):
    with col:
        badge = "Đạt" if k.status == "Dat" else ("Cảnh báo" if k.status == "Canh bao" else "Chưa đạt")
        st.metric(
            label=f"{k.kpi_id}: {k.title}",
            value=k.current_display,
            delta=f"{k.delta_display} · {badge}",
            delta_color="normal" if k.status == "Dat" else "inverse",
        )
        st.caption(f"Mục tiêu: {k.target_display} — {k.context_note}")

# --------------------------------------------------------------------------- Architecture & Page Directory Grid
render_section_header("Các Chức Năng Chính Của Hệ Thống", icon="layers")

workspace_pages = [
    (
        "pages/01_Du_doan.py",
        "01 · Dự Đoán Một Đánh Giá",
        "search",
        "Nhập hoặc chọn 1 đoạn đánh giá để xem hệ thống phân loại AI/Người/Giả như thế nào, kèm từ ngữ và dấu hiệu tác động.",
        "Sẵn sàng chạy trực tiếp",
        "success",
    ),
    (
        "pages/02_Lo_kiem_duyet.py",
        "02 · Lô Kiểm Duyệt & Hàng Đợi",
        "sliders",
        "Chấm điểm hàng loạt từ tệp CSV hoặc dữ liệu mẫu, tự động tách các ca phân vân vào hàng đợi để nhân viên duyệt lại.",
        "Sẵn sàng · Xuất CSV",
        "success",
    ),
    (
        "pages/03_Do_do_test.py",
        "03 · Độ Đo Test & Khóa Toàn Vẹn",
        "lock",
        "Xem kết quả chấm tập Test chính thức 1 lần duy nhất, kiểm tra toàn vẹn tệp, mô phỏng ngưỡng và quy đổi chi phí ROI.",
        "Đã xác thực 100% · Có ROI" if a5_verified else "Khóa an toàn trước T6",
        "success" if a5_verified else "info",
    ),
    (
        "pages/04_BI_KPI_va_CLDL.py",
        "04 · Bảng KPI & Chất Lượng Dữ Liệu",
        "chart-bar",
        "Theo dõi 5 KPI, mức cải thiện 6 khía cạnh dữ liệu sạch, phân tích theo 5 chiều cắt và khám phá đặc trưng dữ liệu gốc.",
        "Sẵn sàng · Kèm EDA & CLDL",
        "success",
    ),
    (
        "pages/05_Lam_giau_H1.py",
        "05 · Làm Giàu Dữ Liệu & Hướng 2",
        "database",
        "Kiểm chứng hiệu quả 4 ngữ cảnh làm giàu dữ liệu bảng, 4 cổng kiểm định và lý do chuyển sang ghép sâu Hướng 2.",
        "Đầy đủ đối chứng & Từng bài",
        "success",
    ),
    (
        "pages/06_Giam_sat.py",
        "06 · Giám Sát Mô Hình & Độ Trôi",
        "activity",
        "Đo độ lệch phân phối dữ liệu mới (PSI), cảnh báo 6 kịch bản lỗi, chính sách huấn luyện lại và phân tích điểm mù mô hình.",
        "Sẵn sàng · Kèm Phân tích lỗi",
        "success",
    ),
]

for row_start in (0, 3):
    row_cols = st.columns(3)
    for col, (target_page, title, icon_name, desc, status_text, tone) in zip(
        row_cols, workspace_pages[row_start : row_start + 3]
    ):
        with col:
            pill_cls = f"rg-pill-{tone}"
            st.markdown(
                f'<div class="rg-card">'
                f'<div class="rg-card-title">'
                f'{icon_svg(icon_name, 18, PALETTE["primary"])}<span>{title}</span></div>'
                f'<p class="rg-card-desc">'
                f"{desc}</p>"
                f'<span class="rg-pill {pill_cls}">{status_text}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.page_link(target_page, label=f"Mở: {title}")

# --------------------------------------------------------------------------- Checkpoint Integrity Table & Diagrams
render_section_header("Tình Trạng Kiểm Định Toàn Vẹn Các Mô Hình (SHA-256 & Seed)", icon="check-circle")
st.caption(
    "Trang 01 và 02 nạp trực tiếp các checkpoint cục bộ trên máy tính (.joblib và DeBERTa-v3 .pt, Seed 317) và kiểm tra SHA-256 trước khi suy luận. "
    "Các trang báo cáo nghiên cứu (03–06) tái tính từ kết quả đã khóa của hệ thống chính thức SYS-05 "
    "(Tầng 1: DeBERTa-v3 CE Seed 2026 đại diện cụm 5 seed 2026–2030; Tầng 2: Qwen2.5-3B Hướng 2 M2 tổ hợp 5 seed 2026–2030)."
)
lock_df = pd.DataFrame(locks)[["component", "seed", "path_rel", "exists", "expected_sha256", "actual_sha256", "status"]].rename(
    columns={
        "component": "Mô hình / Thành phần",
        "seed": "Seed",
        "path_rel": "Đường dẫn trong thư mục",
        "exists": "Có trên máy",
        "expected_sha256": "Mã khóa SHA-256",
        "actual_sha256": "Mã đo thực tế",
        "status": "Trạng thái",
    }
)
st.dataframe(clean_task_refs_df(lock_df), width="stretch", hide_index=True)

arch_img = RESULTS / "b2_kien_truc_bi" / "kien_truc_7_thanh_phan.png"
with st.expander("Sơ Đồ Kiến Trúc Tổng Thể Hệ Thống & Kịch Bản Trình Chiếu Nhanh", expanded=False):
    if arch_img.exists():
        st.image(str(arch_img), caption="Kiến trúc 7 thành phần kết nối Kiểm duyệt 2 Tầng với Kho dữ liệu & Giám sát BI", width="stretch")
    a1_a9_rows = [
        {"Tiêu chí": "A1 · Nhập liệu linh hoạt", "Mô tả dễ hiểu": "Nhập 1 đánh giá đơn lẻ hoặc tải lên cả tệp CSV theo lô", "Trang": "Trang 01 & 02", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A2 · Tiền xử lý đồng nhất", "Mô tả dễ hiểu": "Quy trình làm sạch văn bản khi dự đoán giống hệt lúc huấn luyện (500 dòng kiểm thử)", "Trang": "Tự động ngầm", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A3 · Nạp mô hình có khóa kiểm định", "Mô tả dễ hiểu": "Tự động kiểm tra mã toàn vẹn SHA-256 trước khi sử dụng mô hình", "Trang": "Trang Chủ, 01, 02", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A4 · Giải thích kết quả trực quan", "Mô tả dễ hiểu": "Hiển thị nhãn, xác suất AI/Giả, hành động đề xuất và biểu đồ từ khóa tác động", "Trang": "Trang 01", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A5 · Xác thực kết quả Test 100%", "Mô tả dễ hiểu": "Tái tính trực tiếp từ 11 tệp dự đoán Test, khớp tuyệt đối số liệu chốt", "Trang": "Trang 03", "Trạng thái": "Đạt (54/54)" if a5_verified else "Chờ mở khóa"},
        {"Tiêu chí": "A6 · Hàng đợi kiểm duyệt vùng xám", "Mô tả dễ hiểu": "Tự động lọc các ca lưỡng lự vào hàng đợi kèm lý do ưu tiên cho người duyệt", "Trang": "Trang 02", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A7 · Bảng KPI & Chất lượng dữ liệu", "Mô tả dễ hiểu": "Đo 6 khía cạnh dữ liệu sạch trước/sau 4 bước cải thiện và chỉ số độ trôi PSI", "Trang": "Trang 04", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A8 · Tương tác & Giá trị kinh tế", "Mô tả dễ hiểu": "Thanh trượt chỉnh ngưỡng, xuất báo cáo CSV, phân tích làm giàu H1/H2, giám sát & ROI", "Trang": "Trang 01–06", "Trạng thái": "Đạt"},
        {"Tiêu chí": "A9 · Tốc độ phản hồi mượt mà", "Mô tả dễ hiểu": "Tối ưu bộ nhớ đệm giúp chạy trọn lượt trình diễn dưới 3 phút", "Trang": "Toàn hệ thống", "Trạng thái": "Đạt"},
    ]
    st.dataframe(pd.DataFrame(a1_a9_rows), width="stretch", hide_index=True)
