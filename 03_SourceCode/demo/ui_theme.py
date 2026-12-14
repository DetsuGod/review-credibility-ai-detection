"""Shared `ui-ux-pro-max` Design System (`DS317 Review Guard BI`) for Streamlit Demo & BI pages.

Implements Light-only Data-Dense Dashboard tokens (`Variance=4/10`, `Motion=3/10`, `Density=8/10`):
- High-contrast light surface tokens (`>= 4.5:1` contrast, `#1E40AF` Primary Navy, `#0F172A` Ink, `#F8FAFC` Canvas)
- Locked via `.streamlit/config.toml` (`[theme] base = "light"`) with `color-scheme: light`
- Fira Sans + Fira Code typography with tabular numeric alignment
- Crisp inline SVG vector icons (zero structural emojis per `ui-ux-pro-max` checklist)
- Consistent Z-pattern Altair chart styling (no dual-axis, no 3D, no multi-slice pie)
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Literal

import altair as alt
import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

DEMO_DIR = Path(__file__).resolve().parent

NAV_PAGES: tuple[tuple[str, str, str, str], ...] = (
    ("app.py", "Trang Chủ — Tổng Quan Hệ Thống", ":material/home:", "Bức tranh chung, KPI và tình trạng hệ thống"),
    ("pages/01_Du_doan.py", "01 · Dự Đoán Một Đánh Giá", ":material/search:", "Chấm 1 đánh giá và xem từ ngữ tác động"),
    ("pages/02_Lo_kiem_duyet.py", "02 · Lô Kiểm Duyệt & Hàng Đợi", ":material/checklist:", "Chấm theo lô CSV và xếp hạng ca cần duyệt"),
    ("pages/03_Do_do_test.py", "03 · Độ Đo Test & Khóa Toàn Vẹn", ":material/verified_user:", "Số liệu Test chính thức, chi phí và xác thực SHA-256"),
    ("pages/04_BI_KPI_va_CLDL.py", "04 · Bảng KPI & Chất Lượng Dữ Liệu", ":material/bar_chart:", "Chỉ số KPI, 6 khía cạnh dữ liệu sạch và EDA"),
    ("pages/05_Lam_giau_H1.py", "05 · Làm Giàu Dữ Liệu & Hướng 2", ":material/layers:", "Đối chứng làm giàu dữ liệu và bước tiến Hướng 2"),
    ("pages/06_Giam_sat.py", "06 · Giám Sát Mô Hình & Độ Trôi", ":material/monitoring:", "Theo dõi độ trôi PSI, chế độ lỗi và điểm mù"),
)

PALETTE = {
    "primary": "#1E40AF",
    "primary_dark": "#1E3A8A",
    "secondary": "#3B82F6",
    "accent": "#D97706",
    "success": "#059669",
    "success_bg": "#ECFDF5",
    "warning": "#B45309",
    "warning_bg": "#FFFBEB",
    "danger": "#DC2626",
    "danger_bg": "#FEF2F2",
    "info": "#1D4ED8",
    "info_bg": "#EFF6FF",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "muted": "#E9EEF6",
    "ink": "#0F172A",
    "muted_ink": "#475569",
    "border": "#DBEAFE",
    "grid": "#E2E8F0",
}

_SVG_PATHS: dict[str, str] = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "chart-bar": '<line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="16"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "lock": '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "sliders": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><line x1="2" x2="22" y1="12" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
}


def icon_svg(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return crisp inline SVG markup (`aria-hidden=true` for decorative icons)."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.85" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        f'style="flex-shrink:0;vertical-align:middle;">{body}</svg>'
    )


def inject_design_system() -> None:
    """Inject global Light-only CSS tokens for Data-Dense Trust & Safety BI aesthetic."""
    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

:root {{
  color-scheme: light;
  --rg-primary: {PALETTE['primary']};
  --rg-heading: {PALETTE['primary_dark']};
  --rg-secondary: {PALETTE['secondary']};
  --rg-accent: {PALETTE['accent']};
  --rg-success: {PALETTE['success']};
  --rg-warning: {PALETTE['warning']};
  --rg-danger: {PALETTE['danger']};
  --rg-bg: {PALETTE['bg']};
  --rg-surface: {PALETTE['card']};
  --rg-ink: {PALETTE['ink']};
  --rg-muted-ink: {PALETTE['muted_ink']};
  --rg-border: {PALETTE['border']};
}}

html, body, [class*="stApp"] {{
  color-scheme: light;
  font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--rg-ink);
  background-color: var(--rg-bg);
}}

[data-testid="stAppViewContainer"] > .main .block-container {{
  padding-top: 1.35rem;
  padding-bottom: 2.25rem;
  max-width: 1380px;
}}

html {{
  scroll-padding-top: 1.25rem;
}}

h1, h2, h3, .rg-mono {{
  color: var(--rg-heading);
  letter-spacing: -0.015em;
}}

code, pre, [data-testid="stMetricValue"] {{
  font-family: 'Fira Code', ui-monospace, SFMono-Regular, monospace !important;
  font-variant-numeric: tabular-nums;
}}

[data-testid="stSidebar"] {{
  background-color: var(--rg-surface);
  border-right: 1px solid var(--rg-border);
}}

[data-testid="stSidebarNav"],
[data-testid="stSidebarNavSeparator"] {{
  display: none !important;
}}

.rg-nav-section-title {{
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--rg-muted-ink);
  margin: 10px 0 6px 2px;
}}

.rg-nav-active-pill {{
  background: #EFF6FF;
  border: 1px solid #93C5FD;
  border-left: 4px solid var(--rg-primary);
  border-radius: 8px;
  padding: 7px 10px;
  margin: 2px 0;
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--rg-heading);
}}

.rg-intro-box {{
  background: #FFFFFF;
  border: 1px solid #DBEAFE;
  border-left: 4px solid #3B82F6;
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 14px;
  font-size: 0.91rem;
  line-height: 1.5;
  color: var(--rg-ink);
}}

.rg-sidebar-brand {{
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 0 10px 0;
  border-bottom: 1px solid var(--rg-border);
}}
.rg-brand-title {{
  font-weight: 700;
  color: var(--rg-heading);
  font-size: 1.02rem;
}}

/* Styled KPI Metric Cards */
[data-testid="stMetric"] {{
  background-color: var(--rg-surface);
  border: 1px solid var(--rg-border);
  border-top: 3px solid var(--rg-primary);
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  transition: box-shadow 180ms ease, border-color 180ms ease;
}}
[data-testid="stMetric"]:hover {{
  box-shadow: 0 4px 12px rgba(30, 64, 175, 0.10);
  border-color: #93C5FD;
}}
[data-testid="stMetricLabel"] p {{
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: var(--rg-muted-ink) !important;
}}
[data-testid="stMetricValue"] {{
  font-size: 1.38rem !important;
  font-weight: 700 !important;
  color: var(--rg-ink) !important;
}}
[data-testid="stMetric"],
[data-testid="stMetric"] *,
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] * {{
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: unset !important;
  word-break: normal !important;
  overflow-wrap: break-word !important;
}}
[data-testid="stMetricDelta"] {{
  display: inline-flex !important;
  align-items: flex-start !important;
  flex-wrap: nowrap !important;
  max-width: 100% !important;
  width: fit-content !important;
  height: auto !important;
  min-height: 1.5rem !important;
  line-height: 1.35 !important;
  padding: 4px 10px !important;
  border-radius: 10px !important;
}}
[data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"],
[data-testid="stMetricDelta"] p {{
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: unset !important;
  max-width: 100% !important;
}}
[data-testid="stMetricDelta"] svg {{
  flex-shrink: 0 !important;
  margin-top: 2px !important;
}}

/* Hero header & structured cards */
.rg-hero {{
  background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
  border: 1px solid var(--rg-border);
  border-left: 5px solid var(--rg-primary);
  border-radius: 12px;
  padding: 18px 22px;
  margin-bottom: 1rem;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}}
.rg-hero-title {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--rg-heading);
  margin: 0 0 4px 0;
}}
.rg-hero-sub {{
  color: var(--rg-muted-ink);
  font-size: 0.92rem;
  margin: 0;
  line-height: 1.45;
}}
.rg-section-head {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--rg-heading);
  margin: 0.8rem 0 0.5rem 0;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--rg-border);
}}
.rg-card {{
  background: var(--rg-surface);
  border: 1px solid var(--rg-border);
  border-radius: 10px;
  padding: 16px 18px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  height: 100%;
}}
.rg-card-title {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  color: var(--rg-heading);
  margin-bottom: 6px;
}}
.rg-card-desc {{
  font-size: 0.86rem;
  color: var(--rg-muted-ink);
  margin: 0 0 10px 0;
  min-height: 54px;
}}
.rg-pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid transparent;
}}
.rg-pill-success {{ color: #065F46; background: #ECFDF5; border-color: #A7F3D0; }}
.rg-pill-warn {{ color: #92400E; background: #FFFBEB; border-color: #FDE68A; }}
.rg-pill-danger {{ color: #991B1B; background: #FEF2F2; border-color: #FECACA; }}
.rg-pill-info {{ color: #1E40AF; background: #EFF6FF; border-color: #BFDBFE; }}

.rg-verdict {{
  border-radius: 12px;
  padding: 16px 20px;
  border: 1px solid;
  margin-bottom: 12px;
}}
.rg-verdict-allow {{ background: #ECFDF5; border-color: #6EE7B7; color: #064E3B; }}
.rg-verdict-queue {{ background: #FFFBEB; border-color: #FCD34D; color: #78350F; }}
.rg-verdict-block {{ background: #FEF2F2; border-color: #FCA5A5; color: #7F1D1D; }}

/* Buttons, tabs & accessible focus */
.stButton > button, .stDownloadButton > button {{
  border-radius: 8px;
  font-weight: 600;
  cursor: pointer;
  transition: all 150ms ease;
}}
button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {{
  outline: 2px solid var(--rg-primary) !important;
  outline-offset: 2px;
}}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    transition: none !important;
    animation: none !important;
  }}
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def render_page_hero(title: str, subtitle: str, icon: str = "shield", pills: list[tuple[str, str]] | None = None) -> None:
    """Render an accessible Page Hero header with optional semantic pills."""
    pills_html = ""
    if pills:
        spans = []
        for label, tone in pills:
            cls = {
                "success": "rg-pill-success",
                "warn": "rg-pill-warn",
                "danger": "rg-pill-danger",
            }.get(tone, "rg-pill-info")
            spans.append(f'<span class="rg-pill {cls}">{label}</span>')
        pills_html = f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">{"".join(spans)}</div>'

    sub_html = f'<p class="rg-hero-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="rg-hero">'
        f'<div class="rg-hero-title">{icon_svg(icon, 22, PALETTE["primary"])}<span>{title}</span></div>'
        f"{sub_html}"
        f'<div role="status" aria-atomic="true">{pills_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_header(title: str, icon: str = "chart-bar") -> None:
    """Render a bordered section title with an SVG icon."""
    st.markdown(
        f'<div class="rg-section-head">{icon_svg(icon, 17, PALETTE["primary"])}<span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def render_intro_box(what_it_shows: str, takeaway: str = "") -> None:
    """Render a concise plain-language explainer banner so anyone immediately understands the page."""
    extra = f'<div style="margin-top:6px;color:#1E3A8A;font-weight:600;">{html.escape(takeaway)}</div>' if takeaway else ""
    st.markdown(
        f'<div class="rg-intro-box">'
        f'<div><strong style="color:#1E3A8A;">Trang này hiển thị gì?</strong> {html.escape(what_it_shows)}</div>'
        f"{extra}</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(current_page: str) -> None:
    """Render uniform accented Vietnamese navigation links across the sidebar."""
    if st.session_state.get("_active_nav_page") != current_page:
        st.session_state["_active_nav_page"] = current_page
        st.session_state["a1_has_evaluated"] = False

    ctx = get_script_run_ctx()
    known_paths: set[str] = set()
    if ctx is not None and hasattr(ctx, "pages_manager"):
        try:
            known_paths = {str(Path(info.get("script_path", "")).resolve()) for info in ctx.pages_manager.get_pages().values()}
        except Exception:
            known_paths = set()

    with st.sidebar:
        st.markdown(
            f'<div class="rg-sidebar-brand">'
            f'{icon_svg("shield", 20, PALETTE["primary"])}'
            f'<span class="rg-brand-title">DS317 Review Guard</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="rg-nav-section-title">Điều Hướng Trang</div>', unsafe_allow_html=True)
        for rel_path, label, icon_name, help_txt in NAV_PAGES:
            target_abs = str((DEMO_DIR / rel_path).resolve())
            is_current = rel_path == current_page
            if is_current:
                st.markdown(f'<div class="rg-nav-active-pill">{html.escape(label)}</div>', unsafe_allow_html=True)
            elif not known_paths or target_abs in known_paths:
                try:
                    st.page_link(rel_path, label=label, icon=icon_name, help=help_txt, width="stretch")
                except Exception:
                    st.caption(f"• {label}")
            else:
                st.caption(f"• {label}")
        st.divider()


def style_altair(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply uniform crisp Light-mode typography, high-contrast axes, and gridlines to Altair charts."""
    return (
        chart.configure_view(stroke=None, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            labelColor=PALETTE["ink"],
            titleColor=PALETTE["primary_dark"],
            gridColor=PALETTE["grid"],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelFont="Fira Sans, sans-serif",
            titleFont="Fira Sans, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=PALETTE["ink"],
            titleColor=PALETTE["primary_dark"],
            labelFont="Fira Sans, sans-serif",
            titleFont="Fira Sans, sans-serif",
            orient="top",
        )
    )


def clean_task_refs(text: object) -> object:
    """Loại bỏ các mã 'Task XX' khỏi chuỗi hiển thị trên giao diện người dùng."""
    if not isinstance(text, str):
        return text
    cleaned = re.sub(r"\btask\s*\d+(?:\.\d+)?\s*[—–:-]+\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"(?:\s*(?:—|–|-|,|/|;|\b(?:của|từ|như|bên|ở|theo)\b))*\s*\btask\s*\d+(?:\.\d+)?(?:\s*[,/&]\s*\d+(?:\.\d+)?)*\s*,?\s*",
        lambda m: ", "
        if (m.group(0).rstrip().endswith(",") and not m.group(0).lstrip().startswith((",", "—", "–", "-")))
        else ("" if re.match(r"^\s*[,—–/-]", m.group(0)) else " "),
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\(\s*[,;—–/\-\s]*\)", "", cleaned)
    cleaned = re.sub(r"\(\s*[,;—–/-]*\s*", "(", cleaned)
    cleaned = re.sub(r"\s*[,;—–/-]+\s*\)", ")", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", cleaned)
    return cleaned.strip()


def clean_task_refs_df(df: pd.DataFrame) -> pd.DataFrame:
    """Trả về bản sao DataFrame đã làm sạch mọi cụm 'Task XX' ở cột chuỗi và tiêu đề cột."""
    out = df.copy()
    out.columns = [clean_task_refs(c) if isinstance(c, str) else c for c in out.columns]
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(clean_task_refs)
    return out
