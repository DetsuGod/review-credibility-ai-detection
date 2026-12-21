"""Build formatted A4 UIT Final Project Report (DOCX + PDF) for DS317 Group 4.

Follows TaiLieu/DS317_Huong_dan_DO_AN_MON_HOC.pdf Section 4:
- A4 paper; margins: left 3.0 cm, right/top/bottom 2.0 cm
- 100% Times New Roman; body 13 pt, 1.5 line spacing, justified, 1.0 cm first-line indent
- Front matter (Roman page numbers i, ii, ...; hidden on covers):
  Main cover + Sub cover (UIT borders), Acknowledgments, Instructor comments,
  Auto TOC, List of Tables, List of Figures, Abbreviations, Team contribution table
- Main body (Arabic page numbers starting at 1):
  Auto-assembles 01_BaoCao/chuong/C1..C7 + REF_TaiLieuThamKhao.md + APP_PhuLuc.md
- Right-aligned numbered equations via `[EQ:(X.Y)] ...`, table captions above,
  figure captions below, non-splitting table rows, repeating table headers.

Usage:
    python 03_SourceCode/scripts/92_build_bao_cao_cuoi_ky_docx_pdf.py
    python 03_SourceCode/scripts/92_build_bao_cao_cuoi_ky_docx_pdf.py --out-dir <dir> --no-pdf
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "01_BaoCao"
CHAPTER_DIR = REPORT_DIR / "chuong"
DEFAULT_STEM = "DS317_Nhom4_BaoCaoDoAn"

BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
MUTED = RGBColor(0x33, 0x33, 0x33)

CHAPTER_FILES = [
    ("C1_TongQuan.md", "CHƯƠNG 1. TỔNG QUAN"),
    ("C2_CoSoLyThuyet_CongTrinhLienQuan.md", "CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG TRÌNH LIÊN QUAN"),
    ("C3_DuLieu.md", "CHƯƠNG 3. DỮ LIỆU"),
    ("C4_PhuongPhapDeXuat.md", "CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT"),
    ("C5_KetQuaThucNghiem_BanLuan.md", "CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN"),
    ("C6_UngDung_TrienKhai.md", "CHƯƠNG 6. ỨNG DỤNG VÀ TRIỂN KHAI"),
    ("C7_KetLuan_HuongPhatTrien.md", "CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN"),
]

BACK_FILES = [
    ("REF_TaiLieuThamKhao.md", "TÀI LIỆU THAM KHẢO"),
    ("APP_PhuLuc.md", "PHỤ LỤC"),
]

ABBREVIATIONS = [
    ("AI", "Artificial Intelligence (Trí tuệ nhân tạo)"),
    ("BI", "Business Intelligence (Trí tuệ doanh nghiệp)"),
    ("CLDL", "Chất lượng dữ liệu"),
    ("ECE", "Expected Calibration Error (Sai số hiệu chuẩn kỳ vọng)"),
    ("FPR", "False Positive Rate (Tỷ lệ dương tính giả / tỷ lệ tố oan)"),
    ("KPI", "Key Performance Indicator (Chỉ số đo lường hiệu quả chính)"),
    ("LLM", "Large Language Model (Mô hình ngôn ngữ lớn)"),
    ("LoRA / rsLoRA", "Low-Rank Adaptation / Rank-Stabilized LoRA"),
    ("MCC", "Matthews Correlation Coefficient (Hệ số tương quan Matthews)"),
    ("OOF", "Out-of-Fold (Dự đoán ngoài phân đoạn huấn luyện)"),
    ("PSI", "Population Stability Index (Chỉ số ổn định phân phối)"),
    ("SOTA", "State of the Art (Phương pháp tiên tiến nhất hiện nay)"),
    ("TF-IDF", "Term Frequency - Inverse Document Frequency"),
]

TEAM_TABLE = [
    ("Huỳnh Châu Kiệt", "24520899", "Nhóm trưởng; quản trị repo, làm giàu Bước 5, phân tích cơ chế, kiểm định máy sạch, tổng hợp báo cáo", "20%"),
    ("Huỳnh Văn Lên", "24520948", "Dữ liệu thô, dựng và chia tập khóa, EDA, CLDL 6 khía cạnh, gom cụm, trang Làm giàu Demo", "20%"),
    ("Trần Duy Khánh", "24520798", "Khung đánh giá & baseline, ML/DL Tầng 2, Dashboard BI, giám sát PSI, tích hợp SYS-05 vào Demo", "20%"),
    ("Vũ Đình Hải", "24520444", "Transformer/LLM Tầng 2 (DeBERTa-v3, Qwen2.5-3B rsLoRA), ghép cổng H2-M1/M2, giải thích lỗi", "20%"),
    ("Ngô Bảo Lâm", "24520931", "Kiến trúc BI 7 thành phần, mô hình Tầng 1 (DeBERTa-v3), chấm test chính thức 1 lần, Demo A1-A9", "20%"),
]


def _set_page_layout(sec) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.0)


def _set_page_border(sec, val: str = "double", sz: str = "12", color: str = "1B365D") -> None:
    sectPr = sec._sectPr
    for old in sectPr.findall(qn("w:pgBorders")):
        sectPr.remove(old)
    if val == "none":
        return
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), val)
        b.set(qn("w:sz"), sz)
        b.set(qn("w:space"), "24")
        b.set(qn("w:color"), color)
        pgBorders.append(b)
    sectPr.append(pgBorders)


def _set_page_number_format(sec, fmt: str = "decimal", start: int | None = None) -> None:
    sectPr = sec._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))
    sectPr.append(pgNumType)


def _add_xml_field(p, instr: str, font_size: float = 11.0, color=MUTED, italic: bool = False) -> None:
    r_begin = p.add_run()
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld1)

    r_instr = p.add_run()
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = f" {instr} "
    r_instr._r.append(instrText)

    r_sep = p.add_run()
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld2)

    r_val = p.add_run("1")
    r_val.font.name = "Times New Roman"
    r_val.font.size = Pt(font_size)
    r_val.font.color.rgb = color
    r_val.italic = italic

    r_end = p.add_run()
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld3)


def _set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _set_table_borders(table, border_val: str = "single", color: str = "94A3B8") -> None:
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), border_val)
        b.set(qn("w:sz"), "4" if border_val != "none" else "0")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), color)
        borders.append(b)
    tblPr.append(borders)


def _clean_text(text: str) -> str:
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace(r"\%", "%").replace("$", "")
    return text


def _add_runs(p, text: str, font_size: float = 13.0, color=BLACK, force_bold: bool = False, force_italic: bool = False,
              markdown: bool = True) -> None:
    """Thêm run vào đoạn. `_{x}` / `^{x}` là chỉ số dưới / trên; markdown=False thì không đọc `*` và backtick
    (dùng cho công thức, để dấu nhân `*` không bị hiểu là chữ nghiêng)."""
    text = _clean_text(text)
    script_pat = r"_\{[^}]*\}|\^\{[^}]*\}"
    pat = rf"(\*\*.*?\*\*|\*[^*]+?\*|`[^`]+?`|{script_pat})" if markdown else rf"({script_pat})"
    tokens = re.split(pat, text)
    for tok in tokens:
        if not tok:
            continue
        bold = force_bold
        italic = force_italic
        if re.fullmatch(script_pat, tok):
            r = p.add_run(tok[2:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
            r.bold = bold
            r.italic = italic
            if tok[0] == "_":
                r.font.subscript = True
            else:
                r.font.superscript = True
            continue
        if not markdown:
            content = tok
        elif tok.startswith("**") and tok.endswith("**"):
            content = tok[2:-2].replace("`", "")
            bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            content = tok[1:-1].replace("`", "")
            italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            content = tok[1:-1]
        else:
            content = tok.replace("`", "")
        r = p.add_run(content)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = color
        r.bold = bold
        r.italic = italic


def _add_centered_line(doc: Document, text: str, size: float = 13.0, bold: bool = False, italic: bool = False,
                       space_before: float = 0.0, space_after: float = 4.0, color=BLACK) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0.0)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color


def _render_cover(doc: Document, is_sub_cover: bool = False) -> None:
    _add_centered_line(doc, "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", size=13.0, bold=True, space_after=2)
    _add_centered_line(doc, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", size=13.5, bold=True, space_after=2)
    _add_centered_line(doc, "KHOA KHOA HỌC VÀ KỸ THUẬT THÔNG TIN", size=13.0, bold=True, space_after=14)
    _add_centered_line(doc, "------------------------------", size=12.0, space_after=36)

    _add_centered_line(doc, "BÁO CÁO ĐỒ ÁN MÔN HỌC", size=18.0, bold=True, color=NAVY, space_after=8)
    _add_centered_line(doc, "MÔN HỌC: DS317 - KHAI PHÁ DỮ LIỆU TRONG DOANH NGHIỆP", size=13.0, bold=True, space_after=30)

    _add_centered_line(doc, "PHÂN TÍCH ĐỘ TIN CẬY VÀ NHẬN DIỆN NỘI DUNG", size=15.0, bold=True, color=NAVY, space_after=4)
    _add_centered_line(doc, "TẠO SINH BẰNG AI TRONG ĐÁNH GIÁ TRỰC TUYẾN", size=15.0, bold=True, color=NAVY, space_after=10)
    _add_centered_line(doc, "Credibility Analysis and AI-Generated Content Detection in Online Reviews", size=12.0, italic=True, space_after=36)

    rows_info = [
        ("Giảng viên hướng dẫn:", "ThS. Nguyễn Thị Anh Thư"),
        ("Nhóm thực hiện:", "Nhóm 4 - Lớp DS317"),
        ("Loại đồ án:", "Nâng cao"),
    ]
    if is_sub_cover:
        rows_info.append((
            "Sinh viên thực hiện:",
            "Huỳnh Châu Kiệt - 24520899 (Nhóm trưởng)\nHuỳnh Văn Lên - 24520948\nTrần Duy Khánh - 24520798\nVũ Đình Hải - 24520444\nNgô Bảo Lâm - 24520931",
        ))
    tbl = doc.add_table(rows=len(rows_info), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl, border_val="none")
    for idx, (k, v) in enumerate(rows_info):
        c0, c1 = tbl.cell(idx, 0), tbl.cell(idx, 1)
        c0.width, c1.width = Cm(5.2), Cm(10.0)
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_after = Pt(5)
        p1.paragraph_format.space_after = Pt(5)
        p0.paragraph_format.line_spacing = 1.3
        p1.paragraph_format.line_spacing = 1.3
        _add_runs(p0, k, font_size=13.0, force_bold=True)
        _add_runs(p1, v, font_size=13.0)

    _add_centered_line(doc, "Thành phố Hồ Chí Minh, tháng 12 năm 2026", size=13.0, italic=True, space_before=60 if not is_sub_cover else 24)


def _add_front_heading(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0.0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    _add_runs(p, title, font_size=15.0, color=NAVY, force_bold=True)


def _add_simple_table(doc: Document, headers: list[str], body_rows: list[tuple[str, ...]], col_widths_cm: list[float] | None = None) -> None:
    ncols = len(headers)
    tbl = doc.add_table(rows=1 + len(body_rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, border_val="single")
    all_rows = [headers] + [list(r) for r in body_rows]
    for r_idx, row in enumerate(all_rows):
        trPr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx in range(ncols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = tbl.cell(r_idx, c_idx)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[c_idx])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.08
            if r_idx == 0:
                p.paragraph_format.keep_with_next = True
                _set_cell_bg(cell, "1B365D")
                _add_runs(p, val, font_size=10.0, color=RGBColor(0xFF, 0xFF, 0xFF), force_bold=True)
            else:
                if r_idx % 2 == 0:
                    _set_cell_bg(cell, "F8FAFC")
                _add_runs(p, val, font_size=10.0, color=BLACK)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def _add_equation(doc: Document, eq_num: str, formula: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, border_val="none")
    c0, c1 = tbl.cell(0, 0), tbl.cell(0, 1)
    c0.width, c1.width = Cm(13.8), Cm(2.2)
    p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p0.paragraph_format.space_before = Pt(4)
    p0.paragraph_format.space_after = Pt(4)
    p1.paragraph_format.space_before = Pt(4)
    p1.paragraph_format.space_after = Pt(4)
    # ` \\ ` tách công thức thành nhiều dòng trong cùng ô (ví dụ hàm phân nhánh).
    for k, part in enumerate(formula.split(r" \\ ")):
        if k:
            p0.add_run().add_break()
        _add_runs(p0, part.strip(), font_size=12.5, force_italic=True, markdown=False)
    p1.paragraph_format.first_line_indent = Cm(0.0)
    c1.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    _add_runs(p1, eq_num, font_size=12.5)


def _set_paragraph_shading(p, hex_color: str) -> None:
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pPr.append(shd)


def _compute_image_width_cm(img_path: Path, max_w: float = 13.6, max_h: float = 8.4) -> float:
    try:
        with Image.open(img_path) as im:
            w_px, h_px = im.size
        if w_px <= 0 or h_px <= 0:
            return max_w
        ratio = h_px / w_px
        w = max_w
        if w * ratio > max_h:
            w = max_h / ratio
        return max(6.5, min(max_w, w))
    except Exception:
        return max_w


def _render_markdown_body(doc: Document, md_text: str, base_dir: Path, chapter_idx: int) -> None:
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln or ln == "---":
            i += 1
            continue
        if ln == r"\pagebreak":
            doc.add_page_break()
            i += 1
            continue
        if ln.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].rstrip().startswith("```"):
                code_lines.append(lines[i].rstrip())
                i += 1
            if i < len(lines):
                i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(0.4)
            p.paragraph_format.right_indent = Cm(0.4)
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _set_paragraph_shading(p, "F1F5F9")
            r = p.add_run("\n".join(code_lines))
            r.font.name = "Consolas"
            r.font.size = Pt(9.0)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            continue
        if ln.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            parsed = []
            for tl in tlines:
                cells = [c.strip() for c in tl.strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                _add_simple_table(doc, parsed[0], [tuple(r) for r in parsed[1:]])
            continue
        m_eq = re.match(r"^\[EQ:(\([^)]+\))\]\s*(.+)$", ln)
        if m_eq:
            _add_equation(doc, m_eq.group(1), m_eq.group(2))
            i += 1
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.keep_with_next = True
            if chapter_idx != 1:
                p.paragraph_format.page_break_before = True
            _add_runs(p, ln[2:].strip(), font_size=15.0, color=NAVY, force_bold=True)
        elif ln.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_runs(p, ln[3:].strip(), font_size=14.0, color=NAVY, force_bold=True)
        elif ln.startswith("### "):
            p = doc.add_paragraph(style="Heading 3")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            _add_runs(p, ln[4:].strip(), font_size=13.0, color=BLACK, force_bold=True, force_italic=True)
        elif ln.startswith("#### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            _add_runs(p, ln[5:].strip(), font_size=13.0, color=BLACK, force_italic=True)
        elif ln.startswith("!["):
            m_img = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m_img:
                cap, rel_img = m_img.group(1), m_img.group(2)
                img_path = (base_dir / rel_img).resolve()
                if img_path.exists():
                    mh = 4.6 if "placeholder" in img_path.name else 6.0
                    w_cm = _compute_image_width_cm(img_path, max_w=12.8, max_h=mh)
                    ip = doc.add_paragraph()
                    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    ip.paragraph_format.first_line_indent = Cm(0.0)
                    ip.paragraph_format.space_before = Pt(3)
                    ip.paragraph_format.space_after = Pt(1)
                    ip.paragraph_format.keep_with_next = True
                    ip.add_run().add_picture(str(img_path), width=Cm(w_cm))
                    cp = doc.add_paragraph(style="FigureCaption")
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.first_line_indent = Cm(0.0)
                    cp.paragraph_format.space_after = Pt(4)
                    _add_runs(cp, cap, font_size=11.0, color=MUTED, force_italic=True)
                else:
                    raise FileNotFoundError(f"Missing report image: {img_path}")
        elif ln.startswith("*Bảng ") and ln.endswith("*"):
            p = doc.add_paragraph(style="TableCaption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            _add_runs(p, ln[1:-1], font_size=11.5, color=BLACK, force_italic=True)
        elif re.match(r"^\[\d+\]\s+", ln):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-1.0)
            p.paragraph_format.line_spacing = 1.35
            p.paragraph_format.space_after = Pt(4)
            _add_runs(p, ln.strip(), font_size=12.0)
        elif re.match(r"^(\s*[-*]|\s*\d+\.)\s+", ln):
            clean_ln = re.sub(r"^\s*([-*]|\d+\.)\s+", "", ln)
            m_num = re.match(r"^\s*(\d+\.)\s+", ln)
            prefix = (m_num.group(1) + " ") if m_num else "- "
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(3)
            _add_runs(p, prefix + clean_ln, font_size=13.0)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(1.0)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(2)
            _add_runs(p, ln.strip(), font_size=13.0)
        i += 1


def build_report(out_dir: Path, stem: str = DEFAULT_STEM, export_pdf: bool = True) -> tuple[Path, Path | None]:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13.0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for hname, hsz in (("Heading 1", 15.0), ("Heading 2", 14.0), ("Heading 3", 13.0)):
        st = doc.styles[hname]
        st.font.name = "Times New Roman"
        st.font.size = Pt(hsz)
        st.font.color.rgb = NAVY if hname != "Heading 3" else BLACK

    for cap_style in ("TableCaption", "FigureCaption"):
        if cap_style not in doc.styles:
            cs = doc.styles.add_style(cap_style, WD_STYLE_TYPE.PARAGRAPH)
            cs.font.name = "Times New Roman"
            cs.font.size = Pt(11.5)
            cs.font.italic = True

    # Section 1: Main Cover (double UIT border, no page number)
    sec_cover1 = doc.sections[0]
    _set_page_layout(sec_cover1)
    _set_page_border(sec_cover1, val="double", sz="12", color="1B365D")
    _render_cover(doc, is_sub_cover=False)

    # Section 2: Sub Cover (single UIT border, no page number)
    sec_cover2 = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_page_layout(sec_cover2)
    _set_page_border(sec_cover2, val="single", sz="6", color="1B365D")
    sec_cover2.header.is_linked_to_previous = False
    sec_cover2.footer.is_linked_to_previous = False
    _render_cover(doc, is_sub_cover=True)

    # Section 3: Front matter (Roman numerals i, ii, ...; no page border)
    sec_front = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_page_layout(sec_front)
    _set_page_border(sec_front, val="none")
    _set_page_number_format(sec_front, fmt="lowerRoman", start=1)
    sec_front.header.is_linked_to_previous = False
    sec_front.footer.is_linked_to_previous = False
    fp_front = sec_front.footer.paragraphs[0]
    fp_front.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_xml_field(fp_front, "PAGE", font_size=11.0, color=MUTED)

    _add_front_heading(doc, "LỜI CẢM ƠN")
    p_ack = doc.add_paragraph()
    p_ack.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_ack.paragraph_format.first_line_indent = Cm(1.0)
    p_ack.paragraph_format.line_spacing = 1.5
    _add_runs(
        p_ack,
        "Nhóm thực hiện xin gửi lời cảm ơn chân thành đến ThS. Nguyễn Thị Anh Thư đã tận tình hướng dẫn, góp ý phương pháp nghiên cứu và kỷ luật thực nghiệm trong suốt quá trình thực hiện đồ án môn học DS317 - Khai phá dữ liệu trong doanh nghiệp.",
        font_size=13.0,
    )
    doc.add_page_break()

    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
    _add_front_heading(doc, "NHẬN XÉT CỦA GIẢNG VIÊN")
    for _ in range(10):
        pl = doc.add_paragraph()
        pl.paragraph_format.first_line_indent = Cm(0.0)
        pl.paragraph_format.line_spacing = 1.8
        pl.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        _add_runs(pl, "\t", font_size=12.0, color=MUTED)
    doc.add_page_break()

    _add_front_heading(doc, "MỤC LỤC")
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Cm(0.0)
    _add_xml_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', font_size=12.0, color=BLACK)
    doc.add_page_break()

    _add_front_heading(doc, "DANH MỤC BẢNG BIỂU")
    p_lot = doc.add_paragraph()
    p_lot.paragraph_format.first_line_indent = Cm(0.0)
    _add_xml_field(p_lot, 'TOC \\h \\z \\t "TableCaption,1"', font_size=12.0, color=BLACK)
    doc.add_page_break()

    _add_front_heading(doc, "DANH MỤC HÌNH ẢNH")
    p_lof = doc.add_paragraph()
    p_lof.paragraph_format.first_line_indent = Cm(0.0)
    _add_xml_field(p_lof, 'TOC \\h \\z \\t "FigureCaption,1"', font_size=12.0, color=BLACK)
    doc.add_page_break()

    _add_front_heading(doc, "DANH MỤC TỪ VIẾT TẮT")
    _add_simple_table(doc, ["Từ viết tắt", "Diễn giải đầy đủ"], ABBREVIATIONS, col_widths_cm=[4.0, 12.0])
    doc.add_page_break()

    _add_front_heading(doc, "BẢNG PHÂN CÔNG VÀ ĐÁNH GIÁ CÔNG VIỆC NHÓM")
    _add_simple_table(doc, ["Họ và tên", "MSSV", "Nhiệm vụ chính phụ trách", "Tỷ lệ đóng góp"], TEAM_TABLE, col_widths_cm=[3.8, 2.8, 7.2, 2.2])

    # Section 4: Main Content (Arabic numerals starting at 1, header + footer)
    sec_main = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_page_layout(sec_main)
    _set_page_border(sec_main, val="none")
    _set_page_number_format(sec_main, fmt="decimal", start=1)
    sec_main.header.is_linked_to_previous = False
    sec_main.footer.is_linked_to_previous = False

    hp = sec_main.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _add_runs(hp, "DS317 - Khai phá dữ liệu trong doanh nghiệp | Nhóm 4", font_size=10.0, color=MUTED, force_italic=True)

    fp = sec_main.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_runs(fp, "Báo cáo Đồ án môn học  |  Trang ", font_size=10.5, color=MUTED)
    _add_xml_field(fp, "PAGE", font_size=10.5, color=MUTED)

    for idx, (fname, fallback_title) in enumerate(CHAPTER_FILES, start=1):
        fpath = CHAPTER_DIR / fname
        if fpath.exists():
            _render_markdown_body(doc, fpath.read_text(encoding="utf-8"), fpath.parent, idx)
        else:
            _render_markdown_body(
                doc,
                f"# {fallback_title}\n\nNội dung đang được hoàn thiện tại tệp `01_BaoCao/chuong/{fname}` theo quy cách tại `01_BaoCao/QUY_CACH_VIET_VA_GHEP_BAO_CAO.md`.\n",
                CHAPTER_DIR,
                idx,
            )

    for fname, fallback_title in BACK_FILES:
        fpath = CHAPTER_DIR / fname
        if fpath.exists():
            _render_markdown_body(doc, fpath.read_text(encoding="utf-8"), fpath.parent, 0)
        else:
            _render_markdown_body(
                doc,
                f"# {fallback_title}\n\nNội dung đang được tổng hợp tại tệp `01_BaoCao/chuong/{fname}`.\n",
                CHAPTER_DIR,
                0,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    docx_path = out_dir / f"{stem}.docx"
    doc.save(str(docx_path))
    print(f"DOCX_SAVED: {docx_path} ({docx_path.stat().st_size} bytes)")

    pdf_path: Path | None = None
    if export_pdf:
        import win32com.client
        pdf_path = out_dir / f"{stem}.pdf"
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        try:
            wdoc = word.Documents.Open(str(docx_path.resolve()))
            wdoc.Fields.Update()
            for toc in wdoc.TablesOfContents:
                toc.Update()
            wdoc.Save()
            wdoc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
            wdoc.Close(False)
        finally:
            word.Quit()
        print(f"PDF_SAVED: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    return docx_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UIT-standard DS317 Final Report DOCX & PDF.")
    parser.add_argument("--out-dir", type=Path, default=REPORT_DIR, help="Output directory")
    parser.add_argument("--stem", type=str, default=DEFAULT_STEM, help="Output filename stem")
    parser.add_argument("--no-pdf", action="store_true", help="Skip Word COM PDF export")
    args = parser.parse_args()
    build_report(args.out_dir, stem=args.stem, export_pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
