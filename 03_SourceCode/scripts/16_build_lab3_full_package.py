"""Build all Lab 3 deliverables for DS317.R11 Nhom 4 (ThuyetMinh, Slides, PhanCong, ZIP)."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt as PptPt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "BaiTap" / "Lab3_DS317.R11_Nhom4"
PREFIX = "Lab3_DS317.R11_Nhom4"

BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
MUTED = RGBColor(0x33, 0x33, 0x33)


def _set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 36, bottom: int = 36, left: int = 58, right: int = 58) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "CBD5E1")
        borders.append(b)
    tblPr.append(borders)


def _add_field(run, field_name: str) -> None:
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = field_name
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_runs(p, text: str, font_size: float = 11.0, base_color=BLACK) -> None:
    tokens = re.split(r"(\*\*.*?\*\*|\*[^*]+?\*|`[^`]+?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2].replace("`", ""))
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1].replace("`", ""))
            r.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
        else:
            r = p.add_run(tok.replace("`", ""))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = base_color


def _choose_widths(header: list[str], ncols: int) -> tuple[list[float], float]:
    h0 = " ".join(header)
    if ncols == 2 and "Mục" in h0:
        return [4.1, 13.1], 9.5
    if ncols == 2:
        return [3.2, 14.0], 9.0
    if ncols == 5 and "Công trình" in h0:
        return [2.7, 3.2, 3.8, 3.5, 4.0], 8.5
    if ncols == 5 and "Ý tưởng cốt lõi" in h0:
        return [2.8, 3.6, 3.6, 3.4, 3.8], 8.5
    if ncols == 5 and "Độ đo kỹ thuật" in h0:
        return [1.4, 3.3, 4.3, 4.2, 4.0], 8.5
    if ncols == 5 and "Tuần" in h0:
        return [1.5, 6.2, 2.7, 3.6, 3.2], 8.5
    if ncols == 4 and "Thành viên" in h0:
        return [3.3, 6.2, 5.7, 2.0], 8.5
    if ncols == 4 and "Rủi ro" in h0:
        return [4.2, 2.0, 2.0, 9.0], 8.8
    if ncols == 4 and "Tiêu chí" in h0:
        return [2.2, 7.6, 2.0, 5.4], 8.8
    if ncols == 3 and "Nhóm kiểm tra" in h0:
        return [3.2, 7.0, 7.0], 8.8
    if ncols == 6 and "Thuộc tính" in h0:
        return [2.6, 2.4, 4.4, 4.6, 1.7, 1.5], 8.0
    return [17.2 / ncols] * ncols, 8.8


def _add_md_table(doc: Document, lines: list[str], followed_by_caption: bool = False) -> None:
    rows, aligns = [], []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows.append(cells)
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    widths, fsize = _choose_widths(rows[0], ncols)
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)
    for r_idx, row in enumerate(rows):
        trPr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx in range(ncols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = tbl.cell(r_idx, c_idx)
            cell.width = Cm(widths[c_idx])
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            col_align = aligns[c_idx] if c_idx < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 and col_align == WD_ALIGN_PARAGRAPH.CENTER else col_align
            p.paragraph_format.space_before = Pt(1.0)
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.line_spacing = 1.10
            if r_idx == 0:
                p.paragraph_format.keep_with_next = True
                _set_cell_bg(cell, "1B365D")
                _add_runs(p, f"**{val}**", font_size=fsize, base_color=RGBColor(0xFF, 0xFF, 0xFF))
            else:
                if r_idx % 2 == 0:
                    _set_cell_bg(cell, "F8FAFC")
                sublines = [s.strip() for s in val.split("<br>")]
                for s_idx, sub in enumerate(sublines):
                    sp_p = p if s_idx == 0 else cell.add_paragraph()
                    sp_p.alignment = col_align
                    sp_p.paragraph_format.space_before = Pt(1.0 if s_idx == 0 else 0)
                    sp_p.paragraph_format.space_after = Pt(1.0 if s_idx == len(sublines) - 1 else 0.5)
                    sp_p.paragraph_format.line_spacing = 1.10
                    if followed_by_caption and r_idx == len(rows) - 1:
                        sp_p.paragraph_format.keep_with_next = True
                    _add_runs(sp_p, sub, font_size=fsize, base_color=BLACK)
    if not followed_by_caption:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(2)


def build_thuyet_minh_docx() -> Path:
    md_path = OUT / f"{PREFIX}_ThuyetMinh.md"
    docx_path = OUT / f"{PREFIX}_ThuyetMinh.docx"
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.7)
        sec.bottom_margin = Cm(1.7)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(1.8)
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("DS317.R11 - Khai phá dữ liệu trong doanh nghiệp")
        hr.italic = True; hr.font.name = "Times New Roman"; hr.font.size = Pt(9.0); hr.font.color.rgb = MUTED
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for txt_part in ("Lab 3: Thuyết minh đề tài - Nhóm 4  |  Trang ",):
            r = fp.add_run(txt_part); r.font.name = "Times New Roman"; r.font.size = Pt(9.0); r.font.color.rgb = MUTED
        rp = fp.add_run(); rp.font.name = "Times New Roman"; rp.font.size = Pt(9.0); rp.font.color.rgb = MUTED; _add_field(rp, "PAGE")
        rs = fp.add_run("/"); rs.font.name = "Times New Roman"; rs.font.size = Pt(9.0); rs.font.color.rgb = MUTED
        rt = fp.add_run(); rt.font.name = "Times New Roman"; rt.font.size = Pt(9.0); rt.font.color.rgb = MUTED; _add_field(rt, "NUMPAGES")

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_after = Pt(2.0)

    lines = md_path.read_text(encoding="utf-8-sig").splitlines()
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
        if ln.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            has_cap = j < len(lines) and lines[j].strip().startswith("*Bảng ") and lines[j].strip().endswith("*")
            _add_md_table(doc, tlines, followed_by_caption=has_cap)
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(6)
            r = p.add_run(ln[2:].strip()); r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(14.0); r.font.color.rgb = NAVY
        elif ln.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
            r = p.add_run(ln[3:].strip()); r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(12.0); r.font.color.rgb = NAVY
        elif ln.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(1.5); p.paragraph_format.keep_with_next = True
            r = p.add_run(ln[4:].strip()); r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(11.0); r.font.color.rgb = BLACK
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m:
                cap, rel = m.group(1), m.group(2)
                img_p = (md_path.parent / rel).resolve()
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(2); ip.paragraph_format.space_after = Pt(1); ip.paragraph_format.keep_with_next = True
                w_cm = 17.0 if "PL." in cap else (14.0 if "Hình 4." in cap else 9.2)
                ip.add_run().add_picture(str(img_p), width=Cm(w_cm))
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(3)
                rc = cp.add_run(cap); rc.italic = True; rc.font.name = "Times New Roman"; rc.font.size = Pt(9.2); rc.font.color.rgb = MUTED
        elif ln.startswith("*Bảng ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(5)
            _add_runs(p, ln, font_size=9.5, base_color=MUTED)
        elif ln.startswith("- "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.3); p.paragraph_format.space_after = Pt(2)
            _add_runs(p, "• " + ln[2:].strip(), font_size=10.5)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(0.6) if not ln.startswith("[") else Cm(0)
            p.paragraph_format.space_after = Pt(2.5)
            _add_runs(p, ln.strip(), font_size=10.5 if not ln.startswith("[") else 9.5)
        i += 1
    doc.save(str(docx_path))
    print(f"SAVED: {docx_path.name} ({docx_path.stat().st_size:,} B)")
    return docx_path


def build_phan_cong_docx() -> Path:
    docx_path = OUT / f"{PREFIX}_PhanCong.docx"
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(2.0); sec.left_margin = Cm(2.2); sec.right_margin = Cm(2.0)
        hp = sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("DS317.R11 - Khai phá dữ liệu trong doanh nghiệp")
        hr.italic = True; hr.font.name = "Times New Roman"; hr.font.size = Pt(9.5); hr.font.color.rgb = MUTED
        fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Lab 3: Bảng phân công và tự đánh giá nhóm - Nhóm 4")
        fr.font.name = "Times New Roman"; fr.font.size = Pt(9.5); fr.font.color.rgb = MUTED

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(6)
    r = p.add_run("BẢNG PHÂN CÔNG NHIỆM VỤ VÀ TỰ ĐÁNH GIÁ CỦA NHÓM")
    r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(14.5); r.font.color.rgb = NAVY

    info = [
        "| Mục | Nội dung |",
        "|:---|:---|",
        "| Học phần và lớp | DS317.R11 - Khai phá dữ liệu trong doanh nghiệp |",
        "| Đề tài | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |",
        "| Nhóm thực hiện | Nhóm 4 (5 thành viên) |",
        "| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn, SĐT: 0934727105) |",
        "| Giảng viên hướng dẫn | ThS. Nguyễn Thị Anh Thư |",
    ]
    _add_md_table(doc, info)

    h1 = doc.add_paragraph(); h1.paragraph_format.space_before = Pt(8); h1.paragraph_format.space_after = Pt(4)
    r1 = h1.add_run("1. Phân công nhiệm vụ và tự đánh giá mức độ hoàn thành")
    r1.bold = True; r1.font.name = "Times New Roman"; r1.font.size = Pt(12.5); r1.font.color.rgb = NAVY

    t_pc = [
        "| Thành viên | Nhiệm vụ chính | Sản phẩm phụ trách | Tỷ lệ đóng góp |",
        "|:---|:---|:---|:---:|",
        "| Huỳnh Châu Kiệt<br>24520899 (Nhóm trưởng) | Điều phối tiến độ nhóm, tổng hợp Thuyết minh đề tài, đánh giá trước và sau làm giàu dữ liệu, phân tích cơ chế nhánh nâng cao, kiểm thử tái lập máy sạch | Thuyết minh đề tài, Báo cáo làm giàu và phân tích cơ chế, Biên bản tái lập, Chương 1, 2 và tổng hợp báo cáo | 20% |",
        "| Huỳnh Văn Lên<br>24520948 | Tiền xử lý dữ liệu, chia tập khóa mã băm, khảo sát EDA, đo lường 25 quy tắc CLDL, gom cụm và ngoại lai, trang Làm giàu trên Demo | Dữ liệu sạch, Notebook EDA, CLDL, Gom cụm, Chương 3 và phần Chương 4 | 20% |",
        "| Trần Duy Khánh<br>24520798 | Xây dựng bộ đánh giá chuẩn và mô hình cơ sở, huấn luyện ML/DL tầng 2, xây dựng kế hoạch giám sát PSI và sáu chế độ lỗi, Dashboard BI và tích hợp Demo | Bộ đánh giá, Mô hình ML/DL tầng 2, Module giám sát, Giao diện Web Demo, phần Chương 2, 4, 5, 6 | 20% |",
        "| Vũ Đình Hải<br>24520444 | Tổng hợp khảo sát tài liệu tham khảo (46 công trình), huấn luyện Transformer và Qwen2.5-3B tầng 2 trên GPU Kaggle, quay video demo | Bảng khảo sát tài liệu, Trọng số Transformer và LLM, Video demo, phần Chương 2, 4, 5 | 20% |",
        "| Ngô Bảo Lâm<br>24520931 | Thiết kế kiến trúc BI bảy thành phần, huấn luyện mô hình tầng 1, đường ống hai tầng, tối ưu ngưỡng quyết định, quy đổi chi phí nghiệp vụ và mở tập kiểm thử duy nhất 1 lần | Kiến trúc BI, Đường ống hai tầng, Báo cáo kiểm thử và giá trị nghiệp vụ, Chương 5, 6 và Phụ lục | 20% |",
    ]
    _add_md_table(doc, t_pc)

    h2 = doc.add_paragraph(); h2.paragraph_format.space_before = Pt(8); h2.paragraph_format.space_after = Pt(4)
    r2 = h2.add_run("2. Bảng tự đánh giá chất lượng đóng góp của từng thành viên trong Lab 3")
    r2.bold = True; r2.font.name = "Times New Roman"; r2.font.size = Pt(12.5); r2.font.color.rgb = NAVY

    t_dg = [
        "| STT | Họ và tên | MSSV | Đúng hạn | Chất lượng sản phẩm | Phối hợp nhóm | Tỷ lệ đóng góp |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|",
        "| 1 | Huỳnh Châu Kiệt | 24520899 | Hoàn thành tốt | Đạt yêu cầu | Tích cực | 20% |",
        "| 2 | Huỳnh Văn Lên | 24520948 | Hoàn thành tốt | Đạt yêu cầu | Tích cực | 20% |",
        "| 3 | Trần Duy Khánh | 24520798 | Hoàn thành tốt | Đạt yêu cầu | Tích cực | 20% |",
        "| 4 | Vũ Đình Hải | 24520444 | Hoàn thành tốt | Đạt yêu cầu | Tích cực | 20% |",
        "| 5 | Ngô Bảo Lâm | 24520931 | Hoàn thành tốt | Đạt yêu cầu | Tích cực | 20% |",
    ]
    _add_md_table(doc, t_dg)

    p_end = doc.add_paragraph(); p_end.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p_end.paragraph_format.space_before = Pt(8)
    _add_runs(p_end, "Cả năm thành viên đã thống nhất bảng phân công nhiệm vụ và tỷ lệ đóng góp đều 20% cho từng thành viên (tổng cộng 100%). Mọi sản phẩm nộp Lab 3 đều đã được các thành viên kiểm tra chéo trước khi đóng gói.", font_size=11.0)

    p_sig = doc.add_paragraph(); p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT; p_sig.paragraph_format.space_before = Pt(14)
    rs = p_sig.add_run("TP. Hồ Chí Minh, ngày 13 tháng 12 năm 2026\nĐại diện nhóm trưởng\n\nHuỳnh Châu Kiệt")
    rs.italic = True; rs.font.name = "Times New Roman"; rs.font.size = Pt(11.0); rs.font.color.rgb = BLACK

    doc.save(str(docx_path))
    print(f"SAVED: {docx_path.name} ({docx_path.stat().st_size:,} B)")
    return docx_path


def build_slides_pptx() -> Path:
    pptx_path = OUT / f"{PREFIX}_Slides.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    C_NAVY = PptRGB(0x1B, 0x36, 0x5D)
    C_ACCENT = PptRGB(0x2B, 0x6C, 0xB0)
    C_BG = PptRGB(0xF8, 0xFA, 0xFC)
    C_TEXT = PptRGB(0x11, 0x18, 0x27)
    C_MUTED = PptRGB(0x4B, 0x55, 0x63)
    C_WHITE = PptRGB(0xFF, 0xFF, 0xFF)

    def add_header(slide, title: str, page_num: int):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
        bg.fill.solid(); bg.fill.fore_color.rgb = C_NAVY; bg.line.fill.background()
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(11.5), Inches(0.6))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = title; r.font.name = "Times New Roman"; r.font.size = PptPt(24); r.font.bold = True; r.font.color.rgb = C_WHITE
        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(12.2), Inches(0.35))
        fp = ft.text_frame.paragraphs[0]; fp.alignment = PP_ALIGN.RIGHT
        fr = fp.add_run(); fr.text = f"DS317.R11 - Nhóm 4 | Lab 3: Thuyết minh đề tài  |  Slide {page_num}/12"
        fr.font.name = "Times New Roman"; fr.font.size = PptPt(11); fr.font.color.rgb = C_MUTED

    def add_bullets(slide, items: list[str], left=0.65, top=1.25, width=12.0, height=5.5, font_size=18):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame; tf.word_wrap = True
        for idx, it in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = PptPt(10)
            r = p.add_run(); r.text = "• " + it; r.font.name = "Times New Roman"; r.font.size = PptPt(font_size); r.font.color.rgb = C_TEXT

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid(); bg1.fill.fore_color.rgb = C_NAVY; bg1.line.fill.background()
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.05), Inches(11.7), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = PptRGB(0x60, 0xA5, 0xFA); bar.line.fill.background()
    t1 = s1.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.3))
    p = t1.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "ĐẠI HỌC QUỐC GIA TP.HCM - TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN\nBÁO CÁO LAB 3: THUYẾT MINH ĐỀ TÀI (DS317.R11)"; r.font.name = "Times New Roman"; r.font.size = PptPt(18); r.font.color.rgb = PptRGB(0xCB, 0xD5, 0xE1)
    t2 = s1.shapes.add_textbox(Inches(0.8), Inches(2.35), Inches(11.7), Inches(2.1))
    tf2 = t2.text_frame; tf2.word_wrap = True
    p2 = tf2.paragraphs[0]; p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = "PHÂN TÍCH ĐỘ TIN CẬY VÀ NHẬN DIỆN NỘI DUNG\nTẠO SINH BẰNG AI TRONG ĐÁNH GIÁ TRỰC TUYẾN"
    r2.font.name = "Times New Roman"; r2.font.size = PptPt(30); r2.font.bold = True; r2.font.color.rgb = C_WHITE
    p3 = tf2.add_paragraph(); p3.alignment = PP_ALIGN.CENTER; p3.space_before = PptPt(12)
    r3 = p3.add_run(); r3.text = "Credibility Analysis and AI-Generated Content Detection in Online Reviews"
    r3.font.name = "Times New Roman"; r3.font.size = PptPt(18); r3.font.italic = True; r3.font.color.rgb = PptRGB(0x93, 0xC5, 0xFD)
    t3 = s1.shapes.add_textbox(Inches(0.8), Inches(4.9), Inches(11.7), Inches(2.0))
    tf3 = t3.text_frame; tf3.word_wrap = True
    p4 = tf3.paragraphs[0]; p4.alignment = PP_ALIGN.CENTER
    r4 = p4.add_run(); r4.text = "GVHD: ThS. Nguyễn Thị Anh Thư   |   Nhóm 4 (Lớp DS317.R11)\nHuỳnh Châu Kiệt (NT, 24520899) · Huỳnh Văn Lên (24520948) · Trần Duy Khánh (24520798)\nVũ Đình Hải (24520444) · Ngô Bảo Lâm (24520931)"
    r4.font.name = "Times New Roman"; r4.font.size = PptPt(15); r4.font.color.rgb = C_WHITE

    # Slide 2: Bối cảnh & Mục tiêu
    s2 = prs.slides.add_slide(blank); add_header(s2, "1. Bối cảnh nghiệp vụ và Mục tiêu đề tài", 2)
    add_bullets(s2, [
        "Vấn đề thực tiễn: Sàn thương mại và dịch vụ đối mặt hai nguồn nhiễu lớn là đánh giá giả do người viết thuê và đánh giá tạo sinh bằng AI.",
        "Hạn chế hiện trạng: Quy tắc lọc cứng dựa trên đại từ ngôi thứ nhất bỏ sót 37,50% bài giả và chặn nhầm tới 45,28% bài thật.",
        "Chi phí bất đối xứng: Chặn nhầm khách hàng thật gây khiếu nại ngay lập tức, buộc hệ thống khống chế chặt trần FPR tối đa 10%.",
        "Mục tiêu tổng quát: Xây dựng hệ thống phân loại phân cấp hai tầng thuần văn bản kèm hàng đợi vùng xám (±0,05) và giám sát độ trôi PSI.",
        "Bốn mục tiêu đo lường: Dữ liệu sạch 0 lỗi chặn CLDL, Macro-F1 ba lớp tối thiểu 0,85, độ phủ Người-Giả từ 80%, FPR tối đa 10%, kiểm chứng làm giàu qua bốn cổng, Web Demo chạy dưới 3 phút.",
    ])

    # Slide 3: Tài sản dữ liệu
    s3 = prs.slides.add_slide(blank); add_header(s3, "2. Rà soát tài sản dữ liệu (Data Inventory)", 3)
    add_bullets(s3, [
        "OpSpam v1.4 (S1a): 1.600 đánh giá 20 khách sạn Chicago (1,17 MB, CC BY-NC-SA 3.0), cân bằng 800 Thật và 800 Giả, chia chặt 12/4/4 khách sạn.",
        "Deception (S1b): 2.836 đánh giá đa lĩnh vực (2,45 MB, công khai học thuật), gồm 1.600 mẫu trùng OpSpam và 1.236 mẫu mở rộng thuộc nhà hàng, bác sĩ và khách sạn (nhân viên viết), dùng đo riêng ngoài OpSpam.",
        "Fake Reviews (S2): 40.432 đánh giá sản phẩm Amazon (15,32 MB, CC-BY 4.0), cân bằng 20.216 AI (GPT-2) và 20.216 Người.",
        "Nhận định kiểm kê: 0% thiếu văn bản, đã ẩn danh cột định danh, không có ngày đăng từng bài nên chia theo thực thể khách sạn, 41% văn bản S2 có khoảng trắng đôi cần chuẩn hóa.",
    ])

    # Slide 4: EDA & CLDL (2 images)
    s4 = prs.slides.add_slide(blank); add_header(s4, "3. Khảo sát ban đầu (EDA) và Chất lượng dữ liệu (CLDL)", 4)
    s4.shapes.add_picture(str(ROOT / "06_Results/b3_eda/v1_opspam/eda_03_length_sources.png"), Inches(0.45), Inches(1.2), width=Inches(6.1))
    s4.shapes.add_picture(str(ROOT / "06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png"), Inches(6.75), Inches(1.2), width=Inches(6.1))
    add_bullets(s4, [
        "Trái (EDA): Độ dài S2 (35 đến 43 từ) ngắn hơn hẳn OpSpam (128 đến 130 từ), vì vậy nếu gộp phẳng mô hình sẽ học theo chủ đề thay vì dấu hiệu gian lận.",
        "Phải (CLDL sáu khía cạnh): Sau bốn bước làm sạch và chặn cột rò rỉ loại người viết, Tính hợp lệ tăng từ 0,9274 lên 0,9999, Tính nhất quán lên 0,9996, 0 lỗi chặn.",
    ], top=5.35, height=1.6, font_size=14.5)

    # Slide 5: Phát biểu bài toán & Hàm f(x)
    s5 = prs.slides.add_slide(blank); add_header(s5, "4. Phát biểu bài toán và Mô hình hóa hàm hai tầng f(x)", 5)
    s5.shapes.add_picture(str(ROOT / "08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png"), Inches(0.97), Inches(1.2), width=Inches(11.4))

    # Slide 6: Tổng quan SOTA & Khoảng trống
    s6 = prs.slides.add_slide(blank); add_header(s6, "5. Tổng quan công trình liên quan và Khoảng trống nghiên cứu", 6)
    add_bullets(s6, [
        "Ott (2011, 2013) và Li (2014): Đặc trưng n-gram, tâm lý ngôn ngữ trên OpSpam và Deception (89,8% tách khách sạn) nhưng chưa có lớp AI và suy giảm ở miền bác sĩ.",
        "Salminen (2022) và Chen (2026): RoBERTa và CoCoNUTS nhận diện văn bản AI tốt (phản biện khoa học, đánh giá sản phẩm) nhưng chỉ giải quyết tầng một.",
        "Mohawesh (2024), Geetha (2025) và Miah (2025): RoBERTa-LSTM, DeBERTa tối ưu siêu tham số và LLM đa phương thức nâng hiệu năng nhưng chưa gắn trần FPR và hàng đợi vùng xám.",
        "Khoảng trống đề tài giải quyết: (1) Thống nhất AI và Người-Giả trong kiến trúc hai tầng, (2) Chia tách chặt theo khách sạn và thuần văn bản, (3) Hiệu chuẩn xác suất gắn trần FPR tối đa 10%, vùng xám và giám sát PSI.",
    ])

    # Slide 7: Kiểm chứng nhanh Baseline PA1 vs PA2
    s7 = prs.slides.add_slide(blank); add_header(s7, "6. Kiểm chứng nhanh trên dữ liệu thật (Hạt giống 317, CPU)", 7)
    add_bullets(s7, [
        "Phương án 1 (Phẳng ba lớp, cân bằng lớp): Macro-F1 đạt 0,8983 trên tập thẩm định ba lớp 3.343 bài, nhưng trên 247 bài Deception ngoài OpSpam xếp nhầm 52,23% bài người viết thành AI và FPR vọt lên 75,00% (bản mặc định 95,00%), bị loại vì học theo chủ đề.",
        "Phương án 2 (Phân cấp hai tầng - Đề nghị chọn): Tầng 1 đạt Macro-F1 0,9348 (FPR ngoài miền chỉ 0,31% OpSpam và 0,35% Deception), Tầng 2 đạt 0,8527 (OpSpam), 0,7943 (Deception) và 0,6789 (chéo miền).",
        "Ghép hai tầng trên 3.343 mẫu thẩm định: Macro-F1 đạt 0,7401, độ phủ Người-Giả 85,63%, FPR 15,72%, trên 247 bài ngoài OpSpam chỉ xếp nhầm 0,40% thành AI.",
        "Kết luận thẩm định: Chỉ Phương án 2 đạt trọn bốn nhóm kiểm tra khả thi (Dữ liệu, Kỹ thuật, Nguồn lực, Đạo đức và Pháp lý).",
    ])

    # Slide 8: Phương pháp khai phá dữ liệu dự kiến (không đưa kết quả mô hình cuối)
    s8 = prs.slides.add_slide(blank); add_header(s8, "7. Lộ trình bốn họ phương pháp khai phá dữ liệu dự kiến", 8)
    add_bullets(s8, [
        "1. Mô hình cơ sở tuyến tính (TF-IDF kết hợp Hồi quy Logistic): Huấn luyện dưới 2 giây trên CPU, dễ giải thích trọng số từ, làm mốc đối chứng bắt buộc và chạy Demo CPU nhẹ.",
        "2. Học máy cổ điển và cây tăng cường (Calibrated LinearSVC, LightGBM và HistGBDT): Cải thiện biên phân loại, kết hợp 22 đặc trưng tâm lý ngôn ngữ thuần văn bản và nén chiều SVD.",
        "3. Transformer tinh chỉnh toàn phần (DeBERTa-v3-base, DistilBERT, RoBERTa kết hợp LSTM): Nắm bắt ngữ cảnh cú pháp sâu, dự kiến làm mô hình chủ lực nhận diện văn bản AI ở Tầng 1.",
        "4. Mô hình ngôn ngữ lớn tinh chỉnh hiệu quả tham số (Qwen2.5-3B lượng tử hóa bốn bit rsLoRA): Kết hợp đầu hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ Ott, hàm mất mát tiêu điểm bất đối xứng và hiệu chuẩn nhiệt độ ngoài phân đoạn ở Tầng 2.",
        "Chiến lược chọn mô hình: Tối ưu siêu tham số trên kiểm chứng chéo tách khách sạn, lặp năm hạt giống (2026 đến 2030) và kiểm định Bootstrap ghép cặp 2.000 lượt.",
    ], font_size=16.5)

    # Slide 9: Kịch bản thực nghiệm & KPI
    s9 = prs.slides.add_slide(blank); add_header(s9, "8. Kịch bản thực nghiệm và Hệ tiêu chí đánh giá (KPI)", 9)
    s9.shapes.add_picture(str(OUT / "hinh_so_do_chia_du_lieu.png"), Inches(0.55), Inches(1.1), width=Inches(7.35))
    add_bullets(s9, [
        "KPI-01: Macro-F1 ba lớp tối thiểu 0,85 (vượt mô hình cơ sở 0,7401).",
        "KPI-02: Độ phủ lớp Người-Giả từ 80% trở lên (mục tiêu từ 85%).",
        "KPI-03: Tỷ lệ tố oan (FPR) tối đa 10,0% (giảm từ 15,72%).",
        "KPI-04: F1 lớp AI từ 0,95 và FPR ngoài miền tối đa 1,0%.",
        "Bổ trợ: ECE tối đa 0,05 và hàng đợi vùng xám không quá 20% lô.",
    ], left=8.1, top=1.2, width=4.8, height=5.5, font_size=15.0)

    # Slide 10: Kiến trúc hệ thống & Giám sát
    s10 = prs.slides.add_slide(blank); add_header(s10, "9. Kiến trúc triển khai bảy thành phần và Giám sát mô hình", 10)
    s10.shapes.add_picture(str(ROOT / "06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png"), Inches(1.47), Inches(1.2), width=Inches(10.4))

    # Slide 11: Kế hoạch 8 tuần & Phân công
    s11 = prs.slides.add_slide(blank); add_header(s11, "10. Kế hoạch tám tuần và Phân công nhóm (20% mỗi thành viên)", 11)
    add_bullets(s11, [
        "Tuần 1 đến 2: Rà soát dữ liệu, khảo sát 46 tài liệu, tiền xử lý, chia tập khóa mã băm, khảo sát EDA, đo sáu khía cạnh CLDL và hoàn thiện Thuyết minh đề tài.",
        "Tuần 3 đến 4: Mô hình cơ sở CPU, học máy cổ điển, phân tích gom cụm và ngoại lai, đánh giá trước và sau làm giàu dữ liệu qua bốn cổng G1 đến G4.",
        "Tuần 5 đến 6: Tinh chỉnh DeBERTa-v3 (Tầng 1) và Qwen2.5-3B hợp nhất có cổng 12 đặc trưng tâm lý (Tầng 2) trên GPU Kaggle, hiệu chuẩn xác suất.",
        "Tuần 7 đến 8: Giám sát PSI và sáu chế độ lỗi, mở tập kiểm thử duy nhất 1 lần, hoàn thiện Web Demo Streamlit, kiểm định tái lập máy sạch và báo cáo cuối kỳ.",
        "Phân công đều 20% mỗi thành viên: Kiệt (NT, Làm giàu, Cơ chế, Tái lập) | Lên (Dữ liệu, EDA, CLDL, Cụm) | Khánh (Bộ đánh giá, ML/DL T2, Giám sát, Demo) | Hải (Khảo sát, Transformer/LLM, Video) | Lâm (Kiến trúc BI, T1, Kiểm thử, Demo).",
    ], font_size=15.5)

    # Slide 12: Rủi ro & Kết luận
    s12 = prs.slides.add_slide(blank); add_header(s12, "11. Quản trị rủi ro và Tổng kết", 12)
    add_bullets(s12, [
        "Rủi ro 1 (Đặc trưng làm giàu không cải thiện mô hình ngôn ngữ lớn): Khắc phục bằng bốn cổng kiểm định G1 đến G4 và nhánh dự phòng hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ trên Qwen2.5-3B.",
        "Rủi ro 2 (Tăng FPR khi chuyển lĩnh vực sang bác sĩ hoặc nhà hàng): Khắc phục bằng giám sát PSI riêng từng lĩnh vực, hàm mất mát bất đối xứng và mở rộng vùng xám 0,10 đến 0,15.",
        "Rủi ro 3 (Giới hạn GPU miễn phí): Phân bổ năm tài khoản Kaggle T4, dùng lượng tử hóa bốn bit và lưu trọng số kèm mã băm sau mỗi hạt giống.",
        "Cam kết sản phẩm: Kho mã nguồn tái lập 100%, ứng dụng Demo tương tác sáu trang (CPU và GPU), báo cáo khoa học chuẩn mực và tuân thủ tuyệt đối quy tắc bảo mật tập kiểm thử.",
    ])

    prs.save(str(pptx_path))
    print(f"SAVED: {pptx_path.name} ({pptx_path.stat().st_size:,} B)")
    return pptx_path


def export_pdfs_and_zip(tm_docx: Path, pc_docx: Path, slides_pptx: Path) -> None:
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        for d in (tm_docx, pc_docx):
            wdoc = word.Documents.Open(str(d.resolve()))
            wdoc.SaveAs(str(d.with_suffix(".pdf").resolve()), FileFormat=17)
            wdoc.Close(False)
            print(f"PDF_SAVED: {d.with_suffix('.pdf').name} ({d.with_suffix('.pdf').stat().st_size:,} B)")
    finally:
        word.Quit()

    ppt = win32com.client.DispatchEx("PowerPoint.Application")
    try:
        pres = ppt.Presentations.Open(str(slides_pptx.resolve()), WithWindow=False)
        slides_pdf = slides_pptx.with_suffix(".pdf")
        pres.SaveAs(str(slides_pdf.resolve()), 32)  # ppSaveAsPDF
        pres.Close()
        print(f"PDF_SAVED: {slides_pdf.name} ({slides_pdf.stat().st_size:,} B)")
    finally:
        ppt.Quit()

    # Build final ready-to-submit ZIP with exact 5 official deliverables + README.md
    zip_path = OUT / f"{PREFIX}.zip"
    zip_files = [
        f"{PREFIX}_ThuyetMinh.pdf",
        f"{PREFIX}_ThuyetMinh.docx",
        f"{PREFIX}_DataInventory.xlsx",
        f"{PREFIX}_Code.ipynb",
        f"{PREFIX}_Slides.pdf",
        f"{PREFIX}_Slides.pptx",
        f"{PREFIX}_PhanCong.pdf",
        "README.md",
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in zip_files:
            fp = OUT / fname
            assert fp.exists(), f"Missing deliverable for ZIP: {fp}"
            zf.write(fp, arcname=fname)
    print(f"ZIP_SAVED: {zip_path.name} ({zip_path.stat().st_size:,} B) with {len(zip_files)} files")


if __name__ == "__main__":
    tm = build_thuyet_minh_docx()
    pc = build_phan_cong_docx()
    sl = build_slides_pptx()
    export_pdfs_and_zip(tm, pc, sl)
