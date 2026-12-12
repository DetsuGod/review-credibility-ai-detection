"""Build formatted A4 DOCX and PDF for Task 20 (Ban De xuat de tai - Nhom 4 DS317)."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
V1_DIR = ROOT / "08_QuanLyNhom" / "ThuyetMinh" / "v1"
MD_PATH = V1_DIR / "THUYET_MINH_V1_NHOM4_DS317.md"
DOCX_PATH = V1_DIR / "THUYET_MINH_V1_NHOM4_DS317.docx"
PDF_PATH = V1_DIR / "THUYET_MINH_V1_NHOM4_DS317.pdf"
FIG_FX = ROOT / "08_QuanLyNhom" / "ThuyetMinh" / "hinh_ham_f_x_2_tang.png"
FIG_ARCH = ROOT / "06_Results" / "b2_kien_truc_bi" / "kien_truc_7_thanh_phan.png"

BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = BLACK
MUTED = RGBColor(0x33, 0x33, 0x33)


def _set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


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


def _clean_math(text: str) -> str:
    rep = {
        r"\text{preprocess}(\text{text})": "preprocess(text)",
        r"\text{AI\_Generated}": "AI_Generated",
        r"\text{Human\_Fake}": "Human_Fake",
        r"\text{Human\_Authentic}": "Human_Authentic",
        r"\text{AI}": "AI",
        r"\text{Người}": "Người",
        r"\text{Thật}": "Thật",
        r"\text{Giả}": "Giả",
        r"\text{FPR}_{\text{tố oan}}(f)": "FPR_tố oan(f)",
        r"\text{PSI}": "PSI",
        r"\tau_1": "τ₁",
        r"\tau_2": "τ₂",
        r"\tau_2^*": "τ₂*",
        r"\alpha": "α",
        r"\delta_1": "δ₁",
        r"\delta_2": "δ₂",
        r"\delta": "δ",
        r"\ge": "≥",
        r"\le": "≤",
        r"\in": "∈",
        r"\{": "{",
        r"\}": "}",
        r"y_{t1}": "y_t1",
        r"y_{t2}": "y_t2",
        r"y_{3\text{lớp}}": "y_3lớp",
        r"p_{\text{AI}}": "p_AI",
        r"p_{\text{Giả}}": "p_Giả",
        r"p_{AI}": "p_AI",
        r"p_{Giả}": "p_Giả",
        r"g_1": "g₁",
        r"g_2": "g₂",
        r"\tau": "τ",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = text.replace(r"\%", "%").replace(r"\sigma", "σ").replace("h_{sem}", "h_sem").replace("h_{psy}", "h_psy")
    text = text.replace("$", "")
    return text


def _add_formatted_runs(p, text: str, font_size: float = 13.0, base_color=DARK) -> None:
    text = _clean_math(text)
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


def _add_table(doc: Document, lines: list[str]) -> None:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)
    col_widths_cm = None
    if ncols == 2:
        col_widths_cm = [4.8, 11.7]
    elif ncols == 3:
        if rows and "Đánh giá" in rows[0][-1]:
            col_widths_cm = [2.6, 11.6, 2.3]
        else:
            col_widths_cm = [3.1, 6.7, 6.7]
    for r_idx, row in enumerate(rows):
        trPr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx in range(ncols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = tbl.cell(r_idx, c_idx)
            if col_widths_cm is not None:
                cell.width = Cm(col_widths_cm[c_idx])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            if r_idx == 0:
                p.paragraph_format.keep_with_next = True
                _set_cell_bg(cell, "1B365D")
                _add_formatted_runs(p, f"**{val}**" if not val.startswith("**") else val, font_size=9.5, base_color=RGBColor(0xFF, 0xFF, 0xFF))
            else:
                if r_idx % 2 == 0:
                    _set_cell_bg(cell, "F8FAFC")
                sublines = [s.strip() for s in val.split("<br>")]
                for s_idx, sub in enumerate(sublines):
                    sp_p = p if s_idx == 0 else cell.add_paragraph()
                    sp_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    sp_p.paragraph_format.space_before = Pt(2 if s_idx == 0 else 0)
                    sp_p.paragraph_format.space_after = Pt(2 if s_idx == len(sublines) - 1 else 1)
                    sp_p.paragraph_format.line_spacing = 1.15
                    _add_formatted_runs(sp_p, sub, font_size=9.5, base_color=DARK)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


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


def build_docx() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.0)
        sec.different_first_page_header_footer = False

        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("DS317 - Khai phá dữ liệu trong doanh nghiệp")
        hr.italic = True
        hr.font.name = "Times New Roman"
        hr.font.size = Pt(9.5)
        hr.font.color.rgb = MUTED

        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp.add_run("Bản đề xuất đề tài - Nhóm 4  |  Trang ")
        fr1.font.name = "Times New Roman"
        fr1.font.size = Pt(9.5)
        fr1.font.color.rgb = MUTED
        fr_pg = fp.add_run()
        fr_pg.font.name = "Times New Roman"
        fr_pg.font.size = Pt(9.5)
        fr_pg.font.color.rgb = MUTED
        _add_field(fr_pg, "PAGE")
        fr_sep = fp.add_run("/")
        fr_sep.font.name = "Times New Roman"
        fr_sep.font.size = Pt(9.5)
        fr_sep.font.color.rgb = MUTED
        fr_tot = fp.add_run()
        fr_tot.font.name = "Times New Roman"
        fr_tot.font.size = Pt(9.5)
        fr_tot.font.color.rgb = MUTED
        _add_field(fr_tot, "NUMPAGES")

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_after = Pt(3)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    fig_counter = 0
    in_appendix = False
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln or ln == "---":
            i += 1
            continue
        if ln == r"\pagebreak":
            doc.add_page_break()
            in_appendix = True
            i += 1
            continue
        if ln.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            _add_table(doc, tlines)
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(_clean_math(ln[2:].strip()).replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(14.5)
            r.font.color.rgb = NAVY
        elif ln.startswith("## "):
            title = _clean_math(ln[3:].strip()).replace("`", "")
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(title)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            r.font.color.rgb = NAVY
        elif ln.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(_clean_math(ln[4:].strip()).replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)
            r.font.color.rgb = DARK
        elif ln.startswith("!["):
            m_img = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m_img:
                cap, rel_img = m_img.group(1), m_img.group(2)
                img_path = (MD_PATH.parent / rel_img).resolve()
                if img_path.exists():
                    fig_counter += 1
                    ip = doc.add_paragraph()
                    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    ip.add_run().add_picture(str(img_path), width=Cm(15.2))
                    cp = doc.add_paragraph()
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.space_after = Pt(5)
                    fig_prefix = f"Hình PL.{fig_counter}" if in_appendix else f"Hình {fig_counter}"
                    cr = cp.add_run(f"{fig_prefix}. {cap}")
                    cr.italic = True
                    cr.font.name = "Times New Roman"
                    cr.font.size = Pt(11.0)
                    cr.font.color.rgb = MUTED
        elif ln.startswith("> "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, ln[2:].strip(), font_size=12.0, base_color=MUTED)
        elif re.match(r"^(\s*[-*]|\s*\d+\.)\s+", ln):
            indent_lvl = 1 if ln.startswith("  ") else 0
            clean_ln = re.sub(r"^\s*([-*]|\d+\.)\s+", "", ln)
            prefix = "• " if re.match(r"^\s*[-*]", ln) else re.match(r"^\s*(\d+\.)\s+", ln).group(1) + " "
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.6 + indent_lvl * 0.5)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, prefix + clean_ln, font_size=13.0)
        elif ln.startswith("*Bảng ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, ln, font_size=12.0, base_color=DARK)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(0.8)
            p.paragraph_format.space_after = Pt(3.5)
            _add_formatted_runs(p, ln.strip(), font_size=11.5)
        i += 1

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    print(f"DOCX_SAVED: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")


def export_pdf_via_word() -> None:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(DOCX_PATH.resolve()))
        doc.SaveAs(str(PDF_PATH.resolve()), FileFormat=17)  # wdFormatPDF
        doc.Close(False)
    finally:
        word.Quit()
    print(f"PDF_SAVED: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_docx()
    export_pdf_via_word()
