"""Build formatted A4 DOCX and PDF for BT1: Do luong va giam sat do do CLDL (Nhom 4 DS317)."""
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
BT_DIR = ROOT / "BaiTap" / "03_DoLuongCLDL"
MD_PATH = BT_DIR / "BT1_DoLuongVaGiamSatCLDL.md"
DOCX_PATH = BT_DIR / "BT1_DoLuongVaGiamSatCLDL.docx"
PDF_PATH = BT_DIR / "BT1_DoLuongVaGiamSatCLDL.pdf"

BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
MUTED = RGBColor(0x33, 0x33, 0x33)


def _set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 85, right: int = 85) -> None:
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


def _add_formatted_runs(p, text: str, font_size: float = 12.0, base_color=BLACK) -> None:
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


def _parse_alignments(sep_cells: list[str]) -> list[WD_ALIGN_PARAGRAPH]:
    aligns = []
    for c in sep_cells:
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
        elif c.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
        else:
            aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
    return aligns


def _choose_col_widths(header: list[str], ncols: int) -> tuple[list[float], float]:
    h0 = " ".join(header)
    if ncols == 2:
        return [3.80, 13.00], 10.5
    if ncols == 6 and "Tiêu chí kiểm tra" in h0:
        return [2.25, 1.15, 6.75, 1.45, 1.30, 3.90], 9.0
    if ncols == 4 and "Dataset 2" in h0:
        return [2.35, 2.05, 2.05, 10.35], 9.5
    if ncols == 6 and "Số mẫu nghi sai" in h0:
        return [2.50, 3.30, 2.20, 2.40, 3.00, 3.40], 9.5
    if ncols == 5 and "Thao tác kỹ thuật" in h0:
        return [2.75, 5.45, 2.60, 3.00, 3.00], 9.5
    if ncols == 4 and "Phương án điền khuyết" in h0:
        return [6.00, 3.10, 3.70, 4.00], 9.5
    if ncols == 8 and "Sau bước 4" in h0:
        return [2.30, 1.30, 1.45, 1.45, 1.75, 1.45, 2.25, 4.85], 8.5
    if ncols == 5 and "Chênh lệch" in h0:
        return [2.55, 1.75, 1.75, 2.15, 8.60], 9.5
    if ncols == 3 and "Mức độ" in h0:
        return [2.40, 8.40, 6.00], 9.5
    return [16.8 / ncols] * ncols, 9.5


def _add_table(doc: Document, lines: list[str], followed_by_caption: bool = False) -> None:
    rows: list[list[str]] = []
    aligns: list[WD_ALIGN_PARAGRAPH] = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            aligns = _parse_alignments(cells)
            continue
        rows.append(cells)
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    col_widths_cm, tbl_font_size = _choose_col_widths(rows[0], ncols)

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
            cell.width = Cm(col_widths_cm[c_idx])
            _set_cell_margins(cell, top=50, bottom=50, left=75, right=75)
            p = cell.paragraphs[0]
            col_align = aligns[c_idx] if c_idx < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 and col_align == WD_ALIGN_PARAGRAPH.CENTER else col_align
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.15
            if r_idx == 0:
                p.paragraph_format.keep_with_next = True
                _set_cell_bg(cell, "1B365D")
                _add_formatted_runs(
                    p,
                    f"**{val}**" if not (val.startswith("**") and val.endswith("**")) else val,
                    font_size=tbl_font_size,
                    base_color=RGBColor(0xFF, 0xFF, 0xFF),
                )
            else:
                if r_idx % 2 == 0:
                    _set_cell_bg(cell, "F8FAFC")
                sublines = [s.strip() for s in val.split("<br>")]
                for s_idx, sub in enumerate(sublines):
                    sp_p = p if s_idx == 0 else cell.add_paragraph()
                    sp_p.alignment = col_align
                    sp_p.paragraph_format.space_before = Pt(1.5 if s_idx == 0 else 0)
                    sp_p.paragraph_format.space_after = Pt(1.5 if s_idx == len(sublines) - 1 else 1)
                    sp_p.paragraph_format.line_spacing = 1.15
                    if followed_by_caption and r_idx == len(rows) - 1:
                        sp_p.paragraph_format.keep_with_next = True
                    _add_formatted_runs(sp_p, sub, font_size=tbl_font_size, base_color=BLACK)

    if not followed_by_caption:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)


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
        sec.top_margin = Cm(1.9)
        sec.bottom_margin = Cm(1.9)
        sec.left_margin = Cm(2.2)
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
        fr1 = fp.add_run("BT1: Đo lường và giám sát độ đo CLDL - Nhóm 4  |  Trang ")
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
    normal.font.size = Pt(12.0)
    normal.paragraph_format.line_spacing = 1.22
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_after = Pt(3)

    lines = MD_PATH.read_text(encoding="utf-8-sig").splitlines()
    i = 0
    fig_counter = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln or ln == "---":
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
            _add_table(doc, tlines, followed_by_caption=has_cap)
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(ln[2:].strip().replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15.0)
            r.font.color.rgb = NAVY
        elif ln.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(ln[3:].strip().replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(13.0)
            r.font.color.rgb = NAVY
        elif ln.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(ln[4:].strip().replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.0)
            r.font.color.rgb = BLACK
        elif ln.startswith("!["):
            m_img = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m_img:
                cap, rel_img = m_img.group(1), m_img.group(2)
                img_path = (MD_PATH.parent / rel_img).resolve()
                if not img_path.exists():
                    raise FileNotFoundError(f"Missing image referenced in MD: {img_path}")
                fig_counter += 1
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(4)
                ip.paragraph_format.space_after = Pt(2)
                ip.paragraph_format.keep_with_next = True
                ip.add_run().add_picture(str(img_path), width=Cm(14.5))

                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(6)
                label = cap if cap.startswith("Hình ") else f"Hình {fig_counter}. {cap}"
                cr = cp.add_run(label)
                cr.italic = True
                cr.font.name = "Times New Roman"
                cr.font.size = Pt(10.5)
                cr.font.color.rgb = MUTED
        elif re.match(r"^(\s*[-*]|\s*\d+\.)\s+", ln):
            leading_spaces = len(ln) - len(ln.lstrip(" "))
            indent_lvl = 1 if leading_spaces >= 2 else 0
            m_num = re.match(r"^\s*(\d+\.)\s+", ln)
            clean_ln = re.sub(r"^\s*([-*]|\d+\.)\s+", "", ln)
            if m_num:
                prefix = m_num.group(1) + " "
            else:
                prefix = "◦ " if indent_lvl >= 1 else "• "
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.65 + indent_lvl * 0.55)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_after = Pt(2.5)
            _add_formatted_runs(p, prefix + clean_ln, font_size=12.0)
        elif ln.startswith("*Bảng ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(7)
            _add_formatted_runs(p, ln, font_size=10.5, base_color=MUTED)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(0.8)
            p.paragraph_format.space_after = Pt(3.5)
            _add_formatted_runs(p, ln.strip(), font_size=12.0)
        i += 1

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    print(f"DOCX_SAVED: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes), FIGS={fig_counter}")


def export_pdf_via_word() -> None:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(DOCX_PATH.resolve()))
        doc.SaveAs(str(PDF_PATH.resolve()), FileFormat=17)
        doc.Close(False)
    finally:
        word.Quit()
    print(f"PDF_SAVED: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_docx()
    export_pdf_via_word()
