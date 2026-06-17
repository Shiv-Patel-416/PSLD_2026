"""
Convert technical_report.md to a proper DOCX file for submission.
Output: TeamName_PSCDL2026_Report.docx
"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import re, sys

TEAM_NAME = "ShivPatel"   # <-- change if you know your team name

doc = Document()

# ── Page margins ─────────────────────────────────────────────────────────────
section = doc.sections[0]
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)
section.left_margin   = Cm(2.8)
section.right_margin  = Cm(2.8)

# ── Styles ────────────────────────────────────────────────────────────────────
def set_font(run, name="Calibri", size=11, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)

def add_heading(text, level=1):
    sizes  = {1: 18, 2: 14, 3: 12}
    colors = {1: (0,70,127), 2: (31,73,125), 3: (54,96,146)}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level==1 else 8)
    p.paragraph_format.space_after  = Pt(4)
    run = p.add_run(text)
    set_font(run, size=sizes.get(level,11), bold=True, color=colors.get(level))
    if level == 1:
        # Bottom border
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement('w:pBdr')
        bottom = OxmlElement('w:bottom')
        bottom.set(qn('w:val'), 'single')
        bottom.set(qn('w:sz'),  '6')
        bottom.set(qn('w:space'), '1')
        bottom.set(qn('w:color'), '004680')
        pBdr.append(bottom)
        pPr.append(pBdr)
    return p

def add_body(text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(4)
    for run in p.runs:
        set_font(run, size=11)
    return p

def add_table_from_md(lines):
    # Parse markdown table
    rows = []
    for line in lines:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-| :") for c in cells):
                rows.append(cells)
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, cell_text in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = cell_text
            for para in cell.paragraphs:
                for run in para.runs:
                    set_font(run, size=10, bold=(i==0))
                    if i == 0:
                        run.font.color.rgb = RGBColor(255,255,255)
            if i == 0:
                # Header shading
                tc = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement('w:shd')
                shd.set(qn('w:val'),   'clear')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:fill'),  '004680')
                tcPr.append(shd)
    doc.add_paragraph()

# ── Title page ────────────────────────────────────────────────────────────────
doc.add_paragraph()
title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title_p.add_run("Technical Report")
set_font(run, size=24, bold=True, color=(0,70,127))

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub_p.add_run("PSCDL 2026 Challenge")
set_font(run, size=16, bold=False, color=(54,96,146))

info_p = doc.add_paragraph()
info_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info_p.add_run("Persistent Scene Change Detection Pipeline")
set_font(run, size=13, color=(89,89,89))

doc.add_paragraph()
team_p = doc.add_paragraph()
team_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = team_p.add_run(f"Team: {TEAM_NAME}")
set_font(run, size=12, bold=True)

org_p = doc.add_paragraph()
org_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = org_p.add_run("Participant: Shiv Patel")
set_font(run, size=11, color=(89,89,89))

doc.add_page_break()

# ── Parse and render technical_report.md ──────────────────────────────────────
with open("technical_report.md", encoding="utf-8") as f:
    lines = f.readlines()

i = 0
table_lines = []
in_table = False

while i < len(lines):
    line = lines[i].rstrip()

    # Table handling
    if line.startswith("|"):
        table_lines.append(line)
        i += 1
        continue
    else:
        if table_lines:
            add_table_from_md(table_lines)
            table_lines = []

    if line.startswith("# "):
        add_heading(line[2:].strip(), 1)
    elif line.startswith("## "):
        add_heading(line[3:].strip(), 2)
    elif line.startswith("### "):
        add_heading(line[4:].strip(), 3)
    elif line.startswith("```"):
        # Code block — collect until closing ```
        code = []
        i += 1
        while i < len(lines) and not lines[i].rstrip().startswith("```"):
            code.append(lines[i].rstrip())
            i += 1
        p = doc.add_paragraph("\n".join(code))
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.space_after = Pt(6)
        for run in p.runs:
            run.font.name = "Courier New"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0,0,0)
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'),   'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'),  'F2F2F2')
        p._p.get_or_add_pPr().append(shd)
    elif line.startswith("- "):
        p = doc.add_paragraph(style='List Bullet')
        run = p.add_run(line[2:].strip())
        set_font(run, size=11)
    elif line.strip() == "" or line.strip() == "---":
        pass
    else:
        # Normal paragraph — handle inline bold **text**
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        parts = re.split(r'(\*\*.*?\*\*)', line)
        for part in parts:
            if part.startswith("**") and part.endswith("**"):
                run = p.add_run(part[2:-2])
                set_font(run, size=11, bold=True)
            else:
                run = p.add_run(part)
                set_font(run, size=11)

    i += 1

if table_lines:
    add_table_from_md(table_lines)

# ── Save ──────────────────────────────────────────────────────────────────────
out = f"{TEAM_NAME}_PSCDL2026_Report.docx"
doc.save(out)
print(f"Report saved: {out}")
