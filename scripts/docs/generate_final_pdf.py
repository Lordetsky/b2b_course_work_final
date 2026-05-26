"""Generate the final-report PDF from reports/final_report.md.

Pure Python: uses fpdf2 + a small Markdown subset rendering, no system deps
(no pandoc / LaTeX / weasyprint required). This intentionally renders only
the constructs actually used in the final report:

  * headings (#, ##, ###)
  * paragraphs
  * code blocks (```)
  * inline code (`...`)
  * bold (**...**)
  * italic (*...*)
  * unordered lists (-)
  * ordered lists (1. 2. 3.)
  * tables (| col | col |)
  * horizontal rules (---)
  * markdown links [text](url) — link target stripped, text rendered

Output: ``reports/final_report.pdf`` (relative to repo root).

Usage:
    python scripts/docs/generate_final_pdf.py
"""
from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_MD = REPO_ROOT / "reports" / "final_report.md"
OUT_PDF = REPO_ROOT / "reports" / "final_report.pdf"

PAGE_W = 210  # A4 width in mm
PAGE_H = 297
MARGIN = 18
USABLE_W = PAGE_W - 2 * MARGIN

# Try to load a Unicode font; fall back to core Helvetica (no cyrillic) if absent.
_FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]
_BOLD_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    Path("/Library/Fonts/Arial Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]
_MONO_CANDIDATES = [
    Path("/System/Library/Fonts/Menlo.ttc"),
    Path("/System/Library/Fonts/Supplemental/Andale Mono.ttf"),
    Path("/Library/Fonts/Menlo.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    Path("/usr/share/fonts/dejavu/DejaVuSansMono.ttf"),
]


def _find_font() -> tuple[Path | None, Path | None, Path | None]:
    regular = next((p for p in _FONT_CANDIDATES if p.exists()), None)
    bold = next((p for p in _BOLD_CANDIDATES if p.exists()), None)
    mono = next((p for p in _MONO_CANDIDATES if p.exists()), None)
    return regular, bold, mono


class ReportPDF(FPDF):
    def __init__(self) -> None:
        super().__init__(format="A4", unit="mm")
        self.set_margins(MARGIN, MARGIN, MARGIN)
        self.set_auto_page_break(True, margin=MARGIN)
        self.alias_nb_pages()
        regular, bold, mono = _find_font()
        self._has_unicode = bool(regular)
        if regular:
            self.add_font("Body", "", str(regular))
            self.add_font("Body", "B", str(bold or regular))
            self.add_font("Body", "I", str(regular))
            self.add_font("Body", "BI", str(bold or regular))
            self._font = "Body"
        else:
            self._font = "Helvetica"  # cyrillic will look wrong but won't crash
        if mono:
            self.add_font("Mono", "", str(mono))
            self._mono = "Mono"
        else:
            self._mono = "Courier"  # core PDF font, no Unicode

    def header(self):
        if self.page_no() == 1:
            return
        self.set_y(8)
        self.set_font(self._font, "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            5,
            "B2B Procurement Copilot — итоговый отчёт",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="R",
        )

    def footer(self):
        self.set_y(-12)
        self.set_font(self._font, "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, f"Страница {self.page_no()} из {{nb}}", align="C")


# ---------------------------------------------------------------------------
# Inline parsing
# ---------------------------------------------------------------------------


_RE_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_RE_ITALIC = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_RE_CODE = re.compile(r"`([^`]+)`")
_RE_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _strip_links(text: str) -> str:
    return _RE_LINK.sub(r"\1", text)


def _render_inline(pdf: ReportPDF, text: str, font_size: int = 10) -> None:
    """Render a single paragraph supporting **bold**, *italic*, `code`, links."""
    text = _strip_links(text)
    # Tokenize: find every styled segment.
    tokens: list[tuple[str, str]] = []
    pos = 0
    pattern = re.compile(
        r"\*\*(?P<bold>[^*]+)\*\*"
        r"|(?<!\*)\*(?P<italic>[^*]+)\*(?!\*)"
        r"|`(?P<code>[^`]+)`"
    )
    for m in pattern.finditer(text):
        if m.start() > pos:
            tokens.append(("plain", text[pos : m.start()]))
        if m.group("bold") is not None:
            tokens.append(("bold", m.group("bold")))
        elif m.group("italic") is not None:
            tokens.append(("italic", m.group("italic")))
        elif m.group("code") is not None:
            tokens.append(("code", m.group("code")))
        pos = m.end()
    if pos < len(text):
        tokens.append(("plain", text[pos:]))

    line_h = font_size * 0.45
    pdf.set_font(pdf._font, "", font_size)
    for kind, content in tokens:
        if kind == "bold":
            pdf.set_font(pdf._font, "B", font_size)
        elif kind == "italic":
            pdf.set_font(pdf._font, "I", font_size)
        elif kind == "code":
            pdf.set_font(pdf._mono, "", font_size - 1)
        else:
            pdf.set_font(pdf._font, "", font_size)
        pdf.write(line_h, content)
    pdf.ln(line_h * 1.2)


# ---------------------------------------------------------------------------
# Block parsing
# ---------------------------------------------------------------------------


def _parse_lines(md_text: str) -> list[str]:
    # Drop YAML frontmatter if present.
    if md_text.startswith("---\n"):
        end = md_text.find("\n---\n", 4)
        if end != -1:
            md_text = md_text[end + 5 :]
    return md_text.splitlines()


def _render(pdf: ReportPDF, lines: list[str]) -> None:
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Horizontal rule
        if stripped == "---":
            pdf.ln(2)
            y = pdf.get_y()
            pdf.set_draw_color(180, 180, 180)
            pdf.line(MARGIN, y, PAGE_W - MARGIN, y)
            pdf.ln(2)
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            j = i + 1
            code_lines: list[str] = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                code_lines.append(lines[j])
                j += 1
            pdf.set_font(pdf._mono, "", 8)
            pdf.set_fill_color(240, 240, 245)
            pdf.set_text_color(20, 20, 60)
            for cl in code_lines:
                pdf.cell(USABLE_W, 4, cl[:140], fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(2)
            i = j + 1
            continue

        # Headings
        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            text = h_match.group(2)
            sizes = {1: 18, 2: 14, 3: 12, 4: 11}
            spacings = {1: 6, 2: 4, 3: 3, 4: 2}
            pdf.ln(spacings[level])
            pdf.set_font(pdf._font, "B", sizes[level])
            colors = {1: (50, 50, 130), 2: (80, 80, 160), 3: (110, 110, 180), 4: (140, 140, 200)}
            pdf.set_text_color(*colors[level])
            pdf.multi_cell(USABLE_W, sizes[level] * 0.5, _strip_links(text))
            pdf.set_text_color(0, 0, 0)
            if level == 1:
                pdf.set_draw_color(100, 100, 180)
                y = pdf.get_y()
                pdf.line(MARGIN, y, PAGE_W - MARGIN, y)
                pdf.ln(2)
            i += 1
            continue

        # Table — detect by | at start
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            sep = lines[i + 1].strip()
            if re.match(r"^\|[\s\-:|]+\|$", sep):
                # Yes, this is a table.
                j = i + 2
                header_cells = [c.strip() for c in stripped.strip("|").split("|")]
                rows: list[list[str]] = []
                while j < len(lines) and lines[j].strip().startswith("|"):
                    row_cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                    rows.append(row_cells)
                    j += 1
                _render_table(pdf, header_cells, rows)
                pdf.ln(2)
                i = j
                continue

        # Unordered list
        if re.match(r"^\s*[-*]\s+", line):
            j = i
            items: list[str] = []
            while j < len(lines) and re.match(r"^\s*[-*]\s+", lines[j]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[j]).rstrip())
                j += 1
            pdf.set_font(pdf._font, "", 10)
            for item in items:
                pdf.set_x(MARGIN + 4)
                pdf.cell(4, 5, "•")
                pdf.set_x(MARGIN + 9)
                _render_inline(pdf, item, font_size=10)
            pdf.ln(1)
            i = j
            continue

        # Ordered list
        if re.match(r"^\s*\d+\.\s+", line):
            j = i
            items = []
            while j < len(lines) and re.match(r"^\s*\d+\.\s+", lines[j]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[j]).rstrip())
                j += 1
            pdf.set_font(pdf._font, "", 10)
            for idx, item in enumerate(items, 1):
                pdf.set_x(MARGIN + 4)
                pdf.cell(6, 5, f"{idx}.")
                pdf.set_x(MARGIN + 11)
                _render_inline(pdf, item, font_size=10)
            pdf.ln(1)
            i = j
            continue

        # Blank line
        if not stripped:
            pdf.ln(2)
            i += 1
            continue

        # Plain paragraph: join until blank line or block marker
        para_lines = [stripped]
        j = i + 1
        while j < len(lines):
            nxt = lines[j].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("|")
                or re.match(r"^\s*[-*]\s+", lines[j])
                or re.match(r"^\s*\d+\.\s+", lines[j])
                or nxt == "---"
            ):
                break
            para_lines.append(nxt)
            j += 1
        _render_inline(pdf, " ".join(para_lines), font_size=10)
        pdf.ln(1)
        i = j


def _render_table(pdf: ReportPDF, header: list[str], rows: list[list[str]]) -> None:
    n_cols = len(header)
    if n_cols == 0:
        return
    col_w = USABLE_W / n_cols
    pdf.set_font(pdf._font, "B", 9)
    pdf.set_fill_color(230, 230, 245)
    pdf.set_text_color(0, 0, 0)
    line_h = 6
    for cell in header:
        pdf.cell(col_w, line_h, _strip_links(cell)[:60], border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font(pdf._font, "", 8)
    fill = False
    for row in rows:
        # Pad / trim to n_cols
        cells = (row + [""] * n_cols)[:n_cols]
        pdf.set_fill_color(247, 247, 252) if fill else pdf.set_fill_color(255, 255, 255)
        for cell in cells:
            pdf.cell(col_w, line_h, _strip_links(cell)[:60], border=1, fill=True, align="L")
        pdf.ln()
        fill = not fill


def main() -> None:
    md_text = SRC_MD.read_text(encoding="utf-8")
    pdf = ReportPDF()
    pdf.add_page()
    _render(pdf, _parse_lines(md_text))
    pdf.output(str(OUT_PDF))
    print(f"Saved: {OUT_PDF.relative_to(REPO_ROOT)}  ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
