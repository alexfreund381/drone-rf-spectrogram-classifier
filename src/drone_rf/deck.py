"""Build the presentation deck ``docs/presentation/drone_rf_deck.pptx`` as a native PowerPoint file.

The look is "Lecture Light": white slides, one blue accent rule under the headline, Calibri for text
and Consolas for class names, a blue VALIDATION pill and a vermillion TEST pill. Colours and fonts
live in the theme, decoration lives on the slide master, and every slide uses a named layout.

Sources, so the deck and the repository never disagree:

- slide titles and speaker notes are read from ``docs/presentation/PRESENTATION_NOTES.md`` when the
  deck is built;
- figures are read from ``artifacts/figures/``;
- every number written on a slide is copied from PRESENTATION_NOTES.md (``tests/test_deck.py`` checks
  that each number on a slide also appears in that file).

Run ``python -m drone_rf.cli deck`` from the repository root.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

NOTES_REL = Path("docs/presentation/PRESENTATION_NOTES.md")
FIGURES_REL = Path("artifacts/figures")
DEFAULT_OUT_REL = Path("docs/presentation/drone_rf_deck.pptx")

# ------------------------------------------------------------------------------------------- look --
INK, BODY, MUTED, RULE = "1B1F24", "374151", "6B7280", "D9DDE3"
BLUE, VERMILLION, ORANGE, GREEN, SKY, GREY = "1F5FAD", "D55E00", "E69F00", "009E73", "56B4E9", "6B7280"
PANEL, TEST_TINT, ERR_TINT, OK_TINT = "F2F4F7", "FBEBE1", "FDF1D8", "E8EEF7"
VAL_COLOR, TEST_COLOR = BLUE, VERMILLION
THEME_COLORS = dict(
    dk1=INK, lt1="FFFFFF", dk2="1F3A5F", lt2=PANEL, accent1=BLUE, accent2=ORANGE, accent3=GREEN,
    accent4=VERMILLION, accent5=SKY, accent6=GREY, hlink=BLUE, folHlink=GREY,
)
FONT, MONO = "Calibri", "Consolas"
SLIDE_W_EMU, SLIDE_H_EMU = 12192000, 6858000  # 16:9, 13.333 x 7.5 inches
X0, CW = 0.6, 12.13  # content left edge and width (inches)
Y0 = 1.95  # content top, below the headline and its accent rule
TEST_DATE = "2026-12-10"

SECTIONS = {
    1: "1 · Problem and data",
    2: "2 · Making the experiment trustworthy",
    3: "3 · Models, training and tuning",
    4: "4 · Results, errors, limits, demo",
}

# Layouts kept on the master, in order. Repurposed from python-pptx's default template.
LAYOUTS = {
    "Title Slide": "Title Slide",
    "Title and Content": "Title and Content",
    "Two Columns": "Two Content",
    "Title Only": "Title Only",
    "Figure": "Picture with Caption",
    "Two Figures": "Comparison",
    "Table": "Content with Caption",
    "Diagram": "Title and Vertical Text",
    "Closing": "Vertical Title and Text",
}


# ------------------------------------------------------------------------------- notes parsing --
@dataclass
class SlideNotes:
    """One ``## Slide <key>: <title>`` block of PRESENTATION_NOTES.md."""

    key: str
    title: str
    fields: dict[str, str] = field(default_factory=dict)
    handoff: str | None = None

    def get(self, name: str) -> str | None:
        return self.fields.get(name)


_FIELD_NAMES = (
    ("the one thing the audience should remember", "remember"),
    ("say", "say"),
    ("likely question", "question"),
    ("evidence", "evidence"),
    ("on the slide", "on_slide"),
    ("visual", "visual"),
    ("backup", "backup"),
    ("terms", "terms"),
    ("numbers", "numbers"),
)


def parse_notes(text: str) -> dict[str, SlideNotes]:
    """Split PRESENTATION_NOTES.md into slide blocks keyed by slide number (``"1"``, ``"12a"``…).

    Within a block, each paragraph that starts with a bold label (``**Say:**``) becomes a field;
    ``*Handoff:*`` paragraphs become the handoff sentence. Raises ``ValueError`` if no slide is found.
    """
    slides: dict[str, SlideNotes] = {}
    current: SlideNotes | None = None
    para: list[str] = []

    def flush() -> None:
        if current is None or not para:
            para.clear()
            return
        block = "\n".join(para).strip()
        para.clear()
        if block.startswith("*Handoff:*"):
            current.handoff = block[len("*Handoff:*"):].strip()
            return
        m = re.match(r"^\*\*([^*]+?):\*\*\s*(.*)$", block, re.S)
        if not m:
            return
        label = m.group(1).strip().lower()
        for prefix, name in _FIELD_NAMES:
            if label.startswith(prefix) and name not in current.fields:
                current.fields[name] = m.group(2).strip()
                break

    for line in text.splitlines():
        head = re.match(r"^## Slide (\w+): (.+?)\s*$", line)
        if head:
            flush()
            current = SlideNotes(head.group(1), head.group(2))
            slides[current.key] = current
            continue
        if line.startswith("## ") or line.strip() == "---":
            flush()
            current = None
            continue
        if line.strip():
            para.append(line)
        else:
            flush()
    flush()
    if not slides:
        raise ValueError("no '## Slide <n>: <title>' blocks found in the presentation notes")
    return slides


def plain(text: str) -> str:
    """Strip Markdown emphasis and code marks so the text reads cleanly in PowerPoint's notes pane."""
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"\n(?!\s*[-*] )", " ", text)  # unwrap Markdown line breaks; keep bullet lines
    return re.sub(r"(?<![\w*])\*(\S[^*\n]*?)\*(?![\w*])", r"\1", text)


NO_SAY = (
    "[No spoken text for this slide in PRESENTATION_NOTES.md yet. Talk through what is on the slide; "
    "the team writes the script in the notes file and rebuilds the deck.]"
)


def speaker_notes(n: SlideNotes, deck_notes: list[str]) -> str:
    """Compose the speaker notes: Say text verbatim, then remember / likely question with its answer / handoff.

    Only things to say go into the notes (team decision, 2026-12-12): no file paths, evidence tags or builder
    remarks. ``deck_notes`` is accepted for compatibility and ignored; evidence stays in the notes file.
    """
    parts: list[str] = []
    say = n.get("say")
    if say:
        parts.append(plain(say))
    else:
        parts.append(NO_SAY)
        if n.get("on_slide"):
            parts.append("On the slide (from the notes file):\n" + plain(n.get("on_slide")))
    for name, label in (("remember", "Remember"), ("question", "Likely question"), ("terms", "Terms on this slide"),
                        ("backup", "Backup if the live demo is not possible")):
        if n.get(name):
            parts.append(f"{label}: {plain(n.get(name))}")
    if n.handoff:
        parts.append(f"Handoff: {plain(n.handoff)}")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- pptx primitives --
def _pptx():
    """Import python-pptx lazily so the rest of the package works without it."""
    try:
        import pptx  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
        raise SystemExit("python-pptx is needed for the deck: pip install -e '.[deck]'") from exc
    from pptx import Presentation
    from pptx.util import Emu, Inches, Pt

    return Presentation, Emu, Inches, Pt


def _rgb(h: str):
    from pptx.dml.color import RGBColor

    return RGBColor.from_string(h)


def _qn(tag: str) -> str:
    from pptx.oxml.ns import qn

    return qn(tag)


def _in(x: float):
    from pptx.util import Inches

    return Inches(x)


def add_box(slide, left, top, width, height, fill=None, line=None, line_w=1.0, shape=None, radius=None,
            dash=False):
    """Rectangle (or another autoshape) with a flat fill and no theme style; returns the shape."""
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Pt

    shape = shape or MSO_SHAPE.RECTANGLE
    s = slide.shapes.add_shape(shape, _in(left), _in(top), _in(width), _in(height))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = _rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = _rgb(line)
        s.line.width = Pt(line_w)
        if dash:
            s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        s.line.fill.background()
    style = s._element.find(_qn("p:style"))
    if style is not None:
        s._element.remove(style)
    if radius is not None:
        s.adjustments[0] = radius
    tf = s.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    return s


Run = tuple  # (text, {"size":…, "color":…, "bold":…, "font":…, "italic":…})


def add_text(slide, left, top, width, height, paragraphs, size=16, color=BODY, bold=False, font=None,
             align="l", anchor="t", italic=False, spacing=None, shape=None):
    """Text box (or text inside ``shape``) with no margins.

    ``paragraphs`` is a string, a list of strings (one per paragraph), or a list of lists of runs
    ``(text, overrides)`` for mixed formatting inside a paragraph.
    """
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Pt

    if shape is None:
        shape = slide.shapes.add_textbox(_in(left), _in(top), _in(width), _in(height))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing:
            p.space_after = Pt(spacing)
        runs = [(para, {})] if isinstance(para, str) else para
        for text, over in runs:
            r = p.add_run()
            r.text = text
            f = r.font
            f.size = Pt(over.get("size", size))
            f.bold = over.get("bold", bold)
            f.italic = over.get("italic", italic)
            f.color.rgb = _rgb(over.get("color", color))
            name = over.get("font", font)
            if name:
                f.name = name
    return shape


def pill(slide, left, top, text, color, height=0.32, size=11):
    """Rounded VALIDATION/TEST marker; returns its right edge (inches)."""
    from pptx.enum.shapes import MSO_SHAPE

    width = 0.3 + 0.083 * len(text)
    s = add_box(slide, left, top, width, height, fill=color, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    add_text(slide, 0, 0, 0, 0, [[(text, {})]], size=size, color="FFFFFF", bold=True, align="c", anchor="m",
             shape=s)
    return left + width


def val_pill(slide, left, top, text="VALIDATION"):
    return pill(slide, left, top, text, VAL_COLOR)


def test_pill(slide, left, top, text=f"TEST · evaluated once {TEST_DATE}"):
    return pill(slide, left, top, text, TEST_COLOR)


def picture_fit(slide, path: Path, left, top, width, height, align="c"):
    """Insert an image at its native aspect ratio, as large as fits the box; never cropped or stretched."""
    iw, ih = Image.open(path).size
    scale = min(width / iw, height / ih)
    pw, ph = iw * scale, ih * scale
    x = left + (width - pw) / 2 if align == "c" else left
    pic = slide.shapes.add_picture(str(path), _in(x), _in(top + (height - ph) / 2), _in(pw), _in(ph))
    return pic


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.75, head=True):
    """Straight connector with an optional triangle arrowhead at (x2, y2)."""
    from lxml import etree
    from pptx.enum.shapes import MSO_CONNECTOR
    from pptx.util import Pt

    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, _in(x1), _in(y1), _in(x2), _in(y2))
    c.line.color.rgb = _rgb(color)
    c.line.width = Pt(width)
    style = c._element.find(_qn("p:style"))
    if style is not None:
        c._element.remove(style)
    if head:
        ln = c._element.spPr.find(_qn("a:ln"))
        etree.SubElement(ln, _qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def placeholder_frame(slide, left, top, width, height, what):
    """Dashed frame marking a figure the notes file lists as TO CREATE; never a fake figure."""
    s = add_box(slide, left, top, width, height, line="B8BEC8", line_w=1.25, dash=True)
    add_text(slide, 0, 0, 0, 0, [[("Figure to add", {"bold": True, "color": MUTED})], what], size=13,
             color=MUTED, align="c", anchor="m", shape=s)
    s.text_frame.margin_left = s.text_frame.margin_right = _in(0.25)
    return s


def set_cell(cell, text, size=15, color=BODY, bold=False, fill=None, align="l", font=None):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Pt

    cell.text = ""
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
    runs = [(text, {})] if isinstance(text, str) else text
    for t, over in runs:
        r = p.add_run()
        r.text = t
        r.font.size = Pt(over.get("size", size))
        r.font.bold = over.get("bold", bold)
        r.font.color.rgb = _rgb(over.get("color", color))
        if over.get("font", font):
            r.font.name = over.get("font", font)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = cell.margin_right = _in(0.1)
    cell.margin_top = cell.margin_bottom = _in(0.03)
    if fill:
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(fill)
    else:
        cell.fill.background()


def _cell_border(cell, side: str, color: str | None, width_pt: float = 0.75):
    """Set one border (``L``, ``R``, ``T``, ``B``) of a table cell; ``color=None`` removes it."""
    from lxml import etree

    tcPr = cell._tc.get_or_add_tcPr()
    tag = _qn(f"a:ln{side}")
    for old in tcPr.findall(tag):
        tcPr.remove(old)
    ln = etree.Element(tag, w=str(int(width_pt * 12700)))
    if color:
        fill = etree.SubElement(ln, _qn("a:solidFill"))
        etree.SubElement(fill, _qn("a:srgbClr"), val=color)
    else:
        etree.SubElement(ln, _qn("a:noFill"))
    # schema order inside tcPr: lnL, lnR, lnT, lnB, ..., fill
    order = ["lnL", "lnR", "lnT", "lnB"]
    pos = 0
    for child in tcPr:
        name = etree.QName(child).localname
        if name in order and order.index(name) < order.index(f"ln{side}"):
            pos += 1
    tcPr.insert(pos, ln)


def add_table(slide, left, top, width, rows, col_widths, row_h=0.4, header=True, size=15,
              tints: dict[int, str] | None = None, aligns: list[str] | None = None, bold_rows=()):
    """Native PowerPoint table: header row with a dark rule, light horizontal rules, optional row tints.

    ``rows`` is a list of lists of cell texts (strings or run lists). Returns the table shape.
    """
    n_rows, n_cols = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n_rows, n_cols, _in(left), _in(top), _in(width), _in(row_h * n_rows))
    tbl_el = gf._element.graphic.graphicData.tbl
    tbl_pr = tbl_el.tblPr
    for attr in ("firstRow", "bandRow", "firstCol", "lastRow", "lastCol", "bandCol"):
        tbl_pr.set(attr, "0")
    style = tbl_pr.find(_qn("a:tableStyleId"))
    if style is not None:
        style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    table = gf.table
    total = sum(col_widths)
    for j, w in enumerate(col_widths):
        table.columns[j].width = _in(width * w / total)
    for i in range(n_rows):
        table.rows[i].height = _in(row_h)
    aligns = aligns or ["l"] + ["r"] * (n_cols - 1)
    tints = tints or {}
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            is_head = header and i == 0
            set_cell(cell, text, size=size - 1 if is_head else size, color=INK if is_head or i in bold_rows else BODY,
                     bold=is_head or i in bold_rows, fill=tints.get(i), align=aligns[j])
            for side in ("L", "R"):
                _cell_border(cell, side, None)
            _cell_border(cell, "T", INK if is_head else None, 1.25)
            _cell_border(cell, "B", INK if is_head else RULE, 1.25 if is_head else 0.75)
    return gf


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------- theme and master --
def _set_theme(prs) -> None:
    from lxml import etree
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT

    theme_part = prs.slide_master.part.part_related_by(RT.THEME)
    root = etree.fromstring(theme_part.blob)
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    root.set("name", "Lecture Light")
    cs = root.find(".//a:clrScheme", ns)
    cs.set("name", "Lecture Light")
    for key, val in THEME_COLORS.items():
        el = cs.find(f"a:{key}", ns)
        for c in list(el):
            el.remove(c)
        etree.SubElement(el, _qn("a:srgbClr")).set("val", val)
    fs = root.find(".//a:fontScheme", ns)
    fs.set("name", "Lecture Light")
    fs.find("a:majorFont/a:latin", ns).set("typeface", FONT)
    fs.find("a:minorFont/a:latin", ns).set("typeface", FONT)
    theme_part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _widen(prs) -> None:
    """python-pptx's default template is 4:3; stretch the master and layouts horizontally to 16:9."""
    from pptx.util import Emu

    fx = SLIDE_W_EMU / prs.slide_width
    prs.slide_width, prs.slide_height = Emu(SLIDE_W_EMU), Emu(SLIDE_H_EMU)
    for owner in [prs.slide_master, *prs.slide_layouts]:
        for sh in owner.shapes:
            xfrm = sh._element.spPr.find(_qn("a:xfrm"))
            if xfrm is not None:
                off, ext = xfrm.find(_qn("a:off")), xfrm.find(_qn("a:ext"))
                off.set("x", str(int(int(off.get("x")) * fx)))
                ext.set("cx", str(int(int(ext.get("cx")) * fx)))


def _solid(rpr, color: str) -> None:
    from lxml import etree

    for c in rpr.findall(_qn("a:solidFill")):
        rpr.remove(c)
    sf = etree.Element(_qn("a:solidFill"))
    etree.SubElement(sf, _qn("a:srgbClr")).set("val", color)
    rpr.insert(0, sf)


def _place(shape, left, top, width, height) -> None:
    shape.left, shape.top, shape.width, shape.height = _in(left), _in(top), _in(width), _in(height)


def _ph(owner, idx: int):
    for s in owner.placeholders:
        if s.placeholder_format.idx == idx:
            return s
    raise KeyError(idx)


def _ph_type(shape) -> str | None:
    ph = shape._element.find(".//" + _qn("p:ph"))
    return None if ph is None else ph.get("type", "body" if ph.get("idx") else None)


def _list_style(shape, size: int, color: str, align: str) -> None:
    """Give a master placeholder its own level-1 text style (size, colour, alignment)."""
    from lxml import etree

    body = shape._element.find(_qn("p:txBody"))
    lst = body.find(_qn("a:lstStyle"))
    for c in list(lst):
        lst.remove(c)
    lvl = etree.SubElement(lst, _qn("a:lvl1pPr"), algn=align)
    rpr = etree.SubElement(lvl, _qn("a:defRPr"), sz=str(size * 100))
    _solid(rpr, color)


def _move_to(owner, shape) -> None:
    """Move a shape built on a scratch slide onto a master/layout, behind the placeholders."""
    el = shape._element
    el.getparent().remove(el)
    owner.shapes._spTree.insert(2, el)


def _style_master(prs) -> None:
    from pptx.enum.text import MSO_ANCHOR

    m = prs.slide_master
    m.background.fill.solid()
    m.background.fill.fore_color.rgb = _rgb("FFFFFF")
    tx = m._element.find(_qn("p:txStyles"))
    t = tx.find(_qn("p:titleStyle")).find(_qn("a:lvl1pPr"))
    t.set("algn", "l")
    rpr = t.find(_qn("a:defRPr"))
    rpr.set("sz", "3000")
    rpr.set("b", "1")
    _solid(rpr, INK)
    body = tx.find(_qn("p:bodyStyle"))
    for lvl, size in zip(range(1, 6), (22, 20, 18, 16, 16), strict=True):
        r = body.find(_qn(f"a:lvl{lvl}pPr")).find(_qn("a:defRPr"))
        r.set("sz", str(size * 100))
        _solid(r, BODY)
    _place(_ph(m, 0), X0, 0.35, CW, 1.15)
    _ph(m, 0).text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    _ph(m, 0).text_frame.margin_left = _ph(m, 0).text_frame.margin_right = 0
    _place(_ph(m, 1), X0, Y0, CW, 4.85)
    for s in list(m.placeholders):
        kind = _ph_type(s)
        if kind == "dt":
            s._element.getparent().remove(s._element)
        elif kind == "ftr":
            _place(s, X0, 7.08, 6.2, 0.3)
            _list_style(s, 11, MUTED, "l")
        elif kind == "sldNum":
            _place(s, 11.73, 7.08, 1.0, 0.3)
            _list_style(s, 11, MUTED, "r")


def _set_name(layout, name: str) -> None:
    layout._element.find(_qn("p:cSld")).set("name", name)


def _prepare_layouts(prs) -> None:
    """Keep the named layouts in LAYOUTS, give them clean placeholders, and put decoration on master/layouts.

    The default template's layouts carry their own title sizes and even vertical text, so every layout
    other than Title Slide gets fresh copies of the plain Title Only title, footer and slide-number
    placeholders (and, for the text layouts, of the Title and Content body placeholder).
    """
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Pt

    by_name = {lo.name: lo for lo in prs.slide_layouts}
    scratch = prs.slides.add_slide(by_name["Blank"])
    m = prs.slide_master
    _move_to(m, add_box(scratch, X0, 1.58, 1.2, 0.06, fill=BLUE))  # accent rule under the headline

    keep = set(LAYOUTS.values()) | {"Blank"}  # Blank goes once the scratch slide is gone
    for lo in list(prs.slide_layouts):
        if lo.name not in keep:
            prs.slide_layouts.remove(lo)

    def strip_xfrm(el):
        xfrm = el.find(_qn("p:spPr")).find(_qn("a:xfrm"))
        if xfrm is not None:
            el.find(_qn("p:spPr")).remove(xfrm)  # inherit the master position
        return el

    def placeholders(lo):
        return {(_ph_type(s), s.placeholder_format.idx): s._element for s in lo.placeholders}

    plain_ph = {k: strip_xfrm(copy.deepcopy(e)) for k, e in placeholders(by_name["Title Only"]).items()
                if k[0] in ("title", "ftr", "sldNum")}
    body_ph = strip_xfrm(copy.deepcopy(placeholders(by_name["Title and Content"])[("body", 1)]))

    for new, old in LAYOUTS.items():
        lo = by_name[old]
        _set_name(lo, new)
        if new == "Title Slide":
            continue
        tree = lo.shapes._spTree
        for s in list(lo.placeholders):
            tree.remove(s._element)
        fresh = [copy.deepcopy(e) for e in plain_ph.values()]
        if new == "Title and Content":
            fresh.append(copy.deepcopy(body_ph))
        if new == "Two Columns":
            for idx in (1, 2):
                el = copy.deepcopy(body_ph)
                el.find(".//" + _qn("p:ph")).set("idx", str(idx))
                fresh.append(el)
        for el in fresh:
            tree.append(el)
        for i, el in enumerate(tree.iter(_qn("p:cNvPr")), start=2):
            el.set("id", str(i))
        if new == "Two Columns":
            for idx, left in ((1, X0), (2, X0 + CW / 2 + 0.2)):
                _place(_ph(lo, idx), left, Y0 + 0.6, CW / 2 - 0.2, 4.25)

    ts = by_name["Title Slide"]
    ts._element.set("showMasterSp", "0")
    for s in list(ts.placeholders):
        if _ph_type(s) in ("dt", "ftr", "sldNum"):
            s._element.getparent().remove(s._element)
    _place(_ph(ts, 0), 0.8, 1.2, 6.6, 2.9)
    _place(_ph(ts, 1), 0.8, 4.35, 6.6, 1.3)
    _ph(ts, 0).text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    _ph(ts, 0).text_frame.paragraphs[0].font.size = Pt(40)
    _move_to(ts, add_box(scratch, 0.8, 4.18, 1.2, 0.06, fill=BLUE))
    _move_to(ts, add_box(scratch, 7.9, 0, 5.433, 7.5, fill=PANEL))

    _move_to(by_name["Vertical Title and Text"], add_box(scratch, 0, 6.2, 13.333, 0.8, fill=PANEL))

    # drop the scratch slide and the Blank layout it used
    sld_ids = prs.slides._sldIdLst
    prs.part.drop_rel(sld_ids[-1].get(_qn("r:id")))
    sld_ids.remove(sld_ids[-1])
    prs.slide_layouts.remove(by_name["Blank"])


def layout(prs, name: str):
    for lo in prs.slide_layouts:
        if lo.name == name:
            return lo
    raise KeyError(f"layout {name!r} not on the master")


# --------------------------------------------------------------------------------- slide frame --
def _new_slide(prs, layout_name: str, title: str):
    s = prs.slides.add_slide(layout(prs, layout_name))
    s.shapes.title.text = title
    return s


def _drop_empty_placeholders(slide) -> None:
    for s in list(slide.placeholders):
        if s.placeholder_format.idx != 0 and s.has_text_frame and not s.text_frame.text.strip():
            s._element.getparent().remove(s._element)


def _bullets(ph, items: list, size: int = 18) -> None:
    """Fill a body placeholder; each item is a string or a run list; ``(level, item)`` indents."""
    from pptx.util import Pt

    tf = ph.text_frame
    tf.clear()
    for i, item in enumerate(items):
        level, item = item if isinstance(item, tuple) and isinstance(item[0], int) else (0, item)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.space_after = Pt(8)
        runs = [(item, {})] if isinstance(item, str) else item
        for text, over in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(over.get("size", size - 2 * level))
            if "color" in over:
                r.font.color.rgb = _rgb(over["color"])
            if "bold" in over:
                r.font.bold = over["bold"]
            if "font" in over:
                r.font.name = over["font"]


def takeaway(slide, top, height, paragraphs, bar=BLUE, size=16):
    """Light panel with a coloured left bar: the one sentence to remember."""
    add_box(slide, X0, top, CW, height, fill=PANEL)
    add_box(slide, X0, top, 0.08, height, fill=bar)
    add_text(slide, X0 + 0.3, top, CW - 0.5, height, paragraphs, size=size, color=INK, anchor="m")


def stat_card(slide, left, top, width, height, number, label, color=BLUE, number_size=30, label_size=14):
    add_box(slide, left, top, width, height, fill=PANEL)
    add_box(slide, left, top, width, 0.06, fill=color)
    add_text(slide, left + 0.25, top + 0.22, width - 0.5, 0.6, number, size=number_size, color=color, bold=True)
    add_text(slide, left + 0.25, top + 0.22 + number_size / 72 * 1.25, width - 0.5,
             height - 0.4 - number_size / 72 * 1.25, label, size=label_size, color=BODY)


# ------------------------------------------------------------------------------------- figures --
def gallery_thumbnails(path: Path) -> list[Image.Image]:
    """Cut the framed thumbnails out of an error-gallery figure, top row first, left to right."""
    from scipy import ndimage

    a = np.asarray(Image.open(path).convert("L"))
    labels, _ = ndimage.label(a < 60)
    boxes = []
    for sl in ndimage.find_objects(labels):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h > 80 and w > 80 and abs(h - w) <= 4:
            boxes.append((sl[0].start, sl[1].start, sl[0].stop, sl[1].stop))
    boxes.sort(key=lambda b: (round(b[0] / 20), b[1]))
    rgb = Image.open(path).convert("RGB")
    return [rgb.crop((x0 + 2, y0 + 2, x1 - 2, y1 - 2)) for y0, x0, y1, x1 in boxes]


@dataclass
class Ctx:
    """What slide builders need: the presentation, paths, the notes block, extra notes lines."""

    prs: object
    root: Path
    tmp: Path
    notes: SlideNotes
    deck_notes: list[str] = field(default_factory=list)

    def fig(self, rel: str) -> Path:
        p = self.root / FIGURES_REL / rel
        if not p.exists():
            raise FileNotFoundError(p)
        self.deck_notes.append(f"Figure: artifacts/figures/{rel}")
        return p

    def thumb(self, rel: str, index: int, name: str) -> Path:
        out = self.tmp / name
        if not out.exists():
            gallery_thumbnails(self.root / FIGURES_REL / rel)[index].save(out)
        return out


# --------------------------------------------------------------------------------- the slides --
def s01_title(c: Ctx, title: str):
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Pt

    s = c.prs.slides.add_slide(layout(c.prs, "Title Slide"))
    s.shapes.title.text = title
    sub = _ph(s, 1).text_frame
    sub.text = "Radio links can give away drones near airports or events"
    p = sub.add_paragraph()
    p.text = "Intro to AI team project · scratch CNN vs pretrained ResNet18"
    p = sub.add_paragraph()
    p.text = "15 December 2026"
    for para, col in zip(sub.paragraphs, (INK, BODY, MUTED), strict=True):
        para.alignment = PP_ALIGN.LEFT
        for r in para.runs:
            r.font.size = Pt(18)
            r.font.color.rgb = _rgb(col)
    drone = c.fig("presentation/example_drone.png")
    background = c.fig("presentation/example_background.png")
    x0, size = 8.35, 2.25
    for i, (img, lab, cap, col) in enumerate([(drone, "drone_rf", "FutabaT14, +20 dB", BLUE),
                                              (background, "background_rf", "Wi-Fi/Bluetooth, +20 dB", GREY)]):
        top = 1.05 + i * 2.95
        s.shapes.add_picture(str(img), _in(x0), _in(top), _in(size), _in(size))
        add_text(s, x0 + size + 0.3, top + 0.05, 2.3, 0.4, lab, 16, INK, bold=True, font=MONO)
        add_text(s, x0 + size + 0.3, top + 0.45, 2.3, 0.4, cap, 13, MUTED)
        add_box(s, x0, top + size + 0.08, 0.6, 0.05, fill=col)
    add_text(s, x0 - 0.12, 7.0, 4.8, 0.3, "Dataset images: Kraft et al. 2026, CC BY 4.0", 10, MUTED, italic=True)
    c.deck_notes += [
        "The two images are clear high-SNR examples from our image sample (samples 1335 and 10006), made by "
        "python -m drone_rf.cli presentation-figures.",
    ]
    return s


def s02_spectrogram(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    steps = [("Recording", "a stream of radio samples"), ("Short slices", "cut it into short time windows"),
             ("Frequencies", "how strong each frequency is in each slice"), ("Image", "the slices, side by side")]
    w, gap = 2.65, 0.51
    for i, (head, sub) in enumerate(steps):
        x = X0 + i * (w + gap)
        add_box(s, x, Y0 + 0.1, w, 1.25, fill=PANEL)
        add_box(s, x, Y0 + 0.1, w, 0.06, fill=BLUE)
        add_text(s, x + 0.2, Y0 + 0.3, w - 0.4, 0.4, head, 18, INK, bold=True)
        add_text(s, x + 0.2, Y0 + 0.75, w - 0.4, 0.5, sub, 14, MUTED)
        if i < len(steps) - 1:
            arrow(s, x + w + 0.08, Y0 + 0.72, x + w + gap - 0.08, Y0 + 0.72, color=BLUE, width=2.25)
    img = c.fig("presentation/example_drone.png")
    size = 3.0
    s.shapes.add_picture(str(img), _in(X0), _in(3.75), _in(size), _in(size))
    add_text(s, X0 + size + 0.45, 3.85, 8.2, 0.5, [[("Bright", {"bold": True, "color": INK}),
                                                    (" = strong signal (log scale)", {})]], 24, BODY)
    add_text(s, X0 + size + 0.45, 4.6, 8.2, 0.9,
             "Like sheet music shows which notes sound when, a spectrogram shows which radio frequencies are "
             "active when. Each drone system leaves its own pattern of short bursts.", 18, BODY)
    add_text(s, X0 + size + 0.45, 5.75, 8.2, 0.6, [[("drone_rf", {"font": MONO, "color": INK}),
                                                    (" image at +20 dB (FutabaT14 remote control)", {})]],
             13, MUTED)
    add_text(s, X0 + size + 0.45, 6.15, 8.2, 0.6,
             "Axes are left unlabelled until the orientation is confirmed from the paper (UNKNOWN).", 13, MUTED,
             italic=True)
    c.deck_notes.append("The slide shows the four steps as a diagram and one real image without axis labels.")
    return s, "CLAIMED (dataset README) · axes UNKNOWN"


def s03_data(c: Ctx, title: str):
    s = _new_slide(c.prs, "Table", title)
    tag = {"font": MONO, "color": INK}
    rows = [["Radio system (class tag)", "Usable source samples", "Binary label"],
            ["DJI", "1,065", [("drone_rf", tag)]], ["FutabaT14", "3,434", ""], ["FutabaT7", "801", ""],
            ["Graupner", "770", ""], ["Turnigy", "855", ""], ["Taranis", "1,637", ""],
            ["All drone systems", "8,562", ""], ["Wi-Fi / Bluetooth background", "3,942", [("background_rf", tag)]]]
    gf = add_table(s, X0, Y0, 7.6, rows, [3.4, 2.3, 1.9], row_h=0.44, aligns=["l", "r", "l"], bold_rows=(7,),
                   tints={7: PANEL, 8: None})
    tbl = gf.table
    tbl.cell(1, 2).merge(tbl.cell(7, 2))
    set_cell(tbl.cell(1, 2), [("drone_rf", tag)], size=18)
    set_cell(tbl.cell(8, 2), [("background_rf", tag)], size=18)
    add_text(s, X0, Y0 + 0.44 * 9 + 0.2, 7.6, 0.6,
             "Source: Zenodo, CC BY 4.0, Glüge et al. 2026. The dataset was published with a paper on object "
             "detection; we reuse its images and automatic boxes to define a yes/no label per image.", 13, MUTED)
    picture_fit(s, c.fig("presentation/examples_by_tag.png"), 8.7, Y0 - 0.1, 4.03, 4.85)
    return s, "counts VERIFIED · docs/DATASET_AUDIT.md §2 · tag meanings CLAIMED"


def s04_copies(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    cards = [("12,814", "source samples"), ("26", "noise levels (−30 to +20 dB)"), ("333,164", "images")]
    w, ops = 3.35, ["×", "="]
    for i, (num, lab) in enumerate(cards):
        x = X0 + i * (w + 1.04)
        add_box(s, x, Y0 + 0.1, w, 1.6, fill=PANEL)
        add_text(s, x, Y0 + 0.3, w, 0.7, num, 40, BLUE if i < 2 else INK, bold=True, align="c")
        add_text(s, x, Y0 + 1.05, w, 0.5, lab, 16, BODY, align="c")
        if i < 2:
            add_text(s, x + w, Y0 + 0.45, 1.04, 0.8, ops[i], 40, MUTED, align="c")
    add_text(s, X0, 4.15, 6.7, 2.4, [
        [("Every recording appears at 26 noise levels. ", {"bold": True, "color": INK}),
         ("That is useful for studying robustness, but it is not 26 times more evidence.", {})],
        [("Usable: ", {"bold": True, "color": INK}), ("8,562 drone and 3,942 background source samples.", {})],
        [("Count independent recordings, not files.", {"bold": True, "color": BLUE})],
    ], 18, BODY, spacing=10)
    picture_fit(s, c.fig("presentation/snr_strip.png"), 7.75, 4.0, 4.98, 2.2)
    add_text(s, 7.75, 6.25, 4.98, 0.5, "One Taranis recording at five of its 26 noise levels", 12, MUTED,
             italic=True, align="c")
    return s, "VERIFIED · docs/DATASET_AUDIT.md §1–2"


def s05_labels(c: Ctx, title: str):
    s = _new_slide(c.prs, "Table", title)
    tag = {"font": MONO, "color": INK}
    rows = [["Class tag", "Boxes in the label file", "Result"],
            ["Drone tag (target0–target5)", "at least one box", [("drone_rf", tag)]],
            [[("Background tag (", {}), ("labnoise", tag), (")", {})], "no boxes", [("background_rf", tag)]],
            ["Anything else", "—", [("quarantine", {"bold": True, "color": INK}), (", with a reason", {})]]]
    add_table(s, X0, Y0 + 0.1, 7.7, rows, [2.9, 2.2, 2.6], row_h=0.62, size=17, aligns=["l", "l", "l"],
              tints={3: ERR_TINT})
    add_text(s, X0, 4.85, 7.7, 1.2,
             "The boxes were produced by an automatic procedure, and some drone-tagged files have no boxes. We do "
             "not guess: we set them aside and report how many.", 16, BODY)
    stat_card(s, 8.85, Y0 + 0.1, 3.88, 2.75, "310",
              "of 8,872 drone-tagged source samples are in quarantine (8,060 images); 215 of them are DJI.",
              color=ORANGE, number_size=44, label_size=17)
    c.deck_notes.append("The notes file also lists 'quarantine counts by reason' as TO CREATE; the slide shows only "
                        "the totals the notes file gives.")
    return s, "VERIFIED · artifacts/audit/quarantine_by_reason_and_tag.csv"


def s06_split(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    train, val, test = BLUE, ORANGE, VERMILLION
    top, pw, ph = Y0, (CW - 0.4) / 2, 3.45
    for i, (lab, col) in enumerate([("Wrong: shuffle images", VERMILLION),
                                    ("Right: split by recording group", GREEN)]):
        x = X0 + i * (pw + 0.4)
        add_box(s, x, top, pw, ph, fill=PANEL)
        add_box(s, x, top, 0.08, ph, fill=col)
        add_text(s, x + 0.35, top + 0.22, pw - 0.6, 0.45, lab, 20, INK, bold=True)
        add_text(s, x + 0.35, top + 0.8, pw - 0.6, 0.3, "one recording → 26 noise copies (−30 … +20 dB)", 14, MUTED)
        seq = ([train, train, test, train, val, train, test, train, train, val, train, test, train] if i == 0
               else [train] * 13)
        for k, colk in enumerate(seq):
            add_box(s, x + 0.35 + k * 0.385, top + 1.22, 0.3, 0.3, fill=colk)
        txt = (["The same recording lands in train and test.", "The test score rewards memorising the recording."]
               if i == 0 else ["All 26 copies, and blocks of 20 neighbouring", "samples, go to one split. Split frozen."])
        add_text(s, x + 0.35, top + 1.85, pw - 0.6, 1.2, txt, 17, BODY)
    lx, ly = X0, top + ph + 0.18
    for lab, col in [("train", train), ("validation", val), ("test", test)]:
        add_box(s, lx, ly + 0.07, 0.22, 0.22, fill=col)
        add_text(s, lx + 0.32, ly + 0.02, 1.4, 0.3, lab, 14, MUTED)
        lx += 1.55
    add_text(s, X0 + 5.0, ly + 0.03, 7.1, 0.3, "squares: schematic, not every copy is drawn", 12, MUTED, italic=True)
    by = top + ph + 0.72
    add_text(s, X0, by + 0.02, 1.7, 0.35, "646 groups", 17, INK, bold=True)
    bx, bw, acc = X0 + 1.75, CW - 1.75, 0.0
    for count, lab, col in [(450, "450 train", train), (98, "98 validation", val), (98, "98 test", test)]:
        w = bw * count / 646
        b = add_box(s, bx + acc, by, w - 0.03, 0.4, fill=col)
        add_text(s, 0, 0, 0, 0, lab, 13, "FFFFFF", bold=True, align="c", anchor="m", shape=b)
        acc += w
    add_text(s, bx, by + 0.5, bw, 0.3, "An automated test fails on any overlap · split hash ddfcbce03785a3af", 13, MUTED)
    return s, "VERIFIED · docs/SPLIT_PROTOCOL.md"


def s07_baseline(c: Ctx, title: str):
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
    from pptx.util import Pt

    s = _new_slide(c.prs, "Figure", title)
    right = val_pill(s, X0, Y0)
    add_text(s, right + 0.2, Y0 + 0.04, 6, 0.3, "accuracy · SNR 10–20 dB · 395 images", 13, MUTED)
    # bottom-to-top order in a bar chart, so list the categories reversed
    bars = [("Pretrained ResNet18", 1.000, BLUE), ("Scratch CNN", 0.997, BLUE),
            ("Energy (39 numbers)", 1.000, ORANGE), ("Brightness (one number)", 0.825, ORANGE),
            ("Majority class", 0.651, GREY)]
    data = CategoryChartData(number_format="0.000")
    data.categories = [b[0] for b in bars]
    data.add_series("Validation accuracy", [b[1] for b in bars])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, _in(X0), _in(Y0 + 0.45), _in(7.9), _in(4.45), data)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.size = Pt(15)
    ch.font.name = FONT
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.000", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(15), True
    for i, (_, _, col) in enumerate(bars):
        pt = plot.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = _rgb(col)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.0, 1.0, 0.25
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = _rgb(RULE)
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.font.color.rgb = _rgb(MUTED)
    va.format.line.fill.background()
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0.00", False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(15)
    ca.tick_labels.font.color.rgb = _rgb(INK)
    ca.format.line.color.rgb = _rgb(RULE)
    x = X0 + 8.25
    add_text(s, x, Y0 + 0.5, CW - 8.25, 4.3, [
        [("Before trusting a neural network's score, we check what a rule based only on overall brightness "
          "achieves.", {})],
        [("39 brightness numbers and a straight-line classifier got every clean validation image right.",
          {"bold": True, "color": INK})],
        [("Our CNN matched that but did not beat it.", {"bold": True, "color": BLUE})],
    ], 17, BODY, spacing=12)
    add_text(s, x, 6.2, CW - 8.25, 0.6, [[("blue", {"bold": True, "color": BLUE}), (" networks · ", {}),
                                          ("orange", {"bold": True, "color": ORANGE}), (" baselines with "
                                          "logistic regression", {})]], 12, MUTED)
    c.deck_notes.append("The bar chart is a native PowerPoint chart built by the deck script from the numbers in "
                        "the notes file (validation, SNR 10–20 dB); the notes file lists it as TO CREATE from "
                        "artifacts/results/compare_val_snr10to20.csv.")
    return s, "VALIDATION ONLY · docs/RESULTS.md Table 1"


def s08_confound(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    half = (CW - 0.3) / 2
    for i, (cls, where, col) in enumerate([("drone_rf", "anechoic chamber", BLUE),
                                           ("background_rf", "university building", GREY)]):
        x = X0 + i * (half + 0.3)
        add_box(s, x, Y0, half, 0.75, fill=PANEL)
        add_box(s, x, Y0, 0.08, 0.75, fill=col)
        add_text(s, x + 0.3, Y0, half - 0.4, 0.75, [[(cls, {"font": MONO, "color": INK, "bold": True}),
                                                     ("  recorded in an " if i == 0 else "  recorded in a ", {}),
                                                     (where, {"bold": True, "color": INK})]], 19, BODY, anchor="m")
    charts = [("presentation/brightness_by_snr.png", "Training images",
               [[("Background is brighter at high SNR: ", {"bold": True, "color": INK}),
                 ("160.9 vs 128.5 at +20 dB; the gap closes as noise is added.", {})]]),
              ("presentation/hidden_burst_by_snr.png", "VALIDATION ONLY · scratch CNN trained on clean images",
               [[("Bursts painted over, the CNN still says “drone” ", {"bold": True, "color": INK}),
                 ("98.8% of the time at high SNR. From −10 to −4 dB hiding them does remove the detections.", {})]])]
    for i, (rel, pill, caption) in enumerate(charts):
        x = X0 + i * (half + 0.3)
        if i:
            val_pill(s, x, 2.85, pill)
        else:
            add_text(s, x, 2.82, half, 0.3, pill, 13, MUTED)
        picture_fit(s, c.fig(rel), x, 3.2, half, 2.15)
        add_text(s, x, 5.38, half, 0.55, caption, 13, BODY)
    takeaway(s, 6.0, 0.8, [[("The model may partly learn the room. ", {"bold": True}),
                            ("This is the main limitation of the dataset, and we state it ourselves.", {})]],
             bar=VERMILLION, size=17)
    return s, "VALIDATION ONLY · docs/CONFOUNDS_AND_LIMITATIONS.md §8"


def s09_cnn(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    # a tiny real computation: an 8×8 "spectrogram" with one bright vertical burst, a 3×3 vertical-line
    # filter, the 6×6 feature map it produces, and 2×2 max pooling down to 3×3.
    rng = np.random.default_rng(7)
    img = rng.uniform(0.15, 0.35, (8, 8))
    img[1:7, 4] = 0.95
    kernel = np.array([[-1, 2, -1]] * 3, dtype=float)
    fmap = np.array([[max(0.0, float((img[i:i + 3, j:j + 3] * kernel).sum())) for j in range(6)] for i in range(6)])
    pooled = fmap.reshape(3, 2, 3, 2).max(axis=(1, 3))

    def grid(a, left, top, cell, hi=None, scale=None):
        scale = scale or a.max()
        for (i, j), v in np.ndenumerate(a):
            g = int(238 - 188 * min(1.0, v / scale))
            add_box(s, left + j * cell, top + i * cell, cell - 0.02, cell - 0.02, fill=f"{g:02X}{g:02X}{g:02X}")
        if hi:
            r0, c0, n = hi
            add_box(s, left + c0 * cell - 0.03, top + r0 * cell - 0.03, n * cell + 0.04, n * cell + 0.04, line=BLUE,
                    line_w=3)

    top = Y0 + 0.25
    grid(img, X0 + 0.1, top, 0.3, hi=(2, 3, 3), scale=1.0)
    arrow(s, X0 + 2.65, top + 1.2, X0 + 3.35, top + 1.2, color=BLUE, width=2.25)
    k = np.abs(kernel) * np.array([[0, 1, 0]] * 3) + 0.1
    grid(k, X0 + 3.5, top + 0.75, 0.3, scale=1.1)
    arrow(s, X0 + 4.55, top + 1.2, X0 + 5.25, top + 1.2, color=BLUE, width=2.25)
    grid(fmap, X0 + 5.45, top + 0.3, 0.3, hi=(2, 3, 1))
    arrow(s, X0 + 7.4, top + 1.2, X0 + 8.1, top + 1.2, color=BLUE, width=2.25)
    grid(pooled, X0 + 8.3, top + 0.75, 0.3)
    labels = [(X0 + 1.3, "Image: pixels"), (X0 + 3.95, "Filter: 3×3 weights"),
              (X0 + 6.35, "Feature map: where the pattern is"), (X0 + 8.75, "Pooling: half the size")]
    for x, t in labels:
        add_text(s, x - 1.1, top + 2.55, 2.2, 0.6, t, 14, BODY, align="c")
    add_text(s, X0 + 10.15, top + 0.25, CW - 10.15, 2.4,
             ["The same small filter slides over every position.", "Its weights are learned in training."],
             14, MUTED, spacing=8)
    w2 = (CW - 0.9) / 2
    for i, (head, sub, col) in enumerate([("Early layers", "find edges and blobs", SKY),
                                          ("Deeper layers", "combine them into burst patterns", BLUE)]):
        x = X0 + i * (w2 + 0.9)
        add_box(s, x, 5.45, w2, 1.1, fill=PANEL)
        add_box(s, x, 5.45, 0.08, 1.1, fill=col)
        add_text(s, x + 0.3, 5.45, w2 - 0.4, 1.1, [[(head, {"bold": True, "color": INK}), ("  " + sub, {})]], 19,
                 BODY, anchor="m")
    arrow(s, X0 + w2 + 0.15, 6.0, X0 + w2 + 0.75, 6.0, color=MUTED, width=2.25)
    c.deck_notes.append("The grids are a real toy computation made by the deck script (an 8×8 pattern with one bright "
                        "vertical burst, a vertical-line filter, ReLU and 2×2 max pooling); they are not dataset "
                        "images.")
    return s, "concept"


def s10_scratch(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    stages = [("Input", "1 channel", "224×224", 2.2), ("Stage 1", "32 channels", "112×112", 1.95),
              ("Stage 2", "64 channels", "56×56", 1.7), ("Stage 3", "128 channels", "28×28", 1.5),
              ("Stage 4", "256 channels", "14×14", 1.3), ("Head", "average pooling", "→ 2 outputs", 1.3)]
    w, gap, mid = 1.62, 0.48, Y0 + 1.15
    for i, (head, ch, size, h) in enumerate(stages):
        x = X0 + i * (w + gap)
        col = GREY if i == 0 else (INK if i == 5 else BLUE)
        fill = PANEL if i in (0, 5) else OK_TINT
        add_box(s, x, mid - h / 2, w, h, fill=fill)
        add_box(s, x, mid - h / 2, w, 0.06, fill=col)
        add_text(s, x + 0.1, mid - 0.55, w - 0.2, 1.2, [[(head, {"bold": True, "color": INK})], ch, size], 15, BODY,
                 align="c", anchor="m")
        if i < len(stages) - 1:
            arrow(s, x + w + 0.06, mid, x + w + gap - 0.06, mid, color=BLUE, width=2.25)
    add_text(s, X0, mid + 1.3, CW, 0.4, [[("each stage: ", {"color": MUTED}),
                                           ("Conv 3×3 → BatchNorm → ReLU → MaxPool", {"font": MONO, "color": INK})]],
             15, BODY, align="c")
    add_text(s, X0, 5.0, CW, 0.4, "We designed and trained this network ourselves, with no pretrained weights.", 17,
             INK, bold=True)
    bx, bw = X0 + 2.6, CW - 2.6 - 2.2
    for i, (name, n, val, col) in enumerate([("Scratch CNN", "388,834", 388834, BLUE),
                                             ("ResNet18", "11,177,538", 11177538, GREY)]):
        y = 5.6 + i * 0.5
        add_text(s, X0, y, 2.5, 0.38, name, 15, INK, anchor="m")
        add_box(s, bx, y + 0.04, max(0.06, bw * val / 11177538), 0.3, fill=col)
        add_text(s, bx + max(0.06, bw * val / 11177538) + 0.15, y, 2.2, 0.38, f"{n} parameters", 15,
                 col if i == 0 else BODY, bold=i == 0, anchor="m")
    c.deck_notes.append("Parameter bars are drawn to scale. Stage box heights only suggest the shrinking image; "
                        "they are not to scale. The stage contents come from docs/PROJECT_PLAN.md §5.4.")
    return s, "VERIFIED · python -m drone_rf.cli model-summary"


def s11_resnet(c: Ctx, title: str):
    s = _new_slide(c.prs, "Diagram", title)
    cx, bw = X0 + 1.2, 2.2
    nodes = [("input", Y0 + 0.05, 0.4, None), ("3×3 convolution", Y0 + 0.75, 0.55, OK_TINT),
             ("3×3 convolution", Y0 + 1.6, 0.55, OK_TINT)]
    for text, y, h, fill in nodes:
        if fill:
            add_box(s, cx, y, bw, h, fill=fill)
        add_text(s, cx, y, bw, h, text, 15, INK, align="c", anchor="m", bold=fill is None)
    from pptx.enum.shapes import MSO_SHAPE

    plus_y = Y0 + 2.5
    plus = add_box(s, cx + bw / 2 - 0.25, plus_y, 0.5, 0.5, fill="FFFFFF", line=BLUE, line_w=2, shape=MSO_SHAPE.OVAL)
    add_text(s, 0, 0, 0, 0, "+", 22, BLUE, bold=True, align="c", anchor="m", shape=plus)
    add_text(s, cx, plus_y + 0.85, bw, 0.4, "output", 15, INK, bold=True, align="c")
    mx = cx + bw / 2
    for y1, y2 in [(Y0 + 0.45, Y0 + 0.75), (Y0 + 1.3, Y0 + 1.6), (Y0 + 2.15, plus_y), (plus_y + 0.5, plus_y + 0.85)]:
        arrow(s, mx, y1, mx, y2, color=INK, width=1.75)
    sx = cx + bw + 0.55
    arrow(s, mx + 0.35, Y0 + 0.25, sx, Y0 + 0.25, color=BLUE, width=2.5, head=False)
    arrow(s, sx, Y0 + 0.25, sx, plus_y + 0.25, color=BLUE, width=2.5, head=False)
    arrow(s, sx, plus_y + 0.25, mx + 0.25, plus_y + 0.25, color=BLUE, width=2.5)
    add_text(s, X0, plus_y + 1.4, 4.6, 0.8, [[("Skip connection: ", {"bold": True, "color": BLUE}),
                                              ("the block's input is added back to its output.", {})]], 15, BODY)
    x2, w2 = X0 + 5.2, CW - 5.2
    steps = [("1", "Start from weights learned on ImageNet photos; replace the last layer with a 2-class head"),
             ("2", "Freeze the backbone and train only the new head"),
             ("3", "Unfreeze and fine-tune all layers at a lower learning rate")]
    for i, (num, text) in enumerate(steps):
        y = Y0 + i * 0.95
        dot = add_box(s, x2, y + 0.1, 0.5, 0.5, fill=BLUE, shape=MSO_SHAPE.OVAL)
        add_text(s, 0, 0, 0, 0, num, 18, "FFFFFF", bold=True, align="c", anchor="m", shape=dot)
        add_text(s, x2 + 0.75, y, w2 - 0.75, 0.75, text, 18, INK, anchor="m")
    add_text(s, x2 + 0.75, Y0 + 2.9, w2 - 0.75, 0.4, "The grayscale image is copied into three channels.", 15, MUTED,
             italic=True)
    y = 5.8
    add_box(s, X0, y, CW, 1.05, fill=PANEL)
    right = val_pill(s, X0 + 0.25, y + 0.18)
    add_text(s, right + 0.2, y + 0.2, 8, 0.3,
             "validation macro-F1 while training the final ResNet18 (all noise levels, Colab)", 13, MUTED)
    add_text(s, X0 + 0.25, y + 0.56, CW - 0.5, 0.45, [
        [("after 2 head-only epochs: ", {}), ("0.911", {"bold": True, "color": BLUE}),
         ("   ·   first fine-tuning epoch: ", {}), ("0.949", {"bold": True, "color": BLUE}),
         ("   ·   kept epoch 7 of 8: ", {}), ("0.979", {"bold": True, "color": BLUE})]], 17, BODY)
    c.deck_notes.append("The block diagram is a generic residual block (two 3×3 convolutions with a skip "
                        "connection), drawn with native shapes; ResNet18 stacks eight of them.")
    return s, "VALIDATION ONLY · docs/RESULTS.md"


def s12_training(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Figures", title)
    gw = (CW - 0.3) / 2
    items = [("val_all_snr_colab/c1_scratch_cnn_all_snr_curves.png", "Scratch CNN",
              "10 epochs, kept epoch 10, 2.9 minutes on a Colab GPU"),
             ("val_all_snr_colab/c1b_resnet18_all_snr_curves.png", "Pretrained ResNet18",
              "2 head-only + 6 fine-tuning epochs, kept epoch 7, 2.8 minutes")]
    for i, (rel, name, sub) in enumerate(items):
        x = X0 + i * (gw + 0.3)
        right = val_pill(s, x, Y0)
        add_text(s, right + 0.2, Y0 - 0.02, gw - (right - x) - 0.2, 0.38, name, 17, INK, bold=True)
        add_text(s, x, Y0 + 0.42, gw, 0.3, sub, 14, MUTED)
        picture_fit(s, c.fig(rel), x, Y0 + 0.8, gw, 2.75)
    takeaway(s, 5.75, 0.9, [[("All choices were made on validation data; ", {"bold": True}),
                             ("the test set was used once, at the end.", {})]], bar=VERMILLION, size=18)
    return s, "VALIDATION ONLY · docs/RESULTS.md"


def s12a_tuning(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Columns", title)
    add_text(s, X0, Y0, CW / 2, 0.4, "What we changed, one setting at a time", 18, INK, bold=True)
    _bullets(_ph(s, 1), [
        [("Data preparation: ", {"bold": True, "color": INK}),
         ("random crop, time masking, frequency masking, all combined", {})],
        (1, "no flips: a flipped spectrogram is not a real recording"),
        [("Training: ", {"bold": True, "color": INK}),
         ("learning rate ×⅓ and ×3, weight decay ×100, batch size 64", {})],
        "Same 6-epoch budget for every run, all SNR levels, validation data only",
        "Every run, including failed ones, is in the experiments log",
    ])
    _drop_empty_placeholders(s)
    x, w = X0 + CW / 2 + 0.2, CW / 2 - 0.2
    right = val_pill(s, x, Y0 + 0.04)
    add_text(s, right + 0.2, Y0, w - (right - x), 0.4, "No single change beat the baseline", 18, INK, bold=True)
    rows = [["Run", "Validation macro-F1"], ["T0 baseline", "0.940"], ["T7 weight decay ×100 (best change)", "0.937"],
            ["Masking, learning rates, batch 64", "0.888–0.927"]]
    add_table(s, x, Y0 + 0.6, w, rows, [3.6, 2.0], row_h=0.5, size=16, tints={1: OK_TINT})
    add_text(s, x, Y0 + 2.85, w, 1.9, [
        [("Masking and learning-rate changes (T2–T6) mostly turned misses into false alarms:", {})],
        [("drone recall ", {}), ("0.986–0.996", {"bold": True, "color": INK}), (" against 0.976", {})],
        [("false-positive rate ", {}), ("0.163–0.273", {"bold": True, "color": INK}), (" against 0.110", {})],
    ], 16, BODY, spacing=6)
    add_text(s, X0, 6.45, CW, 0.4, "Six epochs is a screening budget: these changes did not help at that budget, "
             "on one run each. It does not show that augmentation never helps.", 13, MUTED, italic=True)
    c.deck_notes.append("Table 5 of docs/RESULTS.md has every run; the slide shows the rows and ranges the notes "
                        "file gives.")
    return s, "VALIDATION ONLY · docs/RESULTS.md Table 5"


def s12b_tuning_runs(c: Ctx, title: str):
    s = _new_slide(c.prs, "Table", title)
    right = val_pill(s, X0, Y0 - 0.05)
    add_text(s, right + 0.2, Y0 - 0.08, 9, 0.35, "scratch CNN · all noise levels · 6 epochs per run", 13, MUTED)
    rows = [["Run", "Tactic", "What changed", "Val. accuracy", "Val. macro-F1"],
            ["T0", "baseline", "nothing: learning rate 0.001, weight decay 0.0001, batch 32", "0.949", "0.940"],
            ["T1", "random crop", "each image shifted by up to 8 pixels in each direction", "0.941", "0.932"],
            ["T2", "masking (time)", "two bands up to 24 pixels wide blanked along the x-axis", "0.924", "0.907"],
            ["T3", "masking (frequency)", "the same along the y-axis", "0.939", "0.927"],
            ["T4", "crop + both maskings", "T1, T2 and T3 together", "0.914", "0.893"],
            ["T5", "learning rate lower", "0.001 → 0.0003", "0.919", "0.899"],
            ["T6", "learning rate higher", "0.001 → 0.003", "0.911", "0.888"],
            ["T7", "weight decay", "0.0001 → 0.01 (×100)", "0.946", "0.937"],
            ["T8", "batch size", "32 → 64", "0.917", "0.904"]]
    add_table(s, X0, Y0 + 0.4, CW, rows, [0.7, 2.6, 5.9, 1.45, 1.48], row_h=0.4, size=14,
              aligns=["l", "l", "l", "r", "r"], tints={1: OK_TINT, 8: PANEL}, bold_rows=(1,))
    add_text(s, X0, Y0 + 0.4 + 0.4 * 10 + 0.15, CW, 0.7, [
        [("No change beat the baseline (0.940). ", {"bold": True, "color": INK}),
         ("The closest was weight decay (0.937), within noise, so the final models kept the baseline settings. "
          "No flips: a flipped spectrogram is not a real recording.", {})]], 15, BODY)
    return s, "VALIDATION ONLY · docs/RESULTS.md Table 5"


def s13_results(c: Ctx, title: str):
    s = _new_slide(c.prs, "Table", title)
    right = val_pill(s, X0, Y0)
    add_text(s, right + 0.2, Y0 + 0.03, 8, 0.3, "1,671 images at all 26 noise levels · Colab GPU", 13, MUTED)
    rows = [["Model", "Accuracy", "Macro-F1 (95% interval)", "Errors"],
            ["Majority class", "0.684", "0.406 (0.371–0.436)", "—"],
            ["39 brightness numbers + logistic regression", "0.911", "0.898 (0.874–0.918)", "149"],
            ["Scratch CNN (C1)", "0.966", "0.961 (0.946–0.971)", "57"],
            ["Pretrained ResNet18 (C1b)", "0.982", "0.979 (0.971–0.987)", "30"]]
    add_table(s, X0, Y0 + 0.42, CW, rows, [5.0, 1.6, 3.0, 1.2], row_h=0.36, size=15, bold_rows=(4,))
    y = Y0 + 0.42 + 0.36 * 5 + 0.25
    right = test_pill(s, X0, y)
    del right  # no caption next to the TEST pill (team decision, 2026-12-12)
    rows = [["Model", "Accuracy", "Macro-F1 (95% interval)", "Drone recall", "False-positive rate", "Errors"],
            ["Scratch CNN (C1)", "0.962", "0.956 (0.939–0.968)", "0.963", "0.040", "58"],
            ["Pretrained ResNet18 (C1b)", "0.990", "0.989 (0.980–0.994)", "0.992", "0.015", "15"]]
    add_table(s, X0, y + 0.42, CW, rows, [3.4, 1.3, 2.7, 1.5, 2.0, 1.0], row_h=0.36, size=15,
              tints={1: TEST_TINT, 2: TEST_TINT}, bold_rows=(2,))
    takeaway(s, 6.2, 0.65, [[("ResNet18 makes half as many mistakes on validation and a quarter as many on test; ", {}),
                             ("both beat the brightness baseline.", {"bold": True})]], bar=BLUE, size=16)
    return s, "VALIDATION · TEST VERIFIED (once, 2026-12-10) · docs/RESULTS.md"


def s14_confusion(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Figures", title)
    mats = {("val", 0): (510, 18, 39, 1104), ("val", 1): (520, 8, 22, 1121),
            ("test", 0): (456, 19, 39, 1027), ("test", 1): (468, 7, 8, 1058)}
    gw, lw = (CW - 2.0 - 0.3) / 2, 2.0
    for j, name in enumerate(["Scratch CNN (C1)", "Pretrained ResNet18 (C1b)"]):
        add_text(s, X0 + lw + j * (gw + 0.3), Y0 - 0.05, gw, 0.4, name, 18, INK, bold=True, align="c")
    tag = {"font": MONO, "size": 13}
    for i, split in enumerate(["val", "test"]):
        y = Y0 + 0.42 + i * 1.8
        if split == "val":
            val_pill(s, X0, y + 0.1)
            add_text(s, X0, y + 0.55, lw - 0.1, 0.9, ["1,671 images", "528 background", "1,143 drone"], 12, MUTED)
        else:
            pill(s, X0, y + 0.1, "TEST · once", TEST_COLOR)
            add_text(s, X0, y + 0.55, lw - 0.1, 0.9, ["1,541 images", "475 background", "1,066 drone"], 12, MUTED)
        for j in range(2):
            tn, fp, fn, tp = mats[(split, j)]
            x = X0 + lw + j * (gw + 0.3)
            fmt = "{:,}".format
            rows = [["true ↓  predicted →", [("background_rf", tag)], [("drone_rf", tag)]],
                    [[("background_rf", tag)], fmt(tn), [(fmt(fp), {"bold": True, "color": VERMILLION})]],
                    [[("drone_rf", tag)], [(fmt(fn), {"bold": True, "color": VERMILLION})], fmt(tp)]]
            gf = add_table(s, x, y, gw, rows, [1.9, 1.6, 1.6], row_h=0.5, size=18, aligns=["l", "c", "c"],
                           tints={1: None, 2: None})
            t = gf.table
            set_cell(t.cell(0, 0), "true ↓   predicted →", size=11, color=MUTED)
            for r, cc, fill in [(1, 1, OK_TINT), (2, 2, OK_TINT), (1, 2, ERR_TINT), (2, 1, ERR_TINT)]:
                t.cell(r, cc).fill.solid()
                t.cell(r, cc).fill.fore_color.rgb = _rgb(fill)
    takeaway(s, 6.05, 0.75, [[("Top right: ", {"bold": True}), ("false alarms (background called drone).  ", {}),
                            ("Bottom left: ", {"bold": True}), ("missed drones. ", {}),
                            ("Different mistakes, so we count them separately.", {})]], bar=BLUE, size=16)
    c.deck_notes.append("The four matrices are native tables built from the counts in the notes file (order "
                        "[background, drone], rows = true class). The figures behind them are "
                        "artifacts/figures/val_all_snr_colab/<run>_confusion_val.png and "
                        "artifacts/figures/test_all_snr_colab/<run>_confusion_test.png.")
    return s, "VALIDATION · TEST VERIFIED (once, 2026-12-10) · metrics_*.json"


def s15_snr(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Figures", title)
    gw = (CW - 0.3) / 2
    items = [("val_all_snr_colab/snr_accuracy_val.png", "VALIDATION", "1,671 images · 52–84 per level", VAL_COLOR),
             ("test_all_snr_colab/snr_accuracy_test.png", f"TEST · evaluated once {TEST_DATE}",
              "1,541 images · 50–70 per level", TEST_COLOR)]
    for i, (rel, tag, sub, col) in enumerate(items):
        x = X0 + i * (gw + 0.3)
        right = pill(s, x, Y0, tag, col)
        add_text(s, right + 0.15, Y0 + 0.04, gw - (right - x), 0.3, sub, 13, MUTED)
        picture_fit(s, c.fig(rel), x, Y0 + 0.42, gw, 3.05)
    add_text(s, X0, 5.47, CW, 0.45, [[("Legend names: ", {"bold": True}),
                                     ("c1_scratch_cnn_all_snr", {"font": MONO}), (" = scratch CNN · ", {}),
                                     ("c1b_resnet18_all_snr", {"font": MONO}), (" = ResNet18 · ", {}),
                                     ("a0_energy_all_snr_colab", {"font": MONO}), (" = 39 brightness numbers · ", {}),
                                     ("a0_brightness", {"font": MONO}), (" is hidden behind the majority line", {})]],
             11, MUTED)
    ty = 5.98
    add_box(s, X0, ty, CW, 0.85, fill=PANEL)
    add_box(s, X0, ty, 0.08, 0.85, fill=VERMILLION)
    add_text(s, X0 + 0.3, ty, 2.4, 0.85, ["At −30 and −28 dB", "accuracy"], 15, MUTED, anchor="m")
    cx = X0 + 2.75
    for name, v, t in [("Scratch CNN", "0.764", "0.692"), ("ResNet18", "0.835", "0.913")]:
        add_text(s, cx, ty + 0.06, 2.2, 0.3, name, 13, MUTED)
        add_text(s, cx, ty + 0.32, 1.0, 0.5, v, 24, VAL_COLOR, bold=True)
        add_text(s, cx + 1.05, ty + 0.32, 1.0, 0.5, t, 24, TEST_COLOR, bold=True)
        cx += 2.5
    add_text(s, cx + 0.1, ty, CW - (cx - X0) - 0.3, 0.85,
             [[("blue", {"bold": True, "color": VAL_COLOR}), (" validation, ", {}),
               ("vermillion", {"bold": True, "color": TEST_COLOR}), (" test. Brightness rule on validation: 0.528.", {})]],
             13, BODY, anchor="m")
    c.deck_notes.append("The notes file says the brightness baseline is hidden behind the majority line in the "
                        "validation plot. In the figure that is the one-number baseline (a0_brightness, blue); the "
                        "39-number baseline in the table (a0_energy, orange) is visible.")
    return s, "VALIDATION · TEST VERIFIED (once, 2026-12-10) · docs/RESULTS.md"


def s16_errors(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Figures", title)
    gw = (CW - 0.3) / 2
    items = [("errors/c1_scratch_cnn_all_snr_val/errors_by_snr.png", "Scratch CNN: 57 errors",
              "18 false alarms, 39 missed drones"),
             ("errors/c1b_resnet18_all_snr_val/errors_by_snr.png", "ResNet18: 30 errors",
              "8 false alarms, 22 missed drones")]
    for i, (rel, name, sub) in enumerate(items):
        x = X0 + i * (gw + 0.3)
        right = val_pill(s, x, Y0)
        add_text(s, right + 0.2, Y0 - 0.02, gw - (right - x), 0.38, name, 17, INK, bold=True)
        add_text(s, x, Y0 + 0.42, gw, 0.3, sub, 14, MUTED)
        picture_fit(s, c.fig(rel), x, Y0 + 0.78, gw, 2.75)
    y, w3 = 5.6, (CW - 0.6) / 3
    cards = [("30 of 57 · 21 of 30", "errors at −30 and −28 dB (scratch CNN · ResNet18)"),
             ("6 · 1", "errors at 0 dB and above (scratch CNN, all missed drones · ResNet18)"),
             ("17 of 30 · 4 of 57", "errors with a score above 0.9 or below 0.1 (ResNet18 · scratch CNN)")]
    for i, (num, lab) in enumerate(cards):
        stat_card(s, X0 + i * (w3 + 0.3), y, w3, 1.25, num, lab, color=BLUE, number_size=22, label_size=13)
    c.deck_notes.append("The notes file also asks for one or two rows of misclassified spectrograms; they are in "
                        "artifacts/figures/errors/<run>_val/snr_-30db.png if there is time for a backup slide.")
    return s, "VALIDATION ONLY · artifacts/figures/errors/"


def s17_limits(c: Ctx, title: str):
    s = _new_slide(c.prs, "Two Columns", title)
    half = CW / 2 - 0.2
    for i, (head, col) in enumerate([("Shows", GREEN), ("Does not show", GREY)]):
        x = X0 + i * (half + 0.4)
        add_box(s, x, Y0, 0.08, 0.42, fill=col)
        add_text(s, x + 0.25, Y0, half, 0.42, head, 22, INK, bold=True, anchor="m")
    v, t = {"bold": True, "color": VAL_COLOR}, {"bold": True, "color": TEST_COLOR}
    _bullets(_ph(s, 1), [
        "Separation of these recorded systems from this background",
        "Model comparison under added noise, macro-F1:",
        (1, [("validation: ", {}), ("ResNet18 0.979", v), (", scratch CNN ", {}), ("0.961", v),
             (", brightness rule ", {}), ("0.898", v)]),
        (1, [("test, evaluated once: ", {}), ("ResNet18 0.989", t), (", scratch CNN ", {}), ("0.956", t)]),
    ])
    _bullets(_ph(s, 2), [
        "Real-world drone detection",
        "Unknown drone types",
        "Location of anything",
        "Why ResNet18 is better: pretraining or architecture",
        "What C1b uses: the hidden-burst test was run for the scratch CNN, not for C1b",
    ])
    takeaway(s, 6.0, 0.8, [[("Labels are automatic; ", {"bold": True}),
                            ("the two classes come from different environments.", {})]], bar=VERMILLION, size=17)
    return s, "docs/CONFOUNDS_AND_LIMITATIONS.md · docs/RESULTS.md"


def s17a_improvements(c: Ctx, title: str):
    s = _new_slide(c.prs, "Title Only", title)
    cards = [
        ("Same room for both classes", "Record drone and background signals in the same real radio environment, so "
         "the room can no longer give the answer away.", VERMILLION),
        ("ResNet18 from random weights", "Tells whether ImageNet pretraining or the architecture makes ResNet18 "
         "better.", BLUE),
        ("Several random seeds", "Each model was trained once; repeats show how stable the gap between them is.",
         BLUE),
        ("Hidden-burst test on ResNet18", "Plus a control that paints over patches away from the bursts.", BLUE),
        ("Larger input images", "Images are shrunk from 640 to 224 pixels, so thin bursts fade.", BLUE),
        ("More of the data", "We used 10,407 of 333,164 images: only 50–70 test images per noise level.", BLUE),
    ]
    cols, gap = 3, 0.3
    w = (CW - (cols - 1) * gap) / cols
    h = 2.05
    for i, (head, body, col) in enumerate(cards):
        x = X0 + (i % cols) * (w + gap)
        y = Y0 + 0.05 + (i // cols) * (h + gap)
        add_box(s, x, y, w, h, fill=PANEL)
        add_box(s, x, y, w, 0.06, fill=col)
        add_text(s, x + 0.25, y + 0.25, w - 0.5, 0.5, head, 17, INK, bold=True)
        add_text(s, x + 0.25, y + 0.8, w - 0.5, h - 0.95, body, 15, BODY)
    add_text(s, X0, Y0 + 2 * h + gap + 0.2, CW, 0.4,
             "Most important first: the first card removes the confound behind our main limitation.", 14, MUTED,
             italic=True)
    return s, "docs/RESULTS.md (Not yet run) · docs/CONFOUNDS_AND_LIMITATIONS.md"


def s18_demo(c: Ctx, title: str):
    s = _new_slide(c.prs, "Closing", title)
    add_text(s, X0, Y0, CW, 0.4, "Live: the final pretrained ResNet18 on a laptop CPU", 18, BODY)
    box = add_box(s, X0, Y0 + 0.5, CW, 0.75, fill=PANEL)
    add_text(s, 0, 0, 0, 0, [[("python -m drone_rf.cli demo", {})]], 20, INK, font=MONO, anchor="m", shape=box)
    box.text_frame.margin_left = _in(0.3)
    add_text(s, X0, Y0 + 1.45, CW, 1.3, [
        [("Three test images: ", {"bold": True, "color": INK}),
         ("drone at +12 dB, background at +8 dB, drone at −30 dB (the hard case).", {})],
        [("Pixels only: ", {"bold": True, "color": INK}),
         ("the file name shows the true class for comparison; scores are uncalibrated.", {})],
        [("Models: ", {"bold": True, "color": INK}),
         ("GitHub Release models-v1, via python -m drone_rf.cli download-models", {})]],
        16, BODY, spacing=6)
    add_text(s, X0, 4.7, CW, 1.0, "Questions?", 44, INK, bold=True)
    add_text(s, X0, 6.35, CW, 0.5, "github.com/alexfreund381/drone-rf-spectrogram-classifier", 16, MUTED)
    return s, "docs/presentation/LIVE_DEMO.md · backup: notebooks/results_walkthrough.ipynb"


@dataclass
class SlideSpec:
    key: str
    section: int
    build: Callable
    title: str | None = None  # None: the title from the notes file


# Titles are taken from the notes file, except where its title names a topic instead of stating the point;
# there the headline is the notes' "one thing to remember" sentence (see docs/technical/presentation_deck.md).
SLIDES = [
    SlideSpec("1", 1, s01_title), SlideSpec("2", 1, s02_spectrogram), SlideSpec("3", 1, s03_data),
    SlideSpec("4", 1, s04_copies), SlideSpec("5", 1, s05_labels),
    SlideSpec("6", 2, s06_split), SlideSpec("7", 2, s07_baseline), SlideSpec("8", 2, s08_confound),
    SlideSpec("9", 3, s09_cnn), SlideSpec("10", 3, s10_scratch), SlideSpec("11", 3, s11_resnet),
    SlideSpec("12", 3, s12_training), SlideSpec("12a", 3, s12a_tuning), SlideSpec("12b", 3, s12b_tuning_runs),
    SlideSpec("13", 4, s13_results),
    SlideSpec("14", 4, s14_confusion, "ResNet18 has fewer false alarms and fewer missed drones than the scratch CNN"),
    SlideSpec("15", 4, s15_snr, "Both networks are nearly perfect down to about −20 dB; at −30 and −28 dB "
              "ResNet18 holds up better"),
    SlideSpec("16", 4, s16_errors, "Most mistakes are drones missed at −30 and −28 dB"),
    SlideSpec("17", 4, s17_limits), SlideSpec("17a", 4, s17a_improvements), SlideSpec("18", 4, s18_demo),
]

EXPECTED_LAYOUTS = ["Title Slide", "Diagram", "Table", "Diagram", "Table", "Diagram", "Figure", "Diagram",
                    "Diagram", "Diagram", "Diagram", "Two Figures", "Two Columns", "Table", "Table", "Two Figures",
                    "Two Figures", "Two Figures", "Two Columns", "Title Only", "Closing"]


def build_deck(out: Path, root: Path = Path(".")) -> Path:
    """Build the deck from ``root``'s notes file and figures and save it to ``out``; returns ``out``.

    Raises ``KeyError`` if a slide in SLIDES has no block in the notes file, and ``FileNotFoundError``
    if a figure is missing.
    """
    import tempfile

    Presentation, *_ = _pptx()
    root = Path(root)
    notes = parse_notes((root / NOTES_REL).read_text(encoding="utf-8"))
    prs = Presentation()
    _widen(prs)
    _set_theme(prs)
    _style_master(prs)
    _prepare_layouts(prs)
    with tempfile.TemporaryDirectory() as tmp:
        for spec in SLIDES:
            if spec.key not in notes:
                raise KeyError(f"slide {spec.key} has no block in {NOTES_REL}")
            ctx = Ctx(prs, root, Path(tmp), notes[spec.key])
            title = spec.title or notes[spec.key].title
            result = spec.build(ctx, title)
            slide, evidence = result if isinstance(result, tuple) else (result, None)
            # No footer bar on the slides (team decision, 2026-12-12): the section name and evidence tag go
            # into the speaker notes instead, and slides carry no page number.
            if spec.key != "1":
                ctx.deck_notes.append(f"Section: {SECTIONS[spec.section]}")
                if evidence:
                    ctx.deck_notes.append(f"Evidence tag: {evidence}")
            if spec.title:
                ctx.deck_notes.append(f"Notes-file title: {notes[spec.key].title}")
            set_notes(slide, speaker_notes(notes[spec.key], ctx.deck_notes))
        prs.core_properties.title = notes["1"].title
        prs.core_properties.author = "Intro to AI drone RF team"
        prs.core_properties.last_modified_by = "python -m drone_rf.cli deck"
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        prs.save(out)
    return out
