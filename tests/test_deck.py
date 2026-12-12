"""The slide deck builder: it builds, uses the named layouts, fills every slide's notes, and writes no
number on a slide that is not in PRESENTATION_NOTES.md. Reads only committed files (the notes file and
artifacts/figures); no dataset, no network."""

import re
from pathlib import Path

import pytest

pptx = pytest.importorskip("pptx")

from drone_rf.deck import EXPECTED_LAYOUTS, LAYOUTS, NOTES_REL, SLIDES, build_deck, parse_notes, speaker_notes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in NUMBER.findall(text)}


@pytest.fixture(scope="module")
def deck(tmp_path_factory):
    out = build_deck(tmp_path_factory.mktemp("deck") / "deck.pptx", ROOT)
    return pptx.Presentation(str(out))


@pytest.fixture(scope="module")
def notes_text():
    return (ROOT / NOTES_REL).read_text(encoding="utf-8")


def _slide_texts(slide):
    """Text written on the slide (shapes, tables, chart values); speaker notes and slide numbers excluded."""
    for shape in slide.shapes:
        ph = shape.placeholder_format if shape.is_placeholder else None
        if ph is not None and "SLIDE_NUMBER" in str(ph.type):
            continue
        if shape.has_text_frame:
            yield shape.text_frame.text
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    yield cell.text
        if getattr(shape, "has_chart", False) and shape.has_chart:
            for series in shape.chart.plots[0].series:
                yield " ".join(f"{v:.3f}" for v in series.values)


def test_slide_count_matches_the_notes_file(deck, notes_text):
    assert len(deck.slides) == len(SLIDES) == 20
    assert [s.key for s in SLIDES] == list(parse_notes(notes_text))


def test_master_has_the_named_layouts_and_slides_use_them(deck):
    assert [lo.name for lo in deck.slide_layouts] == [
        "Title Slide", "Title and Content", "Two Columns", "Two Figures", "Title Only", "Table", "Figure", "Diagram",
        "Closing",
    ]
    assert set(LAYOUTS) == {lo.name for lo in deck.slide_layouts}
    assert [s.slide_layout.name for s in deck.slides] == EXPECTED_LAYOUTS


def test_slide_is_16_by_9_and_theme_uses_office_fonts(deck):
    assert (deck.slide_width, deck.slide_height) == (12192000, 6858000)
    theme = deck.slide_master.part.part_related_by(pptx.opc.constants.RELATIONSHIP_TYPE.THEME).blob.decode()
    assert 'typeface="Calibri"' in theme and "Lecture Light" in theme


def test_every_slide_has_speaker_notes(deck, notes_text):
    notes = parse_notes(notes_text)
    for slide, spec in zip(deck.slides, SLIDES, strict=True):
        text = slide.notes_slide.notes_text_frame.text
        assert len(text) > 80, spec.key
        say = notes[spec.key].get("say")
        if say:  # the spoken text is copied verbatim, first
            assert text.startswith(say.replace("**", "").replace("`", "")[:60]), spec.key
        else:
            assert text.startswith("[No spoken text"), spec.key


def test_titles_come_from_the_notes_file(deck, notes_text):
    notes = parse_notes(notes_text)
    for slide, spec in zip(deck.slides, SLIDES, strict=True):
        assert slide.shapes.title.text == (spec.title or notes[spec.key].title), spec.key


def test_every_number_on_a_slide_is_in_the_notes_file(deck, notes_text):
    allowed = _numbers(notes_text)
    for slide, spec in zip(deck.slides, SLIDES, strict=True):
        found = set().union(*(_numbers(t) for t in _slide_texts(slide)))
        assert found <= allowed, f"slide {spec.key}: {sorted(found - allowed)} not in PRESENTATION_NOTES.md"


def test_test_split_numbers_are_marked(deck):
    for slide, spec in zip(deck.slides, SLIDES, strict=True):
        text = " ".join(_slide_texts(slide))
        if spec.key in ("13", "14", "15"):
            assert "VALIDATION" in text and "TEST" in text, spec.key


def test_no_shape_leaves_the_slide(deck):
    w, h = deck.slide_width, deck.slide_height
    for slide, spec in zip(deck.slides, SLIDES, strict=True):
        for shape in slide.shapes:
            if shape.left is None:  # placeholder that inherits its position
                continue
            assert 0 <= shape.left and shape.left + shape.width <= w + 1, (spec.key, shape.name)
            assert 0 <= shape.top and shape.top + shape.height <= h + 1, (spec.key, shape.name)


def test_parse_notes_reads_fields_and_handoff():
    text = """# Notes

## Slide 1: A claim

**The one thing the audience should remember:** One thing.

**Say:** Spoken
over two lines.

**Evidence:** VERIFIED, `file.csv`

*Handoff:* "Next."

---

## Slide 2a: Another claim

**On the slide:**
- bullet
"""
    notes = parse_notes(text)
    assert list(notes) == ["1", "2a"]
    assert notes["1"].title == "A claim"
    assert notes["1"].get("say") == "Spoken\nover two lines."
    assert notes["1"].handoff == '"Next."'
    composed = speaker_notes(notes["1"], ["extra"])
    assert composed.startswith("Spoken") and composed.endswith('Handoff: "Next."')
    assert "Evidence" not in composed and "extra" not in composed  # only things to say, no file pointers
    assert speaker_notes(notes["2a"], []).startswith("[No spoken text")
    with pytest.raises(ValueError):
        parse_notes("no slides here")
