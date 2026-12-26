"""Small generated PDFs and a stand-in model, so no download is needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import evaluate_retrieval
import retrieval_pipeline as rp

BODY = "Buses and trams carry many people through the busy city every single day."


class FakeModel:
    """Meaning = how many letters of each kind a text has. Enough to test the plumbing."""

    def encode(self, texts, **_):
        vectors = np.array([[t.casefold().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_pdf(path, pages, **save):
    """Each page is a list of (x, y, text, size, bold)."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=600, height=800)
        for x, y, text, size, bold in lines:
            page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, **save)
    doc.close()


def body(y, text=BODY, x=50):
    return (x, y, text, 11, False)


def make_collection(root, names, task="Plan city buses."):
    root.mkdir(parents=True, exist_ok=True)
    (root / "input.json").write_text(json.dumps({
        "persona": {"role": "Planner"},
        "job_to_be_done": {"task": task},
        "documents": [{"filename": n} for n in names],
    }))
    return root / "input.json"


def sections(tmp_path, pages):
    make_pdf(tmp_path / "a.pdf", pages)
    return rp.read_pdf(tmp_path / "a.pdf")


def titles(parts):
    return [p["section_title"] for p in parts]


def test_numbered_heading_is_found(tmp_path):
    parts = sections(tmp_path, [[(50, 60, "2.1 internal analysis", 16, True), body(90), body(110)]])
    assert titles(parts) == ["2.1 internal analysis"]


def test_heading_may_end_with_an_exclamation_mark(tmp_path):
    parts = sections(tmp_path, [[(50, 60, "Staff", 16, True), body(90), (50, 130, "Trams need money!", 16, True), body(160)]])
    assert titles(parts) == ["Staff", "Trams need money!"]


def test_section_continues_on_the_next_page(tmp_path):
    parts = sections(tmp_path, [
        [(50, 60, "Funding", 16, True), body(120)],
        [body(60, "The second page still talks about funding for the new tram line.")],
        [(50, 60, "Health", 16, True), body(120)],
    ])
    assert titles(parts) == ["Funding", "Health"]
    assert "second page still talks" in parts[0]["text"]


def test_text_before_the_first_heading_is_kept(tmp_path):
    parts = sections(tmp_path, [[body(60, "Opening words that come before any heading at all in here."), body(80),
                                 (50, 120, "Funding", 16, True), body(150)]])
    assert titles(parts) == ["Opening words that come before any heading at all in here.", "Funding"]


def test_body_size_line_is_not_a_heading_because_another_line_is_bold(tmp_path):
    parts = sections(tmp_path, [[(50, 60, "Funding", 11, True), body(80, "Money comes from"), body(100), body(120)]])
    assert titles(parts) == ["Funding"]


def test_heading_on_two_lines_is_joined(tmp_path):
    parts = sections(tmp_path, [[(50, 60, "Public transport priorities for", 20, True),
                                 (50, 84, "the next five years", 20, True), body(120), body(140)]])
    assert titles(parts) == ["Public transport priorities for the next five years"]


def test_contents_lines_are_dropped(tmp_path):
    parts = sections(tmp_path, [[(50, 60, "1 Introduction ................ 4", 16, True),
                                 (50, 100, "1 Introduction", 16, True), body(130), body(150)]])
    assert titles(parts) == ["1 Introduction"]
    assert "...." not in parts[0]["text"]


def test_two_columns_are_read_one_after_the_other(tmp_path):
    left = [body(100 + 20 * i, f"left{i} buses run on time", 40) for i in range(4)]
    right = [body(100 + 20 * i, f"right{i} trams run on time", 330) for i in range(4)]
    mixed = [line for pair in zip(left, right) for line in pair]
    text = sections(tmp_path, [[(40, 60, "Transport in the city and in the region around it", 18, True), *mixed]])[0]["text"]
    order = [text.index(word) for word in ("left0", "left3", "right0", "right3")]
    assert order == sorted(order)


def test_repeated_header_is_removed_and_one_page_pdf_works(tmp_path):
    pages = [[(50, 30, f"City report page {n}", 11, False), (50, 80, f"Topic {w}", 16, True), body(110), body(130)]
             for n, w in enumerate(("one", "two", "three"), 1)]
    parts = sections(tmp_path, pages)
    assert titles(parts) == ["Topic one", "Topic two", "Topic three"]
    assert not any("City report" in p["text"] for p in parts)
    assert titles(sections(tmp_path, pages[:1]))[-1] == "Topic one"


def test_chapter_name_in_the_page_header_is_not_a_heading(tmp_path):
    pages = [[(50, 40, "CHAPTER TWO" if n < 3 else "CHAPTER NINE", 16, True), body(120, f"Page {n} says that {BODY}"), body(140)]
             for n in range(9)]
    pages[0].insert(1, (50, 90, "Funding", 16, True))
    assert set(titles(sections(tmp_path, pages))) == {"Funding"}


def test_bold_words_at_the_start_of_a_sentence_are_not_a_heading(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Funding", fontsize=16, fontname="hebo")
    page.insert_htmlbox((50, 90, 500, 200), f"<p style='font-size:11px'><b>Develop seamless links</b> of buses. {BODY} {BODY}</p>")
    doc.save(tmp_path / "a.pdf")
    assert titles(rp.read_pdf(tmp_path / "a.pdf")) == ["Funding"]


def test_word_cut_by_a_soft_hyphen_is_joined():
    assert rp.join_lines(["sustain\u00ad", "able cities"]) == "sustainable cities"


def test_long_section_is_split_and_each_part_knows_its_page(tmp_path):
    lines = [body(90 + 20 * i) for i in range(30)]
    parts = sections(tmp_path, [[(50, 60, "Funding", 16, True), *lines], lines])
    assert len(parts) > 2
    assert {p["section_title"] for p in parts} == {"Funding"}
    assert {p["page_number"] for p in parts} == {1}
    assert parts[0]["part_page"] == 1 and parts[-1]["part_page"] == 2
    assert all(len(p["text"].split()) <= rp.MAX_PART_WORDS + 20 for p in parts)


def test_keywords_match_whole_words_without_punctuation_or_filler():
    assert rp.keywords("Plan the art of cities.") == {"plan", "art", "cities"}
    assert rp.keyword_score("A start for our party", {"art"}) == 0
    assert rp.keyword_score("European Cities, today", {"cities", "art"}) == 0.5


def part(document, title, number):
    return {"document": document, "section_title": title, "section": number, "page_number": 1, "part_page": 1, "text": ""}


def test_sections_with_the_same_or_similar_title_are_all_kept():
    parts = [part("a.pdf", "Tasks", 0), part("a.pdf", "Tasks", 1), part("b.pdf", "Task", 0), part("c.pdf", "परिवहन", 0)]
    assert len(rp.select_sections(parts, [4, 3, 2, 1], 5)) == 4


def test_two_per_document_first_then_free_places_are_filled():
    parts = [part("a.pdf", f"A{i}", i) for i in range(4)] + [part("b.pdf", "B", 0)]
    chosen = [c["section_title"] for _, c in rp.select_sections(parts, [9, 8, 7, 6, 1], 4)]
    assert chosen == ["A0", "A1", "A2", "B"]


def test_a_long_section_is_returned_once_with_its_best_part():
    parts = [{**part("a.pdf", "A", 0), "part_page": 1}, {**part("a.pdf", "A", 0), "part_page": 2}]
    assert [c["part_page"] for _, c in rp.select_sections(parts, [1, 2], 5)] == [2]


def test_bad_pdfs_are_skipped_and_reported(tmp_path):
    make_pdf(tmp_path / "pdf" / "good.pdf", [[(50, 60, "Funding", 16, True), body(90), body(110)]])
    make_pdf(tmp_path / "pdf" / "locked.pdf", [[body(90)]], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    make_pdf(tmp_path / "pdf" / "scanned.pdf", [[]])
    make_pdf(tmp_path / "pdf" / "tiny.pdf", [[body(90, "Only three words")]])
    (tmp_path / "pdf" / "damaged.pdf").write_bytes(b"not a pdf")
    names = ["good.pdf", "locked.pdf", "scanned.pdf", "tiny.pdf", "damaged.pdf", "missing.pdf"]
    result = rp.process_collection(make_collection(tmp_path, names), FakeModel())
    assert [s["document"] for s in result["extracted_sections"]] == ["good.pdf"]
    assert [s["document"] for s in result["metadata"]["skipped_documents"]] == names[1:]


def test_pdfs_beside_input_json_or_in_a_subfolder(tmp_path):
    page = [[(50, 60, "Funding", 16, True), body(90), body(110)]]
    make_pdf(tmp_path / "beside.pdf", page)
    make_pdf(tmp_path / "deep" / "er" / "inside.pdf", page)
    result = rp.process_collection(make_collection(tmp_path, ["beside.pdf", "inside.pdf"]), FakeModel())
    assert result["metadata"]["skipped_documents"] == []


def test_a_broken_collection_does_not_stop_the_others(tmp_path):
    make_pdf(tmp_path / "b" / "a.pdf", [[(50, 60, "Funding", 16, True), body(90), body(110)]])
    make_collection(tmp_path / "b", ["a.pdf"])
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "input.json").write_text("{")
    assert rp.run_on_all_collections(tmp_path, FakeModel()) == 1
    saved = json.loads((tmp_path / "b" / "output.json").read_text())
    assert saved["extracted_sections"][0]["section_title"] == "Funding"


def test_no_collections_is_an_error(tmp_path):
    assert rp.run_on_all_collections(tmp_path, FakeModel()) == 1


def test_prompts_do_not_push_education():
    text = " ".join(rp.generate_dynamic_queries("Planner", "Plan city buses.")).casefold()
    assert not any(word in text for word in ("learning", "student", "instructional", "outcomes", "buses.?", "buses. "))


def test_precision_counts_sections_whose_page_is_in_the_answer_key():
    chosen = [(1, {**part("a.pdf", "A", n), "part_page": page}) for n, page in enumerate((2, 5, 6, 9))]
    assert evaluate_retrieval.precision(chosen, {"a.pdf": ["2-4", "6"]}, k=5) == 2 / 5


@pytest.mark.parametrize("query", json.loads((ROOT / "evaluation" / "queries.json").read_text()), ids=lambda q: q["role"])
def test_answer_key_names_real_files(query):
    listed = json.loads((ROOT / "collections" / query["collection"] / "input.json").read_text())["documents"]
    assert set(query["relevant_pages"]) <= {d["filename"] for d in listed}
    assert all((ROOT / "collections" / query["collection"] / "pdf" / name).exists() for name in query["relevant_pages"])
