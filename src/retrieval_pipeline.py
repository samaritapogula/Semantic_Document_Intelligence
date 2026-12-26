# PDF Retrieval Pipeline

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pymupdf
from sentence_transformers import SentenceTransformer

MAX_HEADING_WORDS = 12
MAX_JOINED_HEADING_WORDS = 20
MAX_SECTIONS_PER_DOCUMENT = 2
MIN_SECTION_WORDS = 10
MAX_PART_WORDS = 180  # the model reads about 256 tokens and ignores the rest
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3
TOP_K = 5
STOP_WORDS = set("a an and are as at by for from in into is it of on or that the this to with".split())
LIST_MARKER = re.compile(r'\d+(\.\d+)*[.)]?|[^\w\s]')
NUMBERED = re.compile(r'\d+(\.\d+)*[.)]?\s+[^\W\d]')
CONTENTS_LINE = re.compile(r'\.{4,}|…{2,}|(\. ){4,}')


def clean_text(text):
    text = re.sub(r'[\x00-\x1F\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def join_lines(texts):
    return re.sub(r'\xad\s*', '', " ".join(texts))  # a soft hyphen marks a word cut at the line end


def words_in(text):
    return set(re.findall(r'\w+', text.casefold()))


def keywords(text):
    return words_in(text) - STOP_WORDS


def keyword_score(text, wanted):
    return len(wanted & words_in(text)) / len(wanted) if wanted else 0.0


def is_heading_like(text):
    starts_well = (text[0].isalpha() and not text[0].islower()) or NUMBERED.match(text)
    return bool(starts_well) and len(text.split()) <= MAX_HEADING_WORDS and text[-1] not in ".,;"


def generate_dynamic_queries(role: str, task: str):
    role = role.strip()
    task = task.strip().rstrip(".")
    return [
        f"What parts of the document help a {role} to {task}?",
        f"Which sections are most useful for a {role} when trying to {task}?",
        f"As a {role}, which content supports the task to {task}?",
        f"Extract sections that describe how to {task} from a {role}'s perspective.",
        f"Which parts of the document explain what users should know or be able to do for {task}?",
        f"What parts of this document clearly support the goal to {task}?"
    ]


def in_reading_order(lines, page_width):
    """Left column before right column, between lines that cross the middle of the page."""
    # shortcut: two columns only, needs real column detection for three or more
    middle, margin = page_width / 2, page_width * 0.05
    ordered, left, right = [], [], []
    for line in sorted(lines, key=lambda line: line["top"]):
        if line["left"] < middle - margin and line["right"] > middle + margin:
            ordered += left + right + [line]
            left, right = [], []
        else:
            (left if line["left"] + line["right"] < page_width else right).append(line)
    return ordered + left + right


def read_page(page, page_number):
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for raw in block.get("lines", []):  # pictures have no lines
            text = clean_text("".join(s["text"] for s in raw["spans"]))
            if not text:
                continue
            longest = max(raw["spans"], key=lambda s: len(s["text"].strip()))
            left, top, right, bottom = raw["bbox"]
            line = {
                "text": text,
                "size": round(longest["size"]),
                "bold": all(s["flags"] & 16 for s in raw["spans"] if s["text"].strip()),
                "page": page_number,
                "at_edge": top < page.rect.height * 0.1 or bottom > page.rect.height * 0.9,
                "left": left, "top": top, "right": right, "bottom": bottom
            }
            # PyMuPDF cuts "2.1    Internal Analysis" in two at the wide gap, so put the number or bullet back
            if lines and LIST_MARKER.fullmatch(lines[-1]["text"]) and abs(lines[-1]["top"] - top) < (bottom - top) / 2:
                marker = lines.pop()
                line.update(text=f"{marker['text']} {text}", left=marker["left"])
            lines.append(line)
    return in_reading_order(lines, page.rect.width)


def without_headers_and_contents(lines, page_count):
    def keys(line):  # same text at the same height, once exact and once with any page number
        return ("exact", line["text"], round(line["top"])), ("any", re.sub(r'\d+', '#', line["text"]), round(line["top"]))

    pages = {(key, line["page"]) for line in lines if line["at_edge"] for key in keys(line)}
    pages_with = Counter(key for key, _ in pages)

    def is_header(line):
        exact, any_number = (pages_with[key] for key in keys(line))
        return line["at_edge"] and (exact >= 3 or (any_number >= 2 and any_number > page_count / 2))

    return [line for line in lines if not CONTENTS_LINE.search(line["text"]) and not is_header(line)]


def find_sections(lines):
    """Group lines under headings. Text without a heading gets one section per page, named after its first line."""
    letters_per_style = Counter()
    for line in lines:
        letters_per_style[line["size"], line["bold"]] += len(line["text"])
    body_size, body_bold = letters_per_style.most_common(1)[0][0]

    found = []
    for line in lines:
        section = found[-1] if found else None
        is_heading_style = line["size"] > body_size or (line["bold"] and not body_bold and line["size"] == body_size)

        if is_heading_style and section and section["heading"] and not section["lines"]:
            last = section["heading"]
            joined = f"{section['title']} {line['text']}"
            if (
                (last["size"], last["bold"], last["page"]) == (line["size"], line["bold"], line["page"])
                and 0 <= line["top"] - last["top"] < 2 * (last["bottom"] - last["top"])
                and (line["size"] > body_size or line["text"][0].islower())
                and not NUMBERED.match(line["text"])
                and len(joined.split()) <= MAX_JOINED_HEADING_WORDS
            ):
                section.update(title=joined, heading=line)
                continue

        if is_heading_style and is_heading_like(line["text"]):
            found.append({"title": line["text"], "page": line["page"], "heading": line, "lines": []})
            continue

        if not section or (not section["heading"] and section["page"] != line["page"]):
            title = " ".join(line["text"].split()[:MAX_HEADING_WORDS])
            section = {"title": title, "page": line["page"], "heading": None, "lines": []}
            found.append(section)
        section["lines"].append(line)
    return found


def split_into_parts(lines):
    parts = []
    for line in lines:
        if not parts or parts[-1]["words"] + len(line["text"].split()) > MAX_PART_WORDS:
            parts.append({"page": line["page"], "words": 0, "text": []})
        parts[-1]["words"] += len(line["text"].split())
        parts[-1]["text"].append(line["text"])
    if len(parts) > 1 and parts[-1]["words"] < MIN_SECTION_WORDS:
        parts[-2]["text"] += parts.pop()["text"]
    return parts


def read_pdf(path):
    """Return the text parts of a PDF. Raises an error if the PDF cannot be read."""
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("needs a password")
        lines = [line for number, page in enumerate(doc, 1) for line in read_page(page, number)]
        page_count = doc.page_count
    if not lines:
        raise ValueError("no text found, probably a scan")

    result = []
    for number, section in enumerate(find_sections(without_headers_and_contents(lines, page_count) or lines)):
        if len(" ".join(line["text"] for line in section["lines"]).split()) < MIN_SECTION_WORDS:
            continue
        for part in split_into_parts(section["lines"]):
            result.append({
                "document": Path(path).name,
                "section": number,
                "section_title": join_lines([section["title"]]),
                "page_number": section["page"],
                "part_page": part["page"],
                "text": join_lines(part["text"])
            })
    if not result:
        raise ValueError(f"no section with at least {MIN_SECTION_WORDS} words")
    return result


def read_documents(folder, filenames):
    """Look for each PDF in the folder and its subfolders. Return the text parts and the PDFs that were skipped."""
    parts, skipped = [], []
    for filename in filenames:
        path = next((p for p in sorted(Path(folder).rglob("*.[pP][dD][fF]")) if p.name == filename), None)
        try:
            if path is None:
                raise ValueError("file not found")
            parts += read_pdf(path)
        except (RuntimeError, ValueError, OSError) as error:  # PyMuPDF errors are RuntimeErrors
            skipped.append({"document": filename, "reason": str(error)})
            print(f"Skipped {filename}: {error}")
    return parts, skipped


def embed(model, texts):
    return model.encode(texts, normalize_embeddings=True)


def embed_parts(model, parts):
    return embed(model, [f"{p['section_title']}\n{p['text']}" for p in parts])


def score_parts(parts, part_vectors, role, task, model, semantic_weight=SEMANTIC_WEIGHT, keyword_weight=KEYWORD_WEIGHT):
    query_vector = embed(model, generate_dynamic_queries(role, task)).mean(axis=0)
    query_vector = query_vector / (query_vector @ query_vector) ** 0.5
    wanted = keywords(f"{role} {task}")
    return [
        semantic_weight * float(vector @ query_vector)
        + keyword_weight * keyword_score(f"{part['section_title']} {part['text']}", wanted)
        for part, vector in zip(parts, part_vectors)
    ]


def select_sections(parts, scores, top_k=TOP_K, max_per_doc=MAX_SECTIONS_PER_DOCUMENT):
    """Best part of each section. At most max_per_doc per PDF unless places stay empty."""
    chosen, spare, seen, per_document = [], [], set(), Counter()
    for score, part in sorted(zip(scores, parts), key=lambda pair: pair[0], reverse=True):
        section = (part["document"], part["section"])
        if section in seen:
            continue
        seen.add(section)
        per_document[part["document"]] += 1
        (chosen if per_document[part["document"]] <= max_per_doc else spare).append((score, part))
    chosen = chosen[:top_k]
    chosen += spare[:top_k - len(chosen)]
    return sorted(chosen, key=lambda pair: pair[0], reverse=True)


def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')


def process_collection(input_json_path, model, semantic_weight=SEMANTIC_WEIGHT, keyword_weight=KEYWORD_WEIGHT, top_k=TOP_K):
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    role = input_data['persona']['role']
    task = input_data['job_to_be_done']['task']
    pdfs = [doc['filename'] for doc in input_data['documents']]

    parts, skipped = read_documents(Path(input_json_path).parent, pdfs)
    selected = []
    if parts:
        scores = score_parts(parts, embed_parts(model, parts), role, task, model, semantic_weight, keyword_weight)
        selected = select_sections(parts, scores, top_k)

    return {
        "metadata": {
            "input_documents": pdfs,
            "skipped_documents": skipped,
            "persona": role,
            "job_to_be_done": task,
            "processing_timestamp": datetime.now().isoformat()
        },
        "extracted_sections": [
            {
                "document": part['document'],
                "section_title": part['section_title'],
                "importance_rank": rank,
                "page_number": part['page_number'],
                "relevance_score": round(score, 4)
            } for rank, (score, part) in enumerate(selected, 1)
        ],
        "subsection_analysis": [
            {
                "document": part['document'],
                "refined_text": part['text'],
                "page_number": part['part_page']
            } for _, part in selected
        ]
    }


def run_on_all_collections(base_path, model=None):
    """Return 0 if every collection worked, otherwise 1."""
    input_files = sorted(Path(base_path).glob("*/input.json"))
    if not input_files:
        print(f"No */input.json found in {base_path}")
        return 1

    semantic_weight = float(os.getenv("SEMANTIC_WEIGHT", SEMANTIC_WEIGHT))
    keyword_weight = float(os.getenv("KEYWORD_WEIGHT", KEYWORD_WEIGHT))
    top_k = int(os.getenv("TOP_K", TOP_K))
    model = model or load_model()
    failed = 0
    for input_file in input_files:
        print(f"Processing: {input_file}")
        try:
            result = process_collection(input_file, model, semantic_weight, keyword_weight, top_k)
            output_file = input_file.with_name("output.json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"Saved: {output_file}")
        except (KeyError, TypeError, ValueError, OSError) as error:
            failed += 1
            print(f"Failed: {input_file}: {error!r}")
    print(f"{len(input_files) - failed} of {len(input_files)} collections processed.")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "collections",
        help="Folder containing the collection folders"
    )
    raise SystemExit(run_on_all_collections(parser.parse_args().base_path))
