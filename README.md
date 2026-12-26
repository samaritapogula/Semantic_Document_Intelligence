# Semantic Document Intelligence

Give it a person's role, a task and a set of PDFs. It returns the five sections that help most with that task, as JSON.

It runs on a normal CPU. PyMuPDF reads the PDFs, the small `all-MiniLM-L6-v2` model compares meanings, and the final score is 70% meaning and 30% shared keywords.

## Example

`collections/collection_1/input.json`:

```json
{
  "persona": { "role": "Academic Researcher" },
  "job_to_be_done": { "task": "Write a literature review on sustainable urban transport in European cities." },
  "documents": [
    { "filename": "Final-version-Public-Transport-Declaration-Barcelona-FINAL.pdf" },
    { "filename": "SUMP_state-of-the-art_of_report.pdf" },
    { "filename": "sump_guidelines_2019_interactive_document_1.pdf" },
    { "filename": "UITP-EU-Political-priorities.pdf" }
  ]
}
```

Sections returned:

| Rank | Document | Section | Page | Score |
| --- | --- | --- | --- | --- |
| 1 | SUMP_state-of-the-art_of_report.pdf | Annex A: Reviewed EC documents and project reports | 42 | 0.6100 |
| 2 | sump_guidelines_2019_interactive_document_1.pdf | Policy context | 10 | 0.6035 |
| 3 | sump_guidelines_2019_interactive_document_1.pdf | Planning for sustainable urban mobility in Europe | 6 | 0.6033 |
| 4 | SUMP_state-of-the-art_of_report.pdf | INTRODUCTION | 4 | 0.5917 |
| 5 | Final-version-Public-Transport-Declaration-Barcelona-FINAL.pdf | The signatories of this declaration call: | 3 | 0.5848 |

`output.json` also holds the matching text of each section and a list of PDFs that could not be read, with the reason.

## Run it

With Docker, from the repository folder:

```bash
docker build -t semantic-document-intelligence .
docker run --rm -v "$(pwd)/collections:/app/collections" semantic-document-intelligence
```

The model is stored in the image, so the second command needs no internet.

Without Docker (Python 3.10 or newer; the model is downloaded on the first run):

```bash
pip install -r requirements.txt
python src/retrieval_pipeline.py
```

Both read every `collections/*/input.json` and write `output.json` next to it. The PDFs can be beside `input.json` or in any subfolder. Use `--base-path` for another folder. The settings `SEMANTIC_WEIGHT`, `KEYWORD_WEIGHT` and `TOP_K` can be changed with environment variables.

## How good is it?

`evaluation/queries.json` holds 12 questions. For each one it lists the pages that count as right and the rule used to decide. The labels were drafted by an AI assistant that read the PDFs, and they were written before the current version of the program was run. They still need a review by a person.

Precision@5 is the share of the five returned sections whose matching text starts on a right page.

| Scoring | Mean Precision@5 |
| --- | --- |
| random sections | 0.19 |
| keyword only 0/100 | 0.32 |
| balanced 50/50 | 0.43 |
| **hybrid 70/30 (default)** | **0.42** |
| semantic-heavy 90/10 | 0.45 |
| semantic only 100/0 | 0.47 |

What this shows:

- The ranking finds about twice as many right sections as random picking: 25 of 60 against about 11.
- Keywords alone are clearly weaker than the model.
- The 70/30 mix is **not** proven to be the best. The gap to "semantic only" is 3 sections out of 60, too small to choose a winner with 12 questions. The default stays until there are more questions.

| Collection | Role | Precision@5 | Random |
| --- | --- | --- | --- |
| 1 | Academic Researcher | 0.60 | 0.43 |
| 1 | City Transport Planner | 0.00 | 0.06 |
| 1 | City Finance Officer | 0.60 | 0.04 |
| 1 | Public Health Officer | 0.60 | 0.06 |
| 1 | Monitoring Officer | 0.40 | 0.04 |
| 1 | National Policy Adviser | 0.20 | 0.11 |
| 1 | Training Manager | 0.40 | 0.09 |
| 2 | Educational Content Developer | 0.80 | 0.72 |
| 2 | College Teacher | 0.60 | 0.26 |
| 3 | Business Analyst | 0.40 | 0.28 |
| 3 | Junior Business Analyst | 0.20 | 0.10 |
| 3 | Requirements Manager | 0.20 | 0.08 |

To repeat it, and to see every returned section marked right or wrong:

```bash
python scripts/evaluate_retrieval.py
```

GitHub runs the tests, these scores and the Docker build on every pull request. The scores are on the summary page of each run.

## Speed and memory

Measured on a GitHub test machine (Linux, no graphics card) with `python scripts/benchmark.py`. Another run on a different GitHub machine took twice as long.

| Collection | PDFs | Pages | Time | Peak memory so far |
| --- | --- | --- | --- | --- |
| 1 | 4 | 232 | 11.8 s | 978 MB |
| 2 | 2 | 25 | 0.8 s | 978 MB |
| 3 | 1 | 56 | 2.4 s | 982 MB |

## How it works

```mermaid
flowchart LR
    A["PDFs + input.json"] --> B["Read lines in order, drop page headers"]
    B --> C["Find headings, group text into sections"]
    C --> D["Split long sections into parts of about 180 words"]
    E["Role + task"] --> F["6 prompts, averaged"]
    D --> G["Score each part: 70% meaning + 30% keywords"]
    F --> G
    G --> H["Best part of each section, top 5"]
    H --> I["output.json"]
```

1. **Reading.** Two-column pages are read left column first. Text that repeats at the top or bottom of the pages is removed. A heading is a short line that is larger than the normal text or fully bold. A section runs until the next heading, also over page ends.
2. **Scoring.** The model reads only about 256 tokens (roughly 180 words) at a time, so long sections are scored in parts and keep their best part. Keywords are whole words from the role and task, without filler words such as "the".
3. **Choosing.** At most two sections come from the same PDF. If places stay empty, the next best sections fill them.

## Known limits

- **One PDF with most of the answers.** The two-per-PDF rule adds variety, but it hurts when all right pages are in one PDF. The City Transport Planner and Monitoring Officer questions cannot score above 0.40 for this reason.
- **Too general.** For the City Transport Planner, the program found sections about mobility plans in general, but none about involving citizens, so it scored 0.
- **Repeated headings.** Some PDFs use titles such as "Rationale" or "Tasks" in every chapter. The section is found, but its title says little.
- **Scanned PDFs** have no text to read. They are skipped and listed under `skipped_documents`. There is no text recognition (OCR).
- **More than two columns** on a page can be read in the wrong order.
- **Other languages.** The model was trained mainly on English.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests make their own small PDFs and use a stand-in model, so they need no download.

## Sample PDFs

The PDFs belong to their authors and are here only as test material.

| PDF | Owner | Sharing terms stated in the PDF |
| --- | --- | --- |
| SUMP guidelines, 2nd edition (2019) | Rupprecht Consult | CC BY-NC-ND 4.0 |
| Course-Based Student Learning Outcomes Modules (2009) | Ruth Benander and CET&L, University of Cincinnati | Free to use with credit |
| IQBBA Foundation Level Syllabus 3.0 (2018) | International Qualifications Board for Business Analysis | May be copied with credit |
| The State-of-the-Art of Sustainable Urban Mobility Plans (2012) | Rupprecht Consult and Edinburgh Napier University, for the EU project ELTISplus | None stated |
| Declaration for Sustainable and Attractive Public Transport (2024) | Eurocities and the signing cities | None stated |
| Public Transport Sector Priorities 2024-2029 | UITP | None stated |
| Course Learning Objectives guide (2018) | Bates College | None stated |
