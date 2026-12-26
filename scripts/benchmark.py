#!/usr/bin/env python3
"""Measure time per collection and peak memory. Linux and macOS only."""

import json
import platform
import resource
import sys
import time

import pymupdf
from evaluate_retrieval import ROOT, print_table
from retrieval_pipeline import load_model, process_collection


def peak_memory_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)  # macOS reports bytes, Linux kilobytes


def count_pages(path):
    with pymupdf.open(path) as doc:
        return doc.page_count


def main():
    start = time.perf_counter()
    model = load_model()
    load_seconds = time.perf_counter() - start

    rows = []
    for input_file in sorted((ROOT / "collections").glob("*/input.json")):
        start = time.perf_counter()
        process_collection(input_file, model)
        seconds = time.perf_counter() - start
        names = {d["filename"] for d in json.loads(input_file.read_text(encoding="utf-8"))["documents"]}
        pages = [count_pages(p) for p in input_file.parent.rglob("*.pdf") if p.name in names]
        rows.append([input_file.parent.name, str(len(pages)), str(sum(pages)), f"{seconds:.2f}s", f"{peak_memory_mb():.0f} MB"])

    print(f"Machine: {platform.platform()}, Python {platform.python_version()}")
    print(f"Model load time: {load_seconds:.2f}s")
    print()
    print_table(["Collection", "PDFs", "Pages", "Processing time", "Peak memory so far"], rows)


if __name__ == "__main__":
    main()
