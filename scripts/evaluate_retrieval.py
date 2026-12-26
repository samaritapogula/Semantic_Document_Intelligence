#!/usr/bin/env python3
"""Score the ranking against evaluation/queries.json, for several scoring weights and for random picks."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retrieval_pipeline import embed_parts, load_model, read_documents, score_parts, select_sections

WEIGHTS = {
    "keyword only 0/100": (0.0, 1.0),
    "balanced 50/50": (0.5, 0.5),
    "hybrid 70/30": (0.7, 0.3),
    "semantic-heavy 90/10": (0.9, 0.1),
    "semantic only 100/0": (1.0, 0.0),
}
DEFAULT = "hybrid 70/30"
RANDOM_ROUNDS = 200
K = 5


def is_relevant(part, relevant_pages):
    ranges = [r.split("-") for r in relevant_pages.get(part["document"], [])]
    return any(int(r[0]) <= part["part_page"] <= int(r[-1]) for r in ranges)


def precision(chosen, relevant_pages, k=K):
    return sum(is_relevant(part, relevant_pages) for _, part in chosen[:k]) / k


def mean(values):
    return sum(values) / len(values)


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    queries = json.loads((ROOT / "evaluation" / "queries.json").read_text(encoding="utf-8"))
    model = load_model()
    rng = random.Random(0)
    collections = {}
    results = {name: [] for name in ["random sections", *WEIGHTS]}
    returned = []

    for query in queries:
        name = query["collection"]
        if name not in collections:
            folder = ROOT / "collections" / name
            listed = json.loads((folder / "input.json").read_text(encoding="utf-8"))["documents"]
            parts, skipped = read_documents(folder, [d["filename"] for d in listed])
            if skipped:
                raise SystemExit(f"Cannot score: {skipped}")
            collections[name] = parts, embed_parts(model, parts)
        parts, vectors = collections[name]

        for variant, weights in WEIGHTS.items():
            scores = score_parts(parts, vectors, query["role"], query["task"], model, *weights)
            chosen = select_sections(parts, scores, K)
            results[variant].append(precision(chosen, query["relevant_pages"]))
            if variant == DEFAULT:
                returned += [
                    [query["role"], "yes" if is_relevant(part, query["relevant_pages"]) else "no",
                     part["document"], str(part["part_page"]), part["section_title"], f"{score:.4f}"]
                    for score, part in chosen
                ]
        results["random sections"].append(mean([
            precision(select_sections(parts, [rng.random() for _ in parts], K), query["relevant_pages"])
            for _ in range(RANDOM_ROUNDS)
        ]))

    print_table(["Scoring", f"Mean Precision@{K}"], [[name, f"{mean(values):.2f}"] for name, values in results.items()])
    print()
    print_table(
        ["Collection", "Role", "Task", f"Precision@{K}", "Random"],
        [[q["collection"], q["role"], q["task"], f"{score:.2f}", f"{chance:.2f}"]
         for q, score, chance in zip(queries, results[DEFAULT], results["random sections"])],
    )
    print()
    print_table(["Role", "Right?", "Document", "Page", "Section", "Score"], returned)


if __name__ == "__main__":
    main()
