"""Download a 20,000+ document corpus with human-written test questions.

The source is SQuAD 1.1 (Rajpurkar et al., 2016, CC BY-SA 4.0): Wikipedia
passages, each with questions written by people. Every distinct passage
becomes one .txt document, and the questions become labelled test sets that
say which document holds the answer.
"""

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

SQUAD_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
)
SQUAD_FILES = ("train-v1.1.json", "dev-v1.1.json")


def download_squad() -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    for name in SQUAD_FILES:
        with urllib.request.urlopen(SQUAD_URL + name, timeout=120) as response:
            articles.extend(json.load(response)["data"])
    return articles


def write_corpus(
    articles: list[dict[str, Any]], data_directory: Path
) -> list[dict[str, str]]:
    """Write one file per distinct passage; return every labelled question."""
    sources: dict[str, str] = {}
    questions: list[dict[str, str]] = []
    for article_index, article in enumerate(articles):
        slug = re.sub(r"[^A-Za-z0-9]+", "-", article["title"]).strip("-")[:60]
        folder = f"{article_index:03d}-{slug}"
        for passage_index, paragraph in enumerate(article["paragraphs"]):
            passage = paragraph["context"].strip()
            if passage not in sources:
                source = f"squad/{folder}/{passage_index:03d}.txt"
                path = data_directory / source
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(passage, encoding="utf-8")
                sources[passage] = source
            for item in paragraph["qas"]:
                questions.append(
                    {
                        "question": item["question"].strip(),
                        "reference": item["answers"][0]["text"],
                        "source": sources[passage],
                    }
                )
    print(f"Wrote {len(sources):,} documents to {data_directory / 'squad'}")
    return questions


def write_question_sets(
    questions: list[dict[str, str]],
    output_directory: Path,
    size: int,
    seed: int = 7,
) -> None:
    """Write separate tuning and test sets, so settings aren't tuned on the test."""
    if len(questions) < 2 * size:
        raise ValueError(f"Need at least {2 * size} questions; found {len(questions)}.")
    sample = random.Random(seed).sample(questions, 2 * size)
    output_directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tune", sample[:size]), ("test", sample[size:])):
        path = output_directory / f"squad_{name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        print(f"Wrote {size:,} questions to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--questions", type=Path, default=Path("evaluation"))
    parser.add_argument("--question-count", type=int, default=1000)
    args = parser.parse_args()
    questions = write_corpus(download_squad(), args.data)
    write_question_sets(questions, args.questions, args.question_count)


if __name__ == "__main__":
    main()
