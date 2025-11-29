import json
from pathlib import Path

import pytest

import corpus

ARTICLES = [
    {
        "title": "Café / Culture",
        "paragraphs": [
            {
                "context": "Coffee came first.",
                "qas": [
                    {"question": "What came first?", "answers": [{"text": "Coffee"}]}
                ],
            },
            {
                "context": "Coffee came first.",
                "qas": [
                    {"question": "Which drink led?", "answers": [{"text": "Coffee"}]}
                ],
            },
        ],
    }
]


def test_corpus_deduplicates_passages_and_labels_questions(tmp_path: Path) -> None:
    questions = corpus.write_corpus(ARTICLES, tmp_path)

    files = list(tmp_path.rglob("*.txt"))
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == "Coffee came first."
    assert {row["source"] for row in questions} == {
        files[0].relative_to(tmp_path).as_posix()
    }


def test_question_sets_do_not_overlap(tmp_path: Path) -> None:
    questions = [
        {"question": f"Q{index}", "reference": "A", "source": "s"}
        for index in range(10)
    ]
    corpus.write_question_sets(questions, tmp_path, size=5)
    tune, test = (
        {
            json.loads(line)["question"]
            for line in (tmp_path / f"squad_{name}.jsonl").read_text().splitlines()
        }
        for name in ("tune", "test")
    )
    assert len(tune) == len(test) == 5
    assert not tune & test
    with pytest.raises(ValueError, match="Need at least"):
        corpus.write_question_sets(questions, tmp_path, size=6)
