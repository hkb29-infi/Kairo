"""Measure retrieval quality and latency on labelled questions, without an LLM.

A question counts as a hit when the document it was written about is among the
top results. Use the tune set while changing settings and the test set once for
the numbers you report.
"""

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter
from typing import Any, get_args

import numpy as np
from dotenv import load_dotenv

from ingest import get_embedding_name, get_storage_mode, setup_vector_store
from rag import RAGService, RetrievalMode

DEPTH = 10
HIT_LEVELS = (1, 3, 10)
BASELINE: RetrievalMode = "similarity"


def reciprocal_rank(sources: list[str], expected: str) -> float:
    return 1 / (sources.index(expected) + 1) if expected in sources else 0.0


def relative_change(
    baseline: np.ndarray, variant: np.ndarray, seed: int = 7
) -> dict[str, Any]:
    """Relative change of the mean with a paired bootstrap 95% interval."""
    if not baseline.mean():
        return {"percent": None, "ci95": None}
    rows = np.random.default_rng(seed).integers(
        0, len(baseline), size=(2000, len(baseline))
    )
    base_means = baseline[rows].mean(axis=1)
    usable = base_means > 0
    changes = (variant[rows].mean(axis=1)[usable] / base_means[usable] - 1) * 100
    return {
        "percent": float((variant.mean() / baseline.mean() - 1) * 100),
        "ci95": [float(value) for value in np.percentile(changes, [2.5, 97.5])],
    }


def run_benchmark(
    service: RAGService, questions: list[dict[str, str]]
) -> dict[str, Any]:
    ranks: dict[str, np.ndarray] = {}
    variants: dict[str, Any] = {}
    for mode in get_args(RetrievalMode):
        # Warm up: loads the vector index, model and keyword index.
        service.retrieve("warm up", mode, DEPTH)
        scores: list[float] = []
        timings: list[float] = []
        for item in questions:
            started_at = perf_counter()
            documents = service.retrieve(item["question"], mode, DEPTH)
            timings.append((perf_counter() - started_at) * 1000)
            sources = [document.metadata["source"] for document in documents]
            scores.append(reciprocal_rank(sources, item["source"]))
        ranks[mode] = np.array(scores)
        variants[mode] = {
            **{
                f"hit@{level}": float((ranks[mode] >= 1 / level).mean())
                for level in HIT_LEVELS
            },
            f"mrr@{DEPTH}": float(ranks[mode].mean()),
            "retrieval_ms": {
                f"p{level}": float(np.percentile(timings, level))
                for level in (50, 95, 99)
            },
        }
    changes = {
        mode: {
            "hit@3": relative_change(
                (ranks[BASELINE] >= 1 / 3).astype(float),
                (scores >= 1 / 3).astype(float),
            ),
            f"mrr@{DEPTH}": relative_change(ranks[BASELINE], scores),
        }
        for mode, scores in ranks.items()
        if mode != BASELINE
    }
    return {"variants": variants, f"change_vs_{BASELINE}": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default="evaluation/squad_test.jsonl")
    parser.add_argument("--output", help="Also write the report to this JSON file.")
    args = parser.parse_args()
    load_dotenv()

    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    mode = get_storage_mode()
    store = setup_vector_store(mode)
    report = {
        "questions": len(questions),
        "indexed_chunks": store._collection.count(),
        "embeddings": get_embedding_name(mode),
        "storage": mode,
        "results_per_query": DEPTH,
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        **run_benchmark(RAGService(None, store), questions),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
