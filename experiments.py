"""A/B testing: stable user assignment, outcome logging and a summary.

The log stores a hash of the user id and no question text.
"""

import hashlib
import json
import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, variance
from typing import Any, get_args
from uuid import uuid4

from prompts import PROMPTS
from rag import RAGResponse, RetrievalMode

# Below this many rated users per variant, a p-value would mislead.
MIN_USERS_PER_VARIANT = 30
SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    experiment TEXT NOT NULL,
    variant TEXT NOT NULL,
    user_hash TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    retrieval_ms REAL NOT NULL,
    helpful INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


@dataclass(frozen=True)
class Variant:
    name: str
    retrieval_mode: RetrievalMode
    prompt_version: str
    weight: float = 1.0


@dataclass(frozen=True)
class Experiment:
    name: str
    variants: tuple[Variant, ...]

    def __post_init__(self) -> None:
        if len({variant.name for variant in self.variants}) != len(self.variants):
            raise ValueError("Variant names must be unique.")
        if len(self.variants) < 2:
            raise ValueError("An experiment needs at least two variants.")
        for variant in self.variants:
            if variant.retrieval_mode not in get_args(RetrievalMode):
                raise ValueError(f"Unknown retrieval mode: {variant.retrieval_mode}")
            if variant.prompt_version not in PROMPTS:
                raise ValueError(f"Unknown prompt version: {variant.prompt_version}")
            if not variant.weight > 0:
                raise ValueError("Variant weights must be positive.")

    def assign(self, user_id: str) -> Variant:
        """The same user always gets the same variant, on every server."""
        digest = _hash(self.name, user_id)
        point = int(digest[:16], 16) / 16**16
        point *= sum(variant.weight for variant in self.variants)
        for variant in self.variants:
            point -= variant.weight
            if point < 0:
                return variant
        return self.variants[-1]


def _hash(experiment: str, user_id: str) -> str:
    return hashlib.sha256(f"{experiment}\0{user_id}".encode("utf-8")).hexdigest()


def load_experiment(path: str | Path) -> Experiment:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return Experiment(
        name=config["name"],
        variants=tuple(Variant(**variant) for variant in config["variants"]),
    )


class ExperimentLog:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._path, timeout=10)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def record(
        self,
        experiment: Experiment,
        variant: Variant,
        user_id: str,
        result: RAGResponse,
    ) -> str:
        request_id = uuid4().hex
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO requests (request_id, experiment, variant, user_hash,"
                " latency_ms, retrieval_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    experiment.name,
                    variant.name,
                    _hash(experiment.name, user_id),
                    result.latency_ms,
                    result.retrieval_ms,
                ),
            )
        return request_id

    def add_feedback(self, request_id: str, helpful: bool) -> bool:
        """Save a rating; False if the request is unknown."""
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE requests SET helpful = ? WHERE request_id = ?",
                (int(helpful), request_id),
            )
        return cursor.rowcount == 1

    def summarize(self, experiment: Experiment) -> dict[str, Any]:
        """Compare every variant with the first one, the control."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT variant, user_hash, latency_ms, helpful FROM requests"
                " WHERE experiment = ?",
                (experiment.name,),
            ).fetchall()

        user_rates: dict[str, list[float]] = {}
        variants: dict[str, Any] = {}
        for variant in experiment.variants:
            own = [row for row in rows if row[0] == variant.name]
            ratings: dict[str, list[int]] = {}
            for _, user, _, helpful in own:
                if helpful is not None:
                    ratings.setdefault(user, []).append(helpful)
            # One rate per user: a user's own requests aren't independent.
            rates = [fmean(values) for values in ratings.values()]
            user_rates[variant.name] = rates
            variants[variant.name] = {
                "requests": len(own),
                "users": len({row[1] for row in own}),
                "rated_users": len(rates),
                "helpful_rate": fmean(rates) if rates else None,
                "mean_latency_ms": fmean(row[2] for row in own) if own else None,
            }
        control = experiment.variants[0].name
        return {
            "experiment": experiment.name,
            "control": control,
            "variants": variants,
            "p_values_vs_control": {
                name: p_value(user_rates[control], rates)
                for name, rates in user_rates.items()
                if name != control
            },
        }


def p_value(control: list[float], treatment: list[float]) -> float | None:
    """Two-sided test of the difference in mean rate (normal approximation)."""
    if min(len(control), len(treatment)) < MIN_USERS_PER_VARIANT:
        return None
    squared_error = variance(control) / len(control)
    squared_error += variance(treatment) / len(treatment)
    difference = fmean(treatment) - fmean(control)
    if squared_error == 0:
        return 1.0 if difference == 0 else 0.0
    return math.erfc(abs(difference) / math.sqrt(2 * squared_error))


def create_experiment() -> tuple[Experiment, ExperimentLog] | None:
    """Load the experiment named by KAIRO_EXPERIMENT, if there is one."""
    path = os.getenv("KAIRO_EXPERIMENT", "").strip()
    if not path:
        return None
    return (
        load_experiment(path),
        ExperimentLog(os.getenv("KAIRO_EXPERIMENT_DB", ".kairo/experiments.sqlite3")),
    )
