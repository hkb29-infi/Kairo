from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import create_app
from experiments import Experiment, ExperimentLog, Variant, load_experiment, p_value
from prompts import build_prompt
from rag import RAGResponse

EXPERIMENT = Experiment(
    "test",
    (Variant("control", "mmr", "v1"), Variant("treatment", "hybrid", "v2", 3)),
)


class FakeService:
    def ask(self, question, retrieval_mode, k, prompt_version) -> RAGResponse:
        return RAGResponse(
            "answer", ["context"], 10, retrieval_mode, prompt_version=prompt_version
        )


def test_assignment_is_stable_and_follows_weights() -> None:
    users = [f"user-{index}" for index in range(4000)]
    first = [EXPERIMENT.assign(user).name for user in users]
    assert first == [EXPERIMENT.assign(user).name for user in users]
    assert Counter(first)["treatment"] / len(users) == pytest.approx(0.75, abs=0.03)


def test_checked_in_experiment_is_valid() -> None:
    assert load_experiment(Path(__file__).parents[1] / "experiment.json").variants


@pytest.mark.parametrize(
    "variants",
    [
        (Variant("a", "mmr", "v1"),),
        (Variant("a", "mmr", "v1"), Variant("a", "hybrid", "v1")),
        (Variant("a", "mmr", "v1"), Variant("b", "mmr", "missing")),
        (Variant("a", "mmr", "v1"), Variant("b", "random", "v1")),
        (Variant("a", "mmr", "v1"), Variant("b", "mmr", "v2", 0)),
    ],
)
def test_invalid_experiments_are_rejected(variants: tuple[Variant, ...]) -> None:
    with pytest.raises(ValueError):
        Experiment("bad", variants)


def test_p_value_needs_enough_users_and_detects_a_difference() -> None:
    assert p_value([1.0] * 29, [0.0] * 29) is None
    assert p_value([1.0, 0.0] * 50, [1.0, 0.0] * 50) == pytest.approx(1)
    # 50% against 70% of 100 users: z = 2.92 with sample variances.
    assert p_value([1.0] * 50 + [0.0] * 50, [1.0] * 70 + [0.0] * 30) == pytest.approx(
        0.0032, abs=0.0005
    )


def test_api_assigns_logs_and_summarizes(tmp_path: Path) -> None:
    log = ExperimentLog(tmp_path / "experiments.sqlite3")
    app = create_app(
        FakeService, api_key="key", experiment_factory=lambda: (EXPERIMENT, log)
    )
    with TestClient(app, headers={"Authorization": "Bearer key"}) as client:
        body = client.post("/query", json={"question": "q", "user_id": "ana"}).json()
        expected = EXPERIMENT.assign("ana")
        assert body["variant"] == expected.name
        assert body["retrieval_mode"] == expected.retrieval_mode
        assert body["prompt_version"] == expected.prompt_version

        explicit = client.post(
            "/query",
            json={"question": "q", "user_id": "ana", "retrieval_mode": "similarity"},
        ).json()
        assert explicit["variant"] is None

        rating = {"request_id": body["request_id"], "helpful": True}
        assert client.post("/feedback", json=rating).status_code == 204
        rating["request_id"] = "unknown"
        assert client.post("/feedback", json=rating).status_code == 404

        summary = client.get("/experiments/summary").json()
        assert summary["variants"][expected.name]["requests"] == 1
        assert summary["variants"][expected.name]["helpful_rate"] == 1
    assert b"ana" not in (tmp_path / "experiments.sqlite3").read_bytes()


def test_experiment_endpoints_need_an_experiment_and_a_key() -> None:
    app = create_app(FakeService, api_key="key", experiment_factory=lambda: None)
    with TestClient(app) as client:
        assert client.get("/experiments/summary").status_code == 401
        client.headers["Authorization"] = "Bearer key"
        assert client.get("/experiments/summary").status_code == 404
        body = client.post("/query", json={"question": "q", "user_id": "a"}).json()
        assert (body["retrieval_mode"], body["variant"]) == ("mmr", None)


def test_prompt_versions_format_contexts_and_keep_braces() -> None:
    assert "one {x}\n\ntwo" in build_prompt("v1", "q?", ["one {x}", "two"])
    assert "[2] two" in build_prompt("v2", "q?", ["one", "two"])
