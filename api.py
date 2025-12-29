import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Any, Callable

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

from experiments import Experiment, ExperimentLog, create_experiment
from prompts import DEFAULT_PROMPT, PROMPTS
from rag import RAGResponse, RAGService, RetrievalMode, create_rag_service

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    retrieval_mode: RetrievalMode | None = None
    prompt_version: str | None = None
    k: int = Field(default=3, ge=1, le=20)
    # Joins the running experiment, unless a mode or prompt is set above.
    user_id: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


    @field_validator("prompt_version")
    @classmethod
    def prompt_version_must_exist(cls, version: str | None) -> str | None:
        if version is not None and version not in PROMPTS:
            raise ValueError(f"Prompt version must be one of {sorted(PROMPTS)}.")
        return version


class FeedbackRequest(BaseModel):
    request_id: str
    helpful: bool


class QueryResponse(BaseModel):
    answer: str
    contexts: list[str]
    sources: list[str]
    latency_ms: float
    retrieval_ms: float
    retrieval_mode: RetrievalMode
    prompt_version: str
    # Set for requests that are part of an experiment.
    variant: str | None = None
    request_id: str | None = None

    @classmethod
    def from_result(cls, result: RAGResponse) -> "QueryResponse":
        return cls(
            answer=result.answer,
            contexts=result.contexts,
            sources=result.sources,
            latency_ms=result.latency_ms,
            retrieval_ms=result.retrieval_ms,
            retrieval_mode=result.retrieval_mode,
            prompt_version=result.prompt_version,
        )


def create_app(
    service_factory: Callable[[], RAGService] = create_rag_service,
    api_key: str | None = None,
    experiment_factory: Callable[
        [], tuple[Experiment, ExperimentLog] | None
    ] = create_experiment,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv()
        configured_api_key = (
            api_key if api_key is not None else os.getenv("KAIRO_API_KEY")
        )
        if not configured_api_key:
            raise RuntimeError("KAIRO_API_KEY must be configured for the HTTP API.")
        app.state.api_key = configured_api_key
        app.state.rag_service = service_factory()
        app.state.experiment = experiment_factory()
        try:
            yield
        finally:
            app.state.rag_service = None

    app = FastAPI(title="Kairo RAG API", lifespan=lifespan)
    bearer_scheme = HTTPBearer(auto_error=False)

    def require_api_key(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    ) -> None:
        expected_api_key = getattr(app.state, "api_key", None)
        if (
            expected_api_key is None
            or credentials is None
            or not secrets.compare_digest(credentials.credentials, expected_api_key)
        ):
            raise HTTPException(
                status_code=401,
                detail="A valid bearer API key is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/query",
        response_model=QueryResponse,
        dependencies=[Depends(require_api_key)],
    )
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        service: RAGService = request.app.state.rag_service
        retrieval_mode = payload.retrieval_mode or "mmr"
        prompt_version = payload.prompt_version or DEFAULT_PROMPT
        variant = None
        chosen_by_caller = payload.retrieval_mode or payload.prompt_version
        if request.app.state.experiment and payload.user_id and not chosen_by_caller:
            experiment, log = request.app.state.experiment
            variant = experiment.assign(payload.user_id)
            retrieval_mode = variant.retrieval_mode
            prompt_version = variant.prompt_version
        try:
            result = service.ask(
                payload.question,
                retrieval_mode=retrieval_mode,
                k=payload.k,
                prompt_version=prompt_version,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("RAG query failed")
            raise HTTPException(
                status_code=502,
                detail="RAG backend request failed.",
            ) from exc
        response = QueryResponse.from_result(result)
        if variant:
            response.variant = variant.name
            response.request_id = log.record(
                experiment, variant, payload.user_id, result
            )
        return response

    def running_experiment(request: Request) -> tuple[Experiment, ExperimentLog]:
        if request.app.state.experiment is None:
            raise HTTPException(status_code=404, detail="No experiment is running.")
        return request.app.state.experiment

    @app.post(
        "/feedback", status_code=204, dependencies=[Depends(require_api_key)]
    )
    def feedback(payload: FeedbackRequest, request: Request) -> None:
        _, log = running_experiment(request)
        if not log.add_feedback(payload.request_id, payload.helpful):
            raise HTTPException(status_code=404, detail="Unknown request_id.")

    @app.get("/experiments/summary", dependencies=[Depends(require_api_key)])
    def experiment_summary(request: Request) -> dict[str, Any]:
        experiment, log = running_experiment(request)
        return log.summarize(experiment)

    return app


app = create_app()
