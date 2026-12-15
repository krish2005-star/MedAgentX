"""Server-owned limits, local artifact paths and permitted configurations."""

import os
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from app.consensus.schemas import MODES as CONSENSUS_MODES
from app.consensus.schemas import Mode as ConsensusMode
from app.critic.schemas import MODES as CRITIC_MODES
from app.critic.schemas import Mode as CriticMode
from app.rag.corpus import DEFAULT_CORPUS

from .schemas import MAX_CASE_CHARS, RETRIEVAL_MODES, Contract, Limits, RetrievalMode

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ENV_PREFIX = "MEDAGENTX_API_"


class ApiSettings(Contract):
    enable_live: bool = False
    enable_patient_demo: bool = False
    text_corpus_path: Path = DEFAULT_CORPUS
    graph_artifact_path: Path | None = None
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    allowed_retrieval: tuple[RetrievalMode, ...] = RETRIEVAL_MODES
    allowed_consensus: tuple[ConsensusMode, ...] = CONSENSUS_MODES
    allowed_critic: tuple[CriticMode, ...] = CRITIC_MODES
    max_concurrent_runs: Annotated[int, Field(ge=1, le=8)] = 2
    max_queued_runs: Annotated[int, Field(ge=0, le=32)] = 4
    max_retained_runs: Annotated[int, Field(ge=1, le=64)] = 24
    retention_seconds: Annotated[float, Field(gt=0, le=86_400)] = 900
    max_body_bytes: Annotated[int, Field(ge=256, le=262_144)] = 32_768
    max_case_chars: Annotated[int, Field(ge=1, le=MAX_CASE_CHARS)] = 8_192
    max_model_attempts: Annotated[int, Field(ge=1, le=80)] = 32
    body_timeout_seconds: Annotated[float, Field(gt=0, le=60)] = 10

    @field_validator("cors_origins")
    @classmethod
    def validate_origins(cls, values):
        for value in values:
            origin = urlsplit(value)
            if (origin.scheme not in ("http", "https") or origin.hostname not in LOCAL_HOSTS
                    or origin.username or origin.password or origin.path or origin.query or origin.fragment
                    or origin.port == 0 or value != f"{origin.scheme}://{origin.netloc}"):
                raise ValueError("Use explicit loopback origins.")
        return tuple(dict.fromkeys(values))

    @field_validator("allowed_retrieval", "allowed_consensus", "allowed_critic")
    @classmethod
    def validate_modes(cls, values):
        if not values:
            raise ValueError("Configure at least one allowed mode.")
        return tuple(dict.fromkeys(values))

    def limits(self) -> Limits:
        return Limits.model_validate(self.model_dump(include=set(Limits.model_fields)))


def load_api_settings() -> ApiSettings:
    fields = {}
    lists = {"cors_origins", "allowed_retrieval", "allowed_consensus", "allowed_critic"}
    for field in ApiSettings.model_fields:
        key = ENV_PREFIX + field.upper()
        if key in os.environ:
            value = os.environ[key]
            if field in lists:
                fields[field] = tuple(part.strip() for part in value.split(",") if part.strip())
            else:
                fields[field] = None if field == "graph_artifact_path" and not value else value
    return ApiSettings.model_validate(fields)
