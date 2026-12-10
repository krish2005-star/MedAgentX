import os
from pathlib import Path
from typing import Annotated

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, ValidationError, model_validator

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
MODEL_ID_PATTERN = r"^(?:(?:models|tunedModels)/)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
ModelId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=MODEL_ID_PATTERN)]
Seconds = Annotated[float, Field(ge=0.001, le=3600, allow_inf_nan=False)]
Attempts = Annotated[int, Field(ge=1, le=6)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    planner_model: ModelId
    specialist_model: ModelId | None = None
    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    request_timeout: Seconds = 60
    run_budget: Seconds = 180
    max_attempts: Attempts = 3

    @model_validator(mode="after")
    def validate_credential_separation(self):
        if self.api_key is not None and self.api_key.get_secret_value() in (
            self.planner_model, self.specialist_model,
        ):
            raise ValueError("Use the API credential only in the API key setting.")
        return self

    def model_for(self, stage: str) -> str:
        if stage == "planner":
            return self.planner_model
        return self.specialist_model or self.planner_model


class ConfigurationError(ValueError):
    """A configuration error with a safe, setting-only message."""


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    try:
        local = dotenv_values(env_file, interpolate=False)
    except (OSError, UnicodeError):
        raise ConfigurationError("Unable to read local .env configuration.") from None

    def setting(name: str) -> str | None:
        return os.environ.get(name, local.get(name))

    def credential() -> str | None:
        names = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
        candidates = [os.environ.get(name) for name in names]
        candidates.extend(local.get(name) for name in names if name not in os.environ)
        for value in candidates:
            if value and value.strip():
                return value.strip()
        return None

    key = credential()
    if key is None:
        raise ConfigurationError("Set GOOGLE_API_KEY or GEMINI_API_KEY.")
    fields = {
        "planner_model": "PLANNER_MODEL",
        "specialist_model": "SPECIALIST_MODEL",
        "request_timeout": "MEDAGENTX_REQUEST_TIMEOUT_SECONDS",
        "run_budget": "MEDAGENTX_RUN_BUDGET_SECONDS",
        "max_attempts": "MEDAGENTX_MAX_ATTEMPTS",
    }
    resolved = {"planner_model": setting("PLANNER_MODEL")}
    specialist = setting("SPECIALIST_MODEL")
    if specialist and specialist.strip():
        resolved["specialist_model"] = specialist
    for field in ("request_timeout", "run_budget", "max_attempts"):
        value = setting(fields[field])
        if value is not None:
            resolved[field] = value
    if any(isinstance(value, str) and key == value.strip() for value in resolved.values()):
        raise ConfigurationError("Use the API credential only in the API key setting.")
    try:
        return Settings(api_key=key, **resolved)
    except ValidationError as exc:
        invalid = ", ".join(fields[error["loc"][0]] for error in exc.errors(include_input=False))
        raise ConfigurationError(f"Invalid or missing setting: {invalid}.") from None
