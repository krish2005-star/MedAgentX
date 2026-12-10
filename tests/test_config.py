import pytest

from app.config import ConfigurationError, load_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    for name in (
        "PLANNER_MODEL", "SPECIALIST_MODEL", "GOOGLE_API_KEY", "GEMINI_API_KEY",
        "MEDAGENTX_REQUEST_TIMEOUT_SECONDS", "MEDAGENTX_RUN_BUDGET_SECONDS",
        "MEDAGENTX_MAX_ATTEMPTS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_configuration_precedence_and_fallback(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=offline-file-placeholder\nPLANNER_MODEL=gemini-file-fixture\n")
    monkeypatch.setenv("GEMINI_API_KEY", "offline-env-placeholder")
    monkeypatch.setenv("PLANNER_MODEL", "gemini-env-fixture")
    settings = load_settings(env_file)
    assert settings.api_key.get_secret_value() == "offline-env-placeholder"
    assert settings.model_for("Cardiology") == "gemini-env-fixture"
    assert "offline-env-placeholder" not in repr(settings)
    assert "api_key" not in settings.model_dump()
    assert settings.request_timeout == 60
    assert settings.run_budget == 180
    assert settings.max_attempts == 3


def test_google_alias_priority_and_specialist_override(tmp_path, monkeypatch):
    for name, value in {
        "GOOGLE_API_KEY": "offline-google-fixture",
        "GEMINI_API_KEY": "offline-gemini-fixture",
        "PLANNER_MODEL": "gemini-planner-fixture",
        "SPECIALIST_MODEL": "gemini-specialist-fixture",
    }.items():
        monkeypatch.setenv(name, value)
    settings = load_settings(tmp_path / ".env")
    assert settings.api_key.get_secret_value() == "offline-google-fixture"
    assert settings.model_for("planner") == "gemini-planner-fixture"
    assert settings.model_for("Pulmonology") == "gemini-specialist-fixture"


@pytest.mark.parametrize("name,value", [
    ("PLANNER_MODEL", "invalid private sentinel"),
    ("MEDAGENTX_REQUEST_TIMEOUT_SECONDS", "NaN"),
    ("MEDAGENTX_RUN_BUDGET_SECONDS", "0"),
    ("MEDAGENTX_REQUEST_TIMEOUT_SECONDS", "1e300"),
    ("MEDAGENTX_REQUEST_TIMEOUT_SECONDS", "0.0001"),
    ("MEDAGENTX_MAX_ATTEMPTS", "7"),
    ("MEDAGENTX_MAX_ATTEMPTS", "1.5"),
])
def test_invalid_setting_is_named_without_its_value(name, value, tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-credential-fixture")
    monkeypatch.setenv("PLANNER_MODEL", "gemini-planner-fixture")
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name) as error:
        load_settings(tmp_path / ".env")
    assert str(error.value) == f"Invalid or missing setting: {name}."


def test_missing_credential(tmp_path):
    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY or GEMINI_API_KEY"):
        load_settings(tmp_path / ".env")


def test_copied_credential_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-confused-fixture")
    monkeypatch.setenv("PLANNER_MODEL", "offline-confused-fixture")
    with pytest.raises(ConfigurationError) as error:
        load_settings(tmp_path / ".env")
    assert "offline-confused-fixture" not in str(error.value)
