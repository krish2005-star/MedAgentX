"""Local browser smoke configuration for the sealed BGE research candidate."""
from pathlib import Path

from app.api.config import load_api_settings
from app.api.main import create_app
from app.rag.bge import DenseConfig
from app.rag.context import RetrievalConfig
from app.rag.relevance import RelevancePolicy


def make_app():
    return browser_app()


def make_filtered_app():
    return browser_app(RelevancePolicy())


def browser_app(relevance=None):
    root = Path(".medagentx")
    stage = root / "phase12d"
    dense = DenseConfig(stage / "venv/bin/python", stage / "model", stage / "v4-dense", relevance=relevance)
    text = root / "medlineplus-2026-12-15/development-v4.sqlite"
    graph = root / "primekg-2.1/candidate-v1/clinical.sqlite"
    settings = load_api_settings().model_copy(update={"enable_live": False, "enable_patient_demo": False,
                                                      "graph_artifact_path": graph})
    return create_app(settings, research_retrieval=RetrievalConfig(mode="bge_hybrid", index_path=text,
                                                                   dense=dense, timeout_seconds=20))
