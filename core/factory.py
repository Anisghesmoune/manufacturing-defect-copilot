"""Assemble le pipeline depuis la configuration, sans repli silencieux sur les briques simulées."""

from __future__ import annotations

import os
from typing import Any

from core.config import PROJECT_ROOT
from core.pipeline import ManufacturingCopilotPipeline
from modules.llm.generator import build_report_generator
from modules.nlp.predictor import MockNLPPredictor, build_nlp_predictor
from modules.rag.demo_retriever import DemoSOPRetriever
from modules.rag.hybrid_sop_retriever import HybridSOPRetriever
from modules.rag.retriever import BaseRAGRetriever
from modules.vision.predictor import MockVisionPredictor, build_vision_predictor


class MissingModelError(RuntimeError):
    pass


def simulated_allowed(config: dict[str, Any]) -> bool:
    return os.environ.get("INSPECTRA_DEMO") == "1" or bool(config["runtime"]["allow_simulated"])


def build_rag_retriever(config: dict[str, Any]) -> BaseRAGRetriever:
    """`hybrid` : RAG hybride. `demo` : recherche par mots. Sans index, erreur, ou recherche par mots si INSPECTRA_DEMO=1."""
    cfg = config["rag"]
    missing = cfg["backend"] == "hybrid" and not (PROJECT_ROOT / cfg["index_path"] / "index_meta.json").exists()
    if missing and not simulated_allowed(config):
        raise MissingModelError(
            f"Index RAG introuvable : {cfg['index_path']}. Lancer scripts/download_models.py --module rag, "
            "ou définir INSPECTRA_DEMO=1 pour une recherche par mots, signalée comme simulée à l'écran."
        )
    if cfg["backend"] == "demo" or missing:
        return DemoSOPRetriever(
            PROJECT_ROOT / cfg["passages_path"],
            language=config["llm"].get("report_language", "fr"),
            min_score=float(cfg["min_relevance_score"]),
        )
    if cfg["backend"] == "hybrid":
        return HybridSOPRetriever(
            PROJECT_ROOT / cfg["index_path"],
            PROJECT_ROOT / cfg["passages_path"],
            language=config["llm"].get("report_language", "fr"),
            min_evidence=float(cfg["min_evidence"]),
        )
    raise ValueError(f"rag.backend inconnu : {cfg['backend']!r}")


def build_pipeline(config: dict[str, Any]) -> ManufacturingCopilotPipeline:
    vision = build_vision_predictor(config)
    nlp = build_nlp_predictor(config)
    missing = [
        name
        for name, brick, mock in (("vision", vision, MockVisionPredictor), ("nlp", nlp, MockNLPPredictor))
        if isinstance(brick, mock)
    ]
    if missing and not simulated_allowed(config):
        raise MissingModelError(
            f"Poids introuvables : {', '.join(missing)}. Lancer scripts/download_models.py, "
            "ou définir INSPECTRA_DEMO=1 pour accepter des briques simulées, signalées à l'écran."
        )
    return ManufacturingCopilotPipeline(
        vision=vision,
        nlp=nlp,
        rag=build_rag_retriever(config),
        llm=build_report_generator(config),
        language=config["llm"].get("report_language", "fr"),
        nlp_min_confidence=float(config["nlp"].get("min_confidence", 0.0)),
        nlp_confirm_below=config["nlp"].get("confirm_below"),
        rag_top_k=int(config["rag"]["top_k"]),
    )
