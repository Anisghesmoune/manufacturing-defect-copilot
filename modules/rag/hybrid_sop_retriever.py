"""Raccord entre le RAG hybride (`HybridRAGRetriever`) et le rapport, sur les SOP de `sop_passages_v2.json`.

Le moteur hybride classe des étapes isolées. Le rapport a besoin d'une procédure entière, du bon défaut,
avec ses consignes de sécurité. Ce raccord garde la recherche du moteur et ajoute ces règles.
L'index contient chaque étape en anglais et en français ; la réponse sort dans la langue du rapport.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from core.schemas import PCBDefectClass
from modules.rag.demo_retriever import (
    _ASSEMBLY_WORDS,
    _COMMON_WORDS,
    _FAMILY_HINTS,
    _MIN_MARGIN,
    _MIN_SHARED_WORDS,
    _WORD,
    DemoSOPRetriever,
    tokenize,
)
from modules.rag.retriever import HybridRAGRetriever
from modules.rag.src.hybrid_search import cosine_similarity_matrix

# Les cosinus d'e5 sont tous proches de 0,8 : seul l'écart à leur moyenne informe. Il est ajouté aux mots communs.
_COSINE_WEIGHT = 100.0
_BM25_WEIGHT = 1 / 3
_CLEAR_LEAD = 0.75  # avance nette d'une procédure sur les autres du même défaut

# Four de refusion et brasage à la vague sont deux procédés : un ticket qui nomme le four n'appelle pas la SOP de la vague.
_WAVE_ONLY = "SOP-PCB-106"
_REFLOW_WORDS = re.compile(r"\b(?:refusion|reflow|four|oven)\b")
_WAVE_WORDS = re.compile(r"\b(?:vague|wave)\b")


class HybridSOPRetriever(DemoSOPRetriever):
    simulated = False

    def __init__(self, index_dir: str | Path, passages_path: str | Path, language: str = "fr", min_evidence: float = 6.3) -> None:
        super().__init__(passages_path, language=language)
        self.engine = HybridRAGRetriever(index_dir)
        self.min_evidence = min_evidence
        self._owner = np.array([chunk.doc_id for chunk in self.engine.chunks])
        indexed = {(chunk.doc_id, chunk.content) for chunk in self.engine.chunks}
        expected = {(p["doc_id"], p[field]) for p in self.passages for field in ("content", "content_fr")}
        if indexed != expected:
            raise ValueError("L'index RAG ne correspond pas aux SOP actuelles : le reconstruire (voir modules/rag/README.md).")

    @property
    def summary(self) -> str:
        word, hybrid = ("Word search", "Hybrid search") if self.language == "en" else ("Recherche par mots", "Recherche hybride")
        return super().summary.replace(word, hybrid, 1)

    def _evidence(self, text: str, doc_ids: list[str]) -> dict[str, float]:
        """Meilleure étape de chaque procédure : sens (écart de cosinus) plus mots (BM25)."""
        cosine = cosine_similarity_matrix(self.engine._encode_query(text), self.engine.doc_embeddings)
        scores = _COSINE_WEIGHT * (cosine - cosine.mean()) + _BM25_WEIGHT * self.engine.bm25.score_all(text)
        return {d: float(scores[self._owner == d].max()) for d in doc_ids}

    def _rank_procedures(self, query: str, family: str, subsystem: str | None) -> list[tuple[float, str]]:
        """Le ticket départage les procédures du défaut. Sans avance nette, le poste puis l'ordre des SOP décident."""
        candidates = [d for d, steps in self._docs.items() if steps[0]["kind"] == "technical" and self._family(steps[0]) == family]
        ticket = query.rpartition("ticket: ")[2]
        if "PCB defect:" in query and not _ASSEMBLY_WORDS.search(ticket.lower()):
            candidates = [d for d in candidates if not self._docs[d][0].get("assembled_board")] or candidates
        if _REFLOW_WORDS.search(ticket.lower()) and not _WAVE_WORDS.search(ticket.lower()):
            candidates = [d for d in candidates if d != _WAVE_ONLY]
        # Le nom du défaut et les mots passe-partout ne départagent rien : ils sont retirés avant la recherche.
        name = set(tokenize(" ".join((family.replace("_", " "), *_FAMILY_HINTS.get(family, ())[:1], _COMMON_WORDS))))
        kept = [w for w in ticket.split() if (stems := tokenize(w)) and not set(stems) <= name]
        stems = {s for w in kept for s in tokenize(w)} - name
        leader = None
        if candidates and max(sum(s in self._tokens[d] for s in stems) for d in candidates) >= _MIN_SHARED_WORDS:
            # Les mots exacts d'abord ; le moteur hybride tranche quand ils ne donnent pas d'avance nette.
            words = self._relative_bm25(list(stems), candidates)
            leader = next((d for d in candidates if all(words[d] >= _MIN_MARGIN * words[o] for o in candidates if o != d)), None)
            if leader is None:
                scores = self._evidence(" ".join(kept), candidates)
                first, *others = sorted(candidates, key=scores.__getitem__, reverse=True)
                if not others or scores[first] - scores[others[0]] >= _CLEAR_LEAD:
                    leader = first
        ranked = [
            (round(0.5 + 0.2 * (subsystem in self._docs[d][0]["subsystems"]) + 0.3 * (d == leader), 2), d) for d in candidates
        ]
        return sorted(ranked, key=lambda item: (-item[0], item[1]))

    def _closest_family(self, text: str) -> str | None:
        """Défaut de la procédure la plus proche, ou rien si le ticket ressemble trop peu à une procédure."""
        if not _WORD.search(text.lower()):
            return None
        technical = [
            d for d, steps in self._docs.items()
            if steps[0]["kind"] == "technical" and self._family(steps[0]) != PCBDefectClass.NORMAL_OK.value
        ]
        scores = self._evidence(text, technical)
        best = max(technical, key=scores.__getitem__)
        return self._family(self._docs[best][0]) if scores[best] >= self.min_evidence else None
