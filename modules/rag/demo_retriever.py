"""Recherche provisoire par mots dans les SOP, en attendant le RAG hybride.

Elle respecte `BaseRAGRetriever` : le vrai RAG la remplace en changeant `rag.backend`.
Elle ne lit que la requête, comme le fera le vrai RAG.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from core.schemas import PCBDefectClass, RAGOutput, RetrievedChunk, SourceRef
from modules.rag.retriever import BaseRAGRetriever

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "the and for with from that this une des les dans par sur pour avec est sont aux plus pcb defect "
    "subsystem failure mode ticket line ligne carte cartes board boards qui que pas not after apres lot "
    "defaut defect sortie isoler possible releve constate relevee constatee entre between mal".split()
)
# Sans expression connue, un ticket n'est rapproché d'une procédure que s'il partage assez de mots avec elle.
_MIN_SHARED_WORDS = 2
_MIN_MARGIN = 1.2  # avance demandée sur la meilleure procédure d'une autre famille
_MIN_COVERAGE = 0.25  # part du ticket retrouvée dans la procédure, les mots rares comptant plus
_MAX_SAFETY_PASSAGES = 2
# Gestes de retouche qui demandent leur propre consigne, quel que soit le poste : lame, puis solvant.
_HAZARD_WORDS = ("lame", "isopro")

# Mots qui ne départagent pas deux procédures d'une même famille : le cuivre est partout, et le poste
# de travail compte déjà par le sous-système.
_COMMON_WORDS = (
    "cuivre copper gravure grave gravee etch etching percage drilling refusion reflow vernis inspection aoi "
    "etched bath trace traces edge edges bites check needed today before several left still running badly"
)

# Une procédure de carte montée (brasure, composant) n'est proposée pour une image que si le ticket en parle.
_ASSEMBLY_WORDS = re.compile(r"composant|component|bras(?:ure|age)|soud|solder(?! ?mask)|refusion|reflow|retouche|rework|broche|vague|joint|pochoir|stencil|paste|p[aâ]te\b")

# Mots qui désignent chaque famille de défaut, comparés au début des mots du ticket, sans accents.
# Les sept premières sont celles du CNN ; les autres ne peuvent venir que du ticket.
_FAMILY_HINTS: dict[str, tuple[str, ...]] = {
    "short": ("court circuit", "short", "pont de cuivre", "pont de brasure", "bridge", "bridging"),
    "open_circuit": ("circuit ouvert", "open circuit", "piste coupee", "coupure de piste", "trace break", "broken trace"),
    "missing_pad": ("pastille absente", "pastille manquante", "pastille arrachee", "pastille decollee", "missing pad", "lifted pad"),
    "missing_hole": ("trou manquant", "trou absent", "trou bouche", "missing hole", "non perce", "foret casse", "broken drill"),
    "mouse_bite": ("morsure", "mouse bite", "encoche"),
    "spurious_copper": ("cuivre parasite", "cuivre residuel", "spurious copper", "residual copper", "ilot de cuivre"),
    "spur": ("eperon", "spur"),
    "drill_misregistration": ("trou decentre", "percage decentre", "percage decale", "trou decale", "off center hole", "hole off center", "misregistered hole", "annular ring", "couronne trop"),
    "drill_burr": ("bavure de percage", "bavures de percage", "bavure autour", "bavures autour", "drill burr", "drilling burr"),
    "hole_wall_quality": ("resine etalee", "paroi de trou", "paroi du trou", "paroi rugueuse", "resin smear", "rough hole", "hole wall"),
    "plating_void": ("manque de cuivre", "cuivre mince", "trou mal metallise", "plating void", "thin copper", "wedge void"),
    "plating_adhesion": ("cloque de cuivre", "cloques de cuivre", "cuivre qui se decolle", "decollement du cuivre", "copper blister", "pull away"),
    "plating_roughness": ("nodule", "cuivrage rugueux", "depot rugueux", "rough plating", "plating fold"),
    "solder_mask_peeling": ("vernis qui se decolle", "vernis decolle", "vernis qui s ecaille", "vernis ecaille", "vernis epargne qui se decolle", "vernis epargne decolle", "mask peeling", "peeling mask", "peeling solder mask"),
    "solder_mask_on_pad": ("vernis sur", "vernis epargne sur", "vernis decale", "vernis epargne decale", "mask on pad", "mask misregist", "mask misalign"),
    "delamination": ("delamin", "cloque dans le stratifie", "couches decollees", "couches qui se decollent"),
    "measling": ("measling", "crazing", "points blancs", "taches blanches", "white spots"),
    "warpage": ("voile", "vrille", "gondole", "carte pliee", "carte courbee", "warp", "bowed", "twist"),
    "blow_hole": ("soufflure", "piqure", "blow hole", "blowhole", "pin hole", "pinhole"),
    "tombstoning": ("composant dresse", "composant debout", "composant releve", "effet tombstone", "tombston", "pierre tombale", "component standing"),
    "solder_balls": ("billes de brasure", "bille de brasure", "billes de soudure", "bille de soudure", "billes d etain", "solder ball", "solder bead"),
    "non_wetting": ("ne mouille pas", "mouille mal", "mauvais mouillage", "non mouillage", "brasure ne prend pas", "soudure ne prend pas", "non wetting", "poor solderability", "dewetting"),
    "cold_joint": ("joint froid", "joints froids", "joint terne", "joints ternes", "soudure froide", "soudures froides", "soudure seche", "cold joint", "cold solder", "disturbed joint", "dull joint"),
    "solder_void": ("vides dans la brasure", "vide dans la brasure", "vides sous", "vide sous", "bulles sous", "solder void", "bga void", "voids under", "voiding"),
    "head_in_pillow": ("head in pillow", "bille non fusionnee", "billes non fusionnees"),
    "black_pad": ("black pad", "plage noire", "plages noires", "pastille noire", "pastilles noires"),
    "contamination": ("contamin", "residus de flux", "residu de flux", "dendrite", "electromigration", "migration electrochimique", "flux residue"),
}


def tokenize(text: str) -> list[str]:
    """Débuts de mots (6 lettres), pour tolérer les accords et les conjugaisons."""
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w[:6] for w in _WORD.findall(ascii_text) if len(w) > 2 and w not in _STOPWORDS]


class DemoSOPRetriever(BaseRAGRetriever):
    simulated = True

    def __init__(self, passages_path: str | Path, language: str = "fr", min_score: float = 0.45) -> None:
        self.language = language
        self.min_score = min_score
        self.passages: list[dict[str, Any]] = json.loads(Path(passages_path).read_text(encoding="utf-8"))

        self._docs: dict[str, list[dict[str, Any]]] = {}
        for passage in self.passages:
            self._docs.setdefault(passage["doc_id"], []).append(passage)
        self._tokens = {doc_id: Counter(self._doc_tokens(steps)) for doc_id, steps in self._docs.items()}
        doc_freq = Counter(word for tokens in self._tokens.values() for word in tokens)
        total = len(self._docs)
        self._idf = {w: math.log(1 + (total - n + 0.5) / (n + 0.5)) for w, n in doc_freq.items()}
        self._avg_len = sum(sum(t.values()) for t in self._tokens.values()) / total

    @property
    def summary(self) -> str:
        """Ce qui est cherché, avec quoi, et si les textes ont été relus. Affiché à l'écran."""
        if self.language == "en":
            text = f"Word search in {len(self._docs)} procedures"
            if any(p.get("review_status") == "to_review" for p in self.passages):
                text += ", not yet reviewed by a PCB professional"
            return text
        text = f"Recherche par mots dans {len(self._docs)} procédures"
        if any(p.get("review_status") == "to_review" for p in self.passages):
            text += ", pas encore relues par une personne du métier"
        return text

    @staticmethod
    def _family(passage: dict[str, Any]) -> str | None:
        """Classe du CNN, ou famille de défaut quand le CNN ne connaît pas ce défaut."""
        return passage["defect_class"] or passage.get("defect_family")

    @staticmethod
    def _doc_tokens(steps: list[dict[str, Any]]) -> list[str]:
        words: list[str] = []
        for step in steps:
            for field in ("source_title", "content", "source_title_fr", "content_fr"):
                words += tokenize(step[field] or "")
        return words + tokenize(" ".join(steps[0]["failure_modes"]).replace("_", " "))

    def _bm25(self, query_words: list[str], doc_id: str) -> float:
        tokens = self._tokens[doc_id]
        length_norm = 1.2 * (0.25 + 0.75 * sum(tokens.values()) / self._avg_len)
        return sum(
            self._idf[w] * tokens[w] * 2.2 / (tokens[w] + length_norm) for w in set(query_words) if w in tokens
        )

    def _rank_procedures(self, query: str, family: str, subsystem: str | None) -> list[tuple[float, str]]:
        """Procédures de la famille, notées dans [0, 1] : famille, mots du ticket, puis sous-système."""
        candidates = [d for d, steps in self._docs.items() if steps[0]["kind"] == "technical" and self._family(steps[0]) == family]
        ticket = query.rpartition("ticket: ")[2]
        if "PCB defect:" in query and not _ASSEMBLY_WORDS.search(ticket.lower()):
            candidates = [d for d in candidates if not self._docs[d][0].get("assembled_board")] or candidates
        # Seuls les mots du ticket départagent, sans le nom du défaut ni celui du poste.
        # S'ils ne donnent pas d'avance nette, la première procédure de la famille l'emporte.
        name = set(tokenize(" ".join((family.replace("_", " "), *_FAMILY_HINTS.get(family, ())[:1], _COMMON_WORDS))))
        words = {w for w in tokenize(ticket) if w not in name}
        bm25 = self._relative_bm25(list(words), candidates)
        # Un seul mot commun est trop peu pour préférer une procédure à une autre.
        if all(sum(w in self._tokens[d] for w in words) < _MIN_SHARED_WORDS for d in candidates):
            bm25 = dict.fromkeys(candidates, 0.0)
        clear = 1 / _MIN_MARGIN
        ranked = [
            (round(min(0.5 + 0.2 * (subsystem in self._docs[d][0]["subsystems"]) + 0.3 * min(1.0, bm25[d] / clear), 1.0), 2), d)
            for d in candidates
        ]
        return sorted(ranked, key=lambda item: (-item[0], item[1]))

    def _safety_for(self, procedure: list[dict[str, Any]], subsystem: str | None) -> list[RetrievedChunk]:
        """Consigne la plus proche de ce que la procédure fait faire, parmi celles de ses postes de travail.

        Si la procédure demande une lame ou un solvant, la consigne de ce geste prend la dernière place.
        """
        places = set(procedure[0]["subsystems"])
        if subsystem in places:
            places = {subsystem}
        docs = {d: steps for d, steps in self._docs.items() if steps[0]["kind"] == "safety"}
        candidates = [d for d, steps in docs.items() if places & set(steps[0]["subsystems"])]
        words = [w for p in procedure for w in tokenize(f"{p['content']} {p['content_fr']}")]
        bm25 = self._relative_bm25(words, candidates)
        ranked = sorted(candidates, key=lambda d: (-bm25[d], d))[:1]
        chosen = [self._chunk(p, round(0.8 + 0.2 * bm25[d], 2)) for d in ranked for p in docs[d][:_MAX_SAFETY_PASSAGES]]
        for hazard in _HAZARD_WORDS:
            if hazard not in words:
                continue
            passage = next((p for steps in docs.values() for p in steps if hazard in tokenize(p["content_fr"] or "")), None)
            if passage and passage["doc_id"] not in ranked:
                chosen = [*chosen[: _MAX_SAFETY_PASSAGES - 1], self._chunk(passage, 0.8)]
            break
        return chosen

    def _relative_bm25(self, words: list[str], doc_ids: list[str]) -> dict[str, float]:
        scores = {d: self._bm25(words, d) for d in doc_ids}
        best = max(scores.values(), default=0.0)
        return {d: score / best if best else 0.0 for d, score in scores.items()}

    def retrieve(self, query: str, top_k: int = 5) -> RAGOutput:
        defect_match = re.search(r"PCB defect: (\w+)", query)
        subsystem_match = re.search(r"subsystem: (\w+)", query)
        subsystem = subsystem_match.group(1) if subsystem_match else None
        family = defect_match.group(1) if defect_match else self._family_from_words(query)

        technical = []
        if family and family != PCBDefectClass.NORMAL_OK.value:
            technical = self._rank_procedures(query, family, subsystem)
        if not technical or technical[0][0] < self.min_score:
            return RAGOutput(query=query, chunks=[], has_sufficient_context=False)

        score, doc_id = technical[0]
        procedure = self._docs[doc_id]
        safety = self._safety_for(procedure, subsystem)
        # Les consignes de sécurité gardent toujours leur place, même si top_k est petit.
        steps = [self._chunk(p, score) for p in procedure][: max(1, top_k - len(safety))]
        return RAGOutput(query=query, chunks=steps + safety, has_sufficient_context=True)

    def _family_from_words(self, query: str) -> str | None:
        """Sans défaut vu sur l'image, lit le défaut dans les mots du ticket.

        La panne prédite par le NLP n'est pas utilisée : il n'en connaît que 7 et range une carte tordue
        ou une fuite d'eau dans l'une d'elles, ce qui donnerait une procédure sans rapport.
        """
        ticket = query.rpartition("ticket: ")[2]
        return self._named_family(ticket) or self._closest_family(ticket)

    @staticmethod
    def _named_family(text: str) -> str | None:
        """Famille nommée par une expression connue. La plus longue gagne : c'est la plus précise."""
        words = " ".join(_WORD.findall(unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()))
        found = [
            (len(hint), family)
            for family, hints in _FAMILY_HINTS.items()
            for hint in hints
            if re.search(rf"\b{hint}", words)
        ]
        return max(found, key=lambda item: item[0])[1] if found else None

    def _closest_family(self, text: str) -> str | None:
        """Famille de la procédure la plus proche par les mots, ou rien si le ticket en partage trop peu."""
        words = set(tokenize(text))
        candidates = [
            d for d, steps in self._docs.items()
            if steps[0]["kind"] == "technical" and self._family(steps[0]) != PCBDefectClass.NORMAL_OK.value
        ]
        if not candidates:
            return None
        scores = {d: self._bm25(list(words), d) for d in candidates}
        best = max(candidates, key=scores.__getitem__)
        family = self._family(self._docs[best][0])
        rival = max((scores[d] for d in candidates if self._family(self._docs[d][0]) != family), default=0.0)
        shared = [w for w in words if w in self._tokens[best]]
        unknown = math.log(1 + (len(self._docs) + 0.5) / 0.5)
        total = sum(self._idf.get(w, unknown) for w in words)
        if scores[best] < _MIN_MARGIN * rival or len(shared) < _MIN_SHARED_WORDS:
            return None
        if sum(self._idf[w] for w in shared) < _MIN_COVERAGE * total:
            return None
        return family

    def _chunk(self, passage: dict[str, Any], score: float) -> RetrievedChunk:
        french = self.language == "fr" and passage["content_fr"]
        return RetrievedChunk(
            doc_id=passage["doc_id"],
            source_title=passage["source_title_fr"] if french else passage["source_title"],
            step_ref=passage["step_ref"],
            content=passage["content_fr"] if french else passage["content"],
            score=score,
            support=passage.get("support"),
            sources=[SourceRef(**{k: source[k] for k in ("organisation", "title", "date", "url")}) for source in passage.get("sources", [])],
        )
