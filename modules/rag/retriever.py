"""RAG retriever interface + Mock retriever for PCB SOPs."""

from abc import ABC, abstractmethod
from core.schemas import RAGOutput, RetrievedChunk


class BaseRAGRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 4) -> RAGOutput:
        """Retrieve relevant PCB SOP steps and past repairs with citations."""


class MockRAGRetriever(BaseRAGRetriever):
    def retrieve(self, query: str, top_k: int = 4) -> RAGOutput:
        chunks = [
            RetrievedChunk(
                doc_id="SOP-PCB-014",
                source_title="SOP Inspection & Rework Pistes Cuivre PCB",
                step_ref="SOP-PCB-014 · Étape 3.2",
                content=(
                    "Isoler le lot suspect sur le poste AOI, vérifier les paramètres de gravure chimique "
                    "(concentration, température, vitesse convoyeur) et contrôler la carte au microscope."
                ),
                score=0.89,
            ),
            RetrievedChunk(
                doc_id="SAFE-ESD-002",
                source_title="Consignes Sécurité ESD & Chimie Gravure",
                step_ref="SAFE-ESD-002 · Section 2",
                content=(
                    "Porter un bracelet antistatique (ESD) avant toute manipulation de carte PCB. "
                    "Ne jamais intervenir sur le bain de gravure sans EPI (gants nitrile, lunettes) et consignation."
                ),
                score=0.82,
            ),
        ][:top_k]

        return RAGOutput(
            query=query,
            chunks=chunks,
            has_sufficient_context=len(chunks) > 0,
        )

