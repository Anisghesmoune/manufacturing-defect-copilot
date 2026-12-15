# Module 3 — RAG (Recherche documentaire hybride)

Indexation des manuels PCB, SOP de dépannage et historiques de réparations (Qdrant ou FAISS + BM25).
- Découpage par étape de procédure (pas de chunking naïf).
- Seuil de pertinence minimal pour pouvoir s'abstenir si aucune SOP ne correspond.
- Citations exactes obligatoires (référence SOP + numéro d'étape).

