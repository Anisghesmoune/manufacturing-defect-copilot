# Module 3 — RAG (Recherche documentaire hybride)

Indexation des manuels PCB, SOP de dépannage et historiques de réparations (Qdrant ou FAISS + BM25).
- Découpage par étape de procédure (pas de chunking naïf).
- Seuil de pertinence minimal pour pouvoir s'abstenir si aucune SOP ne correspond.
- Citations exactes obligatoires (référence SOP + numéro d'étape).


## RAG hybride

`HybridSOPRetriever` (`rag.backend: "hybrid"`) utilise le moteur `HybridRAGRetriever` (e5-small, FAISS ou NumPy, BM25)
et rend une procédure entière avec ses consignes de sécurité. Un index absent ou périmé arrête le démarrage.
`rag.backend: "demo"` revient à la recherche par mots.

Reconstruire l'index après tout changement des SOP (PyTorch, `transformers` et `onnx` nécessaires ici seulement) :

    python scripts/convert_sop_to_markdown.py data/sop/sop_passages_v2.json build/sops en
    python scripts/convert_sop_to_markdown.py data/sop/sop_passages_v2.json build/sops fr
    python modules/rag/src/build_index.py --sops_dir build/sops --out_dir models_artifacts/rag/pcb_sop_v2_e5_small

Ce que le reste du pipeline attend :

- un `RetrievedChunk` par étape de SOP, avec `step_ref` de la forme `Step 2.1` ;
- au moins un passage de sécurité (`SOP-EHS-...`) avec les passages techniques ;
- la cause dans le passage, sous la forme `Cause probable : ... .`, sinon le rapport refuse de donner une cause ;
- le texte dans la langue du rapport (`llm.report_language`) : `content_fr` ou `content` ;
- `chunks=[]` et `has_sufficient_context=False` si rien n'est pertinent.

`data/sop/sop_passages_v2.json` contient les passages prêts à indexer, causes comprises, en anglais et en
français : 59 procédures rédigées par IA à partir de sources publiques, **pas encore relues par une personne
du métier**. `support` et `sources` disent d'où vient chaque étape et doivent être recopiés dans
`RetrievedChunk` pour s'afficher à l'écran. `defect_class` est vide pour les 20 défauts que le CNN ne
connaît pas : utiliser alors `defect_family`.

Le défaut vu sur l'image décide de la procédure. Sans lui, la recherche provisoire lit les mots du ticket,
et refuse si aucun défaut ne s'en dégage nettement. Sur 30 tickets courts écrits par IA avant le réglage :
18 bonnes familles, 2 fausses, 10 refus ; 1 ticket hors sujet accepté sur 20.

`data/sop/sop_passages.json` contient les 45 anciennes procédures, qui ont servi à entraîner le LLM. Pour y
revenir, changer `rag.passages_path`. Il est régénéré par `python scripts/export_sop_corpus.py`.

La requête reçue ressemble à :
`PCB defect: mouse_bite (Morsure de souris) | subsystem: etching_line, failure_mode: ... | ticket: ...`
