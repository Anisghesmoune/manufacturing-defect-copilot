"""Convertit sop_passages_v2.json en fiches Markdown lisibles par le découpeur d'Anis (modules/rag/src/chunker.py).

Usage : python convert_sop_to_markdown.py sop_passages_v2.json dossier_sortie en|fr   (les deux langues dans le même dossier)
"""
import json, sys
from pathlib import Path

passages, out, lang = json.loads(Path(sys.argv[1]).read_text("utf-8")), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
docs = {}
for p in passages:
    docs.setdefault(p["doc_id"], []).append(p)
for doc_id, steps in docs.items():
    h = steps[0]
    fr = lang == "fr"
    tags = [h["defect_class"] or h["defect_family"] or "safety", *h["failure_modes"]]
    lines = ["---", f"doc_id: {doc_id}", f"source_title: {h['source_title_fr' if fr else 'source_title']}",
             f"subsystem: {', '.join(h['subsystems'])}", f"defect_tags: {', '.join(tags)}", "---"]
    for s in steps:
        lines += ["", f"## {s['step_ref']}", s["content_fr" if fr else "content"]]
    (out / f"{doc_id}-{lang}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(docs), "fiches,", len(passages), "étapes,", lang)
