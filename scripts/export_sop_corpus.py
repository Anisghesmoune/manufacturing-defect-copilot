"""Exporte les 45 SOP synthétiques de `modules/llm/build_dataset.py` vers un JSON indexable.

Un passage = une étape de SOP, en anglais (`content`) et en français (`content_fr`).
`data/sop/sop_fr.json` contient la traduction : [titre, cause ou null, étapes...]. La cause probable, absente des passages d'origine, est ajoutée
à l'étape de diagnostic : sans elle, un rapport ne peut pas citer sa cause racine.

Usage :
    python scripts/export_sop_corpus.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FR_PATH = REPO_ROOT / "data" / "sop" / "sop_fr.json"
OUTPUT_PATH = REPO_ROOT / "data" / "sop" / "sop_passages.json"


def build_passages() -> list[dict[str, object]]:
    from modules.llm.build_dataset import SAFETY_SOP_CORPUS, TECHNICAL_SOP_CORPUS

    passages: list[dict[str, object]] = []
    for sop in TECHNICAL_SOP_CORPUS:
        steps = (
            (sop.step_diag_ref, f"Probable cause: {sop.root_cause_clause}. {sop.step_diag_text}"),
            (sop.step_rework_ref, sop.step_rework_text),
            (sop.step_mrb_ref, sop.step_mrb_text),
        )
        passages += [
            {
                "doc_id": sop.doc_id,
                "source_title": sop.source_title,
                "step_ref": step_ref,
                "content": content,
                "kind": "technical",
                "defect_class": sop.defect_class,
                "subsystems": [sop.subsystem],
                "failure_modes": list(sop.failure_modes),
            }
            for step_ref, content in steps
        ]
    for sop in SAFETY_SOP_CORPUS:
        passages += [
            {
                "doc_id": sop.doc_id,
                "source_title": sop.source_title,
                "step_ref": step_ref,
                "content": content,
                "kind": "safety",
                "defect_class": None,
                "subsystems": list(sop.subsystem_tags),
                "failure_modes": [],
            }
            for step_ref, content in (
                (sop.step_ppe_ref, sop.step_ppe_text),
                (sop.step_loto_ref, sop.step_loto_text),
            )
        ]
    french = json.loads(FR_PATH.read_text(encoding="utf-8"))
    step_index: dict[str, int] = {}
    for passage in passages:
        doc_id = str(passage["doc_id"])
        position = step_index.get(doc_id, 0)
        step_index[doc_id] = position + 1
        if doc_id not in french:  # SOP « carte conforme » : jamais envoyées au LLM
            passage["source_title_fr"] = passage["content_fr"] = None
            continue
        title, cause, *steps = french[doc_id]
        passage["source_title_fr"] = title
        passage["content_fr"] = (f"Cause probable : {cause}. " if cause and position == 0 else "") + steps[position]
    return passages


def main() -> None:
    passages = build_passages()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(passages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(passages)} passages écrits dans {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
