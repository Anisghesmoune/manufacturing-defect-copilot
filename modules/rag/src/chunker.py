"""Module 3 (RAG) — Partie 1 : Base documentaire SOP PCB & Chunking par étape.

Au lieu d'un découpage naïf à taille fixe (ex. tous les 1 000 caractères qui coupe
des consignes de sécurité en pleine phrase), nous utilisons un **Structure / Step-based
Chunking** adapté aux procédures industrielles (SOP) :
- 1 étape complète (`## Étape X.Y` ou `## Section Z`) = 1 chunk citable (`SOP-PCB-001 · Étape 1.2`).
- Chaque chunk est **enrichi de ses métadonnées** (`doc_id`, `source_title`, `step_ref`,
  `subsystem`, `defect_tags`) avant vectorisation (Contextual Chunk Enrichment).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class SOPChunk:
    """Représente 1 étape complète et citable d'une procédure SOP PCB."""

    chunk_id: str
    doc_id: str
    source_title: str
    step_ref: str
    subsystem: str
    defect_tags: list[str]
    content: str
    enriched_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_frontmatter(raw_md: str) -> tuple[dict[str, str], str]:
    """Extrait l'en-tête YAML minimal (`--- ... ---`) et le corps Markdown d'une fiche SOP."""
    match = re.match(r"^\s*---\s*\n(.*?)\n---\s*\n(.*)$", raw_md, flags=re.DOTALL)
    if not match:
        raise ValueError("En-tête front-matter `--- ... ---` manquant dans le fichier SOP.")

    header_block, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip()

    for req in ("doc_id", "source_title", "subsystem"):
        if req not in meta or not meta[req]:
            raise ValueError(f"Champ obligatoire '{req}' absent du front-matter SOP.")

    return meta, body.strip()


def split_markdown_by_steps(body: str) -> list[tuple[str, str]]:
    """Découpe le corps d'un document SOP Markdown en étapes basées sur les titres `## `.

    Exemple d'entrée :
        ## Étape 1.1 — Arrêt sécurité
        Déclencher l'arrêt immédiat...

        ## Étape 1.2 — Inspection foret
        Vérifier l'état du foret...

    Exemple de sortie :
        [
            ("Étape 1.1 — Arrêt sécurité", "Déclencher l'arrêt immédiat..."),
            ("Étape 1.2 — Inspection foret", "Vérifier l'état du foret..."),
        ]

    Étapes à implémenter :
        1. Initialiser `steps: list[tuple[str, str]] = []`, `current_heading: str | None = None`
           et `current_lines: list[str] = []`.
        2. Parcourir `body.splitlines()` ligne par ligne :
           - Si la ligne (après `.strip()`) commence par `"## "` :
             * Si `current_heading is not None`: joindre `current_lines` avec `"\\n"`,
               faire `.strip()`, et si non vide, ajouter `(current_heading, content)` à `steps`.
             * Mettre à jour `current_heading = line.strip()[3:].strip()` et réinitialiser `current_lines = []`.
           - Sinon, si `current_heading is not None`: ajouter `line` dans `current_lines`.
        3. Après la boucle, ne pas oublier d'enregistrer la DERNIÈRE étape si
           `current_heading is not None` et que son contenu nettoyé n'est pas vide !
        4. Retourner `steps`.

    Args:
        body: Corps Markdown de la fiche SOP (sans le front-matter).

    Returns:
        Liste ordonnée de paires `(titre_étape, texte_étape)`.
    """
     
    steps: list[tuple[str, str]] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in body.splitlines():

        if line.strip().startswith("## "):

            if current_heading is not None:
                content = "\n".join(current_lines).strip()

                if content:
                    steps.append((current_heading, content))

            current_heading = line.strip()[3:].strip()
            current_lines = []

        else:
            if current_heading is not None:
                current_lines.append(line)

    # Enregistrer la dernière étape
    if current_heading is not None:
        content = "\n".join(current_lines).strip()

        if content:
            steps.append((current_heading, content))

    return steps


def build_enriched_chunk_text(
    doc_id: str,
    source_title: str,
    step_ref: str,
    subsystem: str,
    defect_tags: list[str],
    content: str
) -> str:
    tags_str = ", ".join(defect_tags)

    metadata = f"[{doc_id} | {source_title} | {step_ref} | subsystem: {subsystem} | tags: {tags_str}]"

    return f"{metadata}\n{content.strip()}"


def chunk_sop_file(md_path: str | Path) -> list[SOPChunk]:
    """Charge un fichier Markdown SOP et le découpe en liste de `SOPChunk`."""
    path = Path(md_path)
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)

    doc_id = meta["doc_id"]
    source_title = meta["source_title"]
    subsystem = meta["subsystem"]
    tags_raw = meta.get("defect_tags", "")
    defect_tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

    steps = split_markdown_by_steps(body)
    chunks: list[SOPChunk] = []
    for idx, (heading, content) in enumerate(steps, start=1):
        # Garde le préfixe court avant "—" pour une citation propre (ex. "SOP-PCB-001 · Étape 1.2")
        short_step = heading.split("—")[0].strip()
        step_ref = f"{doc_id} · {short_step}"
        enriched = build_enriched_chunk_text(
            doc_id=doc_id,
            source_title=source_title,
            step_ref=step_ref,
            subsystem=subsystem,
            defect_tags=defect_tags,
            content=content,
        )
        chunks.append(
            SOPChunk(
                chunk_id=f"{doc_id}__{idx:02d}",
                doc_id=doc_id,
                source_title=source_title,
                step_ref=step_ref,
                subsystem=subsystem,
                defect_tags=defect_tags,
                content=content,
                enriched_text=enriched,
            )
        )
    return chunks


def load_all_sop_chunks(sops_dir: str | Path) -> list[SOPChunk]:
    """Parcourt tous les fichiers `.md` d'un dossier SOP et retourne tous les chunks triés."""
    folder = Path(sops_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Dossier SOP introuvable : {folder}")

    md_files = sorted(folder.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"Aucun fichier Markdown (.md) trouvé dans {folder}")

    all_chunks: list[SOPChunk] = []
    for md_path in md_files:
        all_chunks.extend(chunk_sop_file(md_path))
    return all_chunks


def save_chunks_jsonl(chunks: list[SOPChunk], out_path: str | Path) -> Path:
    """Sauvegarde les chunks au format JSONL (1 chunk JSON par ligne, portable et inspectable)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ch in chunks:
            fh.write(json.dumps(ch.to_dict(), ensure_ascii=False) + "\n")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Découpe les fiches SOP PCB en chunks structurés.")
    parser.add_argument("--sops_dir", type=str, default="data/knowledge_base/sops")
    parser.add_argument("--out_jsonl", type=str, default="data/processed/rag_chunks.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks = load_all_sop_chunks(args.sops_dir)
    out = save_chunks_jsonl(chunks, args.out_jsonl)

    print(f"=== Chunking SOP PCB terminé : {len(chunks)} chunks générés ===")
    print(f"Fichier sauvegardé : {out}\n")
    for ch in chunks[:3]:
        print(f"  [{ch.chunk_id}] {ch.step_ref} ({ch.subsystem}) — {len(ch.content)} car.")
        print(f"    Enrichi : {ch.enriched_text.splitlines()[0]}")
        print(f"    Extrait : {ch.content[:100]}...\n")


if __name__ == "__main__":
    main()

