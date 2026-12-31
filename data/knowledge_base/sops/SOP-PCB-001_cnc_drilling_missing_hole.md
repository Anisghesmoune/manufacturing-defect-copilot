---
doc_id: SOP-PCB-001
source_title: SOP Perçage CNC & Traitement des Trous Manquants (Missing Hole)
subsystem: cnc_drilling
defect_tags: missing_hole, missing_hole_drilling, cnc_drilling, via, drill_bit
---

## Étape 1.1 — Arrêt sécurité et consignation CNC
En cas de détection de trous manquants (missing hole) ou de rupture de foret sur la perceuse CNC, déclencher l'arrêt de cycle immédiat et mettre la broche en consignation (LOTO) avant toute ouverture du capot. Isoler le lot de cartes PCB suspect en zone quarantaine.

## Étape 1.2 — Inspection du foret et du magasin d'outils
Vérifier l'état mécanique du foret (casse, usure excessive, dépassement du compteur de perçages max). Remplacer le foret endommagé par un outil neuf du diamètre spécifié dans le fichier Gerber/Excellon et contrôler le serrage de la pince de broche.

## Étape 1.3 — Vérification programme CNC et axe Z
Contrôler la profondeur de descente de l'axe Z, le jeu mécanique de la broche et le fichier de coordonnées Excellon (vérifier qu'aucun bloc de perçage n'a été sauté). Lancer une carte témoin (first article) et valider 100 % des vias au contrôle optique AOI avant reprise de série.

