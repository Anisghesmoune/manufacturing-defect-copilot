---
doc_id: SOP-PCB-004
source_title: SOP Traitement des Circuits Ouverts & Pistes Coupées (Open Circuit)
subsystem: etching_line
defect_tags: open_circuit, broken_trace, cold_solder, etching_line, reflow_oven
---

## Étape 4.1 — Localisation de la rupture de continuité
Confirmer le circuit ouvert (open circuit / CO) au test sonde volante (résistance infinie entre les bornes du net). Inspecter sous microscope pour identifier s'il s'agit d'une piste cuivre sectionnée (sur-gravure / rayure mécanique), d'un via métallisé fissuré (barrel crack) ou d'une soudure sèche / froide.

## Étape 4.2 — Actions correctives sur le procédé amont
En cas de piste coupée ou micro-fissure après gravure, réduire le temps d'exposition au bain chimique et inspecter le film photo-imageable (poussières/rayures). En cas de soudure sèche en sortie reflow_oven, vérifier la température de pic de refusion et la péremption de la pâte à braser.

## Étape 4.3 — Critère d'acceptation et rebut IPC-A-610
Les cartes présentant une rupture de piste critique sur couche interne ou un via fissuré sont mises au rebut. Les reprises par fil volant (jumper wire) ne sont tolérées que si elles sont explicitement validées par l'ingénieur qualité selon IPC-7711.

