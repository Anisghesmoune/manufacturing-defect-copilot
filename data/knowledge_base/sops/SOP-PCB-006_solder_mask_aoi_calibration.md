---
doc_id: SOP-PCB-006
source_title: SOP Vernis Épargne (Solder Mask) & Calibration Optique AOI
subsystem: solder_mask
defect_tags: solder_mask_or_optical_fault, solder_mask, aoi_inspection, calibration, uv_cure
---

## Étape 6.1 — Traitement des défauts de vernis épargne (Solder Mask)
En cas de décollement, bulles (blistering), pelage ou décalage d'alignement du solder mask sur les pastilles cuivre/BGA, vérifier la propreté de surface avant enduction, la viscosité de l'encre, l'alignement du masque d'exposition et la dose d'énergie UV de polymérisation (radiomètre UV).

## Étape 6.2 — Diagnostic et recalibration caméra AOI
Si la station AOI génère un taux anormal de faux rejets (> 5 %), des images floues ou surexposées, nettoyer l'objectif optique avec un chiffon non pelucheux, vérifier la stabilité de l'éclairage annulaire LED (intensité / scintillement), refaire la mise au point (focus) et recalibrer la détection des fiduciaux.

## Étape 6.3 — Validation sur carte étalon (Golden Board)
Passer la carte étalon certifiée (Golden Board) dans la station AOI : vérifier que 100 % des défauts de référence sont détectés et que le taux de faux positifs revient sous le seuil qualité (< 2 %) avant reprise du lot.

