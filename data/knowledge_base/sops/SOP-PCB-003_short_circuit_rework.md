---
doc_id: SOP-PCB-003
source_title: SOP Diagnostic & Reprise des Courts-Circuits (Short Circuit / Solder Bridge)
subsystem: reflow_oven
defect_tags: short, short_circuit, solder_bridge, reflow_oven, etching_line
---

## Étape 3.1 — Blocage immédiat et test électrique
Un court-circuit (short / CC) entre pistes ou broches présente un risque critique de destruction du circuit. Bloquer immédiatement le lot suspect, effectuer un test de continuité (sonde volante ou multimètre) pour localiser le pont de cuivre ou pont de soudure (solder bridge).

## Étape 3.2 — Analyse de cause racine (Gravure vs Refusion vs Vernis)
Si le pont est en cuivre nu, vérifier la sous-gravure sur la ligne etching_line et le film photorésist. Si le pont est en étain/soudure entre pattes QFN/BGA, inspecter le dépôt de pâte à braser (pochoir), la présence du barrage de vernis épargne (solder dam) et le profil du four de refusion (reflow_oven).

## Étape 3.3 — Reprise qualifiée (Rework IPC-7711)
Si la reprise est autorisée par la qualité, retirer l'excès de soudure à la tresse à dessouder avec flux no-clean sous binoculaire, nettoyer à l'alcool isopropylique (IPA) et valider par un nouveau passage AOI et test d'isolement électrique.

