---
doc_id: SOP-PCB-005
source_title: SOP Profil Thermique & Surchauffe du Four de Refusion (Reflow Oven)
subsystem: reflow_oven
defect_tags: thermal_reflow_fault, reflow_oven, overheat, thermocouple, pid
---

## Étape 5.1 — Gestion d'alarme surchauffe (Over-Temperature)
Si une zone du four de refusion dépasse la limite critique (ex. > 265 °C en pic sans plomb SAC305), activer l'arrêt d'alimentation des résistances chauffantes tout en maintenant la ventilation de refroidissement et le convoyeur en marche pour évacuer les cartes et éviter le délaminage ou le brunissement PCB.

## Étape 5.2 — Diagnostic thermocouples, PID et convection
Comparer les lectures des thermocouples de chaque zone (préchauffage, soak, refusion/pic, refroidissement) avec un profileur thermique calibré. Vérifier la régulation PID, les relais statiques (SSR) des résistances chauffantes, la vitesse des ventilateurs de convection et le débit d'azote (N2).

## Étape 5.3 — Requalification du profil thermique
Avant de relancer la production, enregistrer une courbe thermique complète sur carte instrumentée (rampe 1–3 °C/s, temps au-dessus du liquidus 217 °C entre 45 et 75 s, pic 240–250 °C) et faire signer la fiche de requalification par la maintenance.

