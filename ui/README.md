# Interface Utilisateur (UI)

Interface de démonstration (ex. Streamlit ou React) consommant l'API FastAPI (`api/main.py`) :
- Upload d'une image de carte PCB + saisie optionnelle d'un ticket de maintenance.
- Affichage du défaut prédit, du score de confiance calibré, de la carte Grad-CAM et du bandeau de revue humaine si confiance < seuil.
- Affichage des étapes SOP citées (RAG) et du rapport structuré à valider / corriger par l'ingénieur.

