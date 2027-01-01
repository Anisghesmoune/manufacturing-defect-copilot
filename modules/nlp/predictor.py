"""NLP ticket classification interface: Mock predictor + local ONNX predictor.

Autonome pour l'inférence locale légère (`.venv`) : ne dépend NI de `torch`,
NI de `transformers`, NI de `pandas` — uniquement `numpy`, `onnxruntime` et `tokenizers`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np

from core.config import PROJECT_ROOT
from core.schemas import NLPOutput, UrgencyLevel

# Constantes figées (alignées sur core/schemas.py & modules/nlp/src/prepare_data.py)
URGENCY_LABELS: tuple[str, ...] = ("low", "medium", "high", "critical")
SUBSYSTEM_LABELS: tuple[str, ...] = (
    "aoi_inspection",
    "etching_line",
    "cnc_drilling",
    "solder_mask",
    "reflow_oven",
    "general_pcb_line",
)
FAILURE_MODE_LABELS: tuple[str, ...] = (
    "missing_hole_drilling",
    "copper_etching_defect",
    "short_circuit",
    "open_circuit",
    "thermal_reflow_fault",
    "solder_mask_or_optical_fault",
    "no_fault_routine",
)

_INDUSTRIAL_ABBREVIATIONS: dict[str, str] = {
    "cc": "court-circuit",
    "co": "circuit ouvert",
    "def": "defaut",
    "déf": "defaut",
    "temp": "temperature",
    "maint": "maintenance",
    "ctrl": "controle",
    "op": "operateur",
    "pb": "probleme",
    "verif": "verification",
    "vérif": "verification",
    "chgt": "changement",
    "pcs": "pieces",
    "urg": "urgent",
    "err": "erreur",
    "dmg": "damaged",
    "insp": "inspection",
}


def clean_ticket_for_inference(text: str) -> str:
    """Nettoyage léger identique à `preprocess.clean_ticket` (sans importer `pandas`)."""
    cleaned = text.lower()
    for abbr, full in _INDUSTRIAL_ABBREVIATIONS.items():
        cleaned = re.sub(rf"\b{re.escape(abbr)}\b", full, cleaned)
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _softmax_with_temperature_1d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax numériquement stable avec division par la température calibrée T."""
    if temperature <= 0.0:
        raise ValueError(f"La température doit être strictement positive, reçu {temperature}")
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def decode_calibrated_nlp_logits(
    raw_text: str,
    logits_urgency: np.ndarray,
    logits_subsystem: np.ndarray,
    logits_failure_mode: np.ndarray,
    temperatures: Optional[dict[str, float]] = None,
) -> NLPOutput:
    """Décode les 3 sorties ONNX calibrées en contrat Pydantic `NLPOutput`.

    Étapes à implémenter :
        1. Lire les 3 températures dans `temperatures` (défaut `1.0` si absent) :
               temps = temperatures or {}
               t_u = float(temps.get("urgency", 1.0))
               t_s = float(temps.get("subsystem", 1.0))
               t_f = float(temps.get("failure_mode", 1.0))
        2. Calculer les probabilités calibrées de chaque tête via
           `_softmax_with_temperature_1d(logits, temperature)` :
               p_u = _softmax_with_temperature_1d(logits_urgency, t_u)
               p_s = _softmax_with_temperature_1d(logits_subsystem, t_s)
               p_f = _softmax_with_temperature_1d(logits_failure_mode, t_f)
        3. Récupérer l'indice gagnant (`int(np.argmax(...))`) et la confiance (`float(np.max(...))`)
           pour chacune des 3 têtes.
        4. Construire et retourner `NLPOutput(...)` :
               return NLPOutput(
                   raw_text=raw_text,
                   urgency=UrgencyLevel(URGENCY_LABELS[idx_u]),
                   failure_mode=FAILURE_MODE_LABELS[idx_f],
                   subsystem=SUBSYSTEM_LABELS[idx_s],
                   confidence=round(min(conf_u, conf_s, conf_f), 4),
               )

    Args:
        raw_text:            texte brut saisi par l'opérateur.
        logits_urgency:      vecteur 1D de longueur 4.
        logits_subsystem:    vecteur 1D de longueur 6.
        logits_failure_mode: vecteur 1D de longueur 7.
        temperatures:        dict optionnel `{"urgency": T_u, "subsystem": T_s, "failure_mode": T_f}`.

    Returns:
        Objet `NLPOutput` prêt pour FastAPI et le pipeline RAG + LLM.
    """
    temps = temperatures or {}
    t_u = float(temps.get("urgency", 1.0))
    t_s = float(temps.get("subsystem", 1.0))
    t_f = float(temps.get("failure_mode", 1.0))

    p_u = _softmax_with_temperature_1d(logits_urgency, t_u)
    p_s = _softmax_with_temperature_1d(logits_subsystem, t_s)
    p_f = _softmax_with_temperature_1d(logits_failure_mode, t_f)

    idx_u, conf_u = int(np.argmax(p_u)), float(np.max(p_u))
    idx_s, conf_s = int(np.argmax(p_s)), float(np.max(p_s))
    idx_f, conf_f = int(np.argmax(p_f)), float(np.max(p_f))

    return NLPOutput(
        raw_text=raw_text,
        urgency=UrgencyLevel(URGENCY_LABELS[idx_u]),
        failure_mode=FAILURE_MODE_LABELS[idx_f],
        subsystem=SUBSYSTEM_LABELS[idx_s],
        confidence=round(min(conf_u, conf_s, conf_f), 4),
        confidences={
            "urgency": round(conf_u, 4),
            "subsystem": round(conf_s, 4),
            "failure_mode": round(conf_f, 4),
        },
    )



class BaseNLPPredictor(ABC):
    @abstractmethod
    def predict(self, ticket_text: str) -> NLPOutput:
        """Classify urgency, failure mode, and subsystem from raw ticket text."""


class MockNLPPredictor(BaseNLPPredictor):
    def predict(self, ticket_text: str) -> NLPOutput:
        low = ticket_text.lower()
        confidence = 0.87
        if any(w in low for w in ("urgent", "arrêt", "arret", "court-circuit", "short", "critique")):
            urgency = UrgencyLevel.HIGH
        else:
            urgency = UrgencyLevel.MEDIUM

        if any(w in low for w in ("contrôle périodique", "controle periodique", "routine", "rien à signaler")):
            urgency = UrgencyLevel.LOW
            subsystem = "general_pcb_line"
            failure_mode = "no_fault_routine"
        elif any(w in low for w in ("perçage", "percage", "foret", "trou", "cnc")):
            subsystem = "cnc_drilling"
            failure_mode = "missing_hole_drilling"
        elif any(w in low for w in ("gravure", "cuivre", "etch", "piste")):
            subsystem = "etching_line"
            failure_mode = "short_circuit" if "court-circuit" in low or "short" in low else "copper_etching_defect"
        else:
            subsystem = "aoi_inspection"
            failure_mode = "solder_mask_or_optical_fault"
            confidence = 0.30  # aucun mot-clé reconnu

        return NLPOutput(
            raw_text=ticket_text,
            urgency=urgency,
            failure_mode=failure_mode,
            subsystem=subsystem,
            confidence=confidence,
        )


class ONNXNLPPredictor(BaseNLPPredictor):
    """Prédicteur NLP local sur CPU via ONNX Runtime + Hugging Face `tokenizers` (zéro PyTorch)."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        calibration_path: Optional[str | Path] = None,
        max_length: int = 128,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self.onnx_path = Path(onnx_path)
        self.tokenizer_path = Path(tokenizer_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Modèle ONNX NLP introuvable : {self.onnx_path}")
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer JSON introuvable : {self.tokenizer_path}")

        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        raw_tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.max_length = max_length
        self.temperatures: dict[str, float] = {"urgency": 1.0, "subsystem": 1.0, "failure_mode": 1.0}

        if calibration_path and Path(calibration_path).exists():
            cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            self.max_length = int(cal.get("max_length", self.max_length))
            self.temperatures.update({k: float(v) for k, v in cal.get("temperatures", {}).items()})

        # Compatible tokenizers 0.x (`enable_truncation`) et tokenizers 1.0+ (`compile()`)
        if hasattr(raw_tokenizer, "enable_truncation"):
            raw_tokenizer.enable_truncation(max_length=self.max_length)
            self.tokenizer = raw_tokenizer
        elif hasattr(raw_tokenizer, "compile"):
            self.tokenizer = raw_tokenizer.compile()
        else:
            self.tokenizer = raw_tokenizer

    def predict(self, ticket_text: str) -> NLPOutput:
        cleaned = clean_ticket_for_inference(ticket_text)
        encoded = self.tokenizer.encode(cleaned)
        ids = list(encoded.ids)
        mask = list(encoded.attention_mask)
        if len(ids) > self.max_length:
            # Conserve le token de fin </s> si la phrase dépasse max_length
            ids = ids[: self.max_length - 1] + [ids[-1]]
            mask = mask[: self.max_length]
        input_ids = np.array([ids], dtype=np.int64)
        attention_mask = np.array([mask], dtype=np.int64)

        logits_u, logits_s, logits_f = self.session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        return decode_calibrated_nlp_logits(
            raw_text=ticket_text,
            logits_urgency=logits_u[0],
            logits_subsystem=logits_s[0],
            logits_failure_mode=logits_f[0],
            temperatures=self.temperatures,
        )


def build_nlp_predictor(config: dict[str, Any]) -> BaseNLPPredictor:
    """Charge `ONNXNLPPredictor` si les artefacts ONNX + tokenizer existent, sinon `MockNLPPredictor`."""
    nlp_cfg = config.get("nlp", {})
    onnx_rel = nlp_cfg.get("onnx_path")
    tok_rel = nlp_cfg.get("tokenizer_path")
    cal_rel = nlp_cfg.get("calibration_path")

    if not onnx_rel or not tok_rel:
        return MockNLPPredictor()

    onnx_path = PROJECT_ROOT / str(onnx_rel)
    tok_path = PROJECT_ROOT / str(tok_rel)
    cal_path = (PROJECT_ROOT / str(cal_rel)) if cal_rel else None

    if onnx_path.exists() and tok_path.exists():
        try:
            return ONNXNLPPredictor(
                onnx_path=onnx_path,
                tokenizer_path=tok_path,
                calibration_path=cal_path,
                max_length=int(nlp_cfg.get("max_length", 128)),
            )
        except ImportError:
            return MockNLPPredictor()

    return MockNLPPredictor()
