"""Configuration loader for Inspectra."""

import os
from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANGUAGES = ("fr", "en")
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    # demo-en.bat choisit l'anglais ainsi, sans toucher au fichier : la version française reste celle par défaut.
    language = os.environ.get("INSPECTRA_LANG")
    if language:
        if language not in LANGUAGES:
            raise ValueError(f"INSPECTRA_LANG doit valoir fr ou en, reçu {language!r}")
        config["llm"]["report_language"] = language
    return config

