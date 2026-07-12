# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import json
import os
from pathlib import Path


# Standalone layout: everything lives inside the app folder.
#   Lemurian 2.0 (this repo)/   <- APP_ROOT
#     models/                   <- put InsightFace (+ optional LTX/Gemma) here
#     data/                     <- uploads, face galleries, settings
#     lemurian2/config.py       <- this file
# You can override the models location with the LEMURIAN_MODELS_DIR env var.
APP_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = APP_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
INDEX_DIR = DATA_DIR / "index"
FACES_DIR = DATA_DIR / "faces"
TRAINING_DIR = DATA_DIR / "training"

MODELS_DIR = Path(os.environ.get("LEMURIAN_MODELS_DIR", APP_ROOT / "models"))
LTX_MODELS_DIR = MODELS_DIR / "ltx"
LTX_23_DIR = LTX_MODELS_DIR / "LTX-2.3"
INSIGHTFACE_DIR = MODELS_DIR / "insightface"
LTX_ROOT = Path(os.environ.get("LEMURIAN_LTX_ROOT", APP_ROOT))
LTX_RUNTIME_DIR = LTX_ROOT / ".runtime" / "ltx" / "LTX-2"
LTX_PYTHON = LTX_RUNTIME_DIR / ".venv" / "Scripts" / "python.exe"
CONFIG_FILE = DATA_DIR / "lemurian2_settings.json"


def default_training_root() -> Path:
    for env_name in ("LEMURIAN_TRAINING_ROOT", "LUNA_TRAINING_ROOT"):
        value = os.environ.get(env_name)
        if value:
            return Path(value).expanduser()
    for candidate in (
        Path("H:/Training-Data"),
        Path.home() / "Desktop" / "Training-Data",
        TRAINING_DIR,
    ):
        if candidate.exists():
            return candidate
    return TRAINING_DIR


DEFAULT_SETTINGS = {
    "app_name": "Lemurian 2.0",
    "owner": "Vincent Ilagan",
    "project": "",
    "ltx": {
        "version": "Lightricks/LTX-2.3",
        "checkpoint": "ltx-2.3-22b-distilled-1.1.safetensors",
        "model_path": str(LTX_23_DIR),
        "lora_path": str(LTX_MODELS_DIR / "loras"),
        "gemma_path": str(MODELS_DIR / "gemma" / "gemma-3-12b-ltx"),
        "frames": 241,
        "width": 3840,
        "height": 2160,
    },
    "faceswap": {
        "similarity_threshold": 0.42,
        "detect_sample_frames": 36,
        "det_size": 640,
        "device": "auto",
        "refine_with_ltx": False,
    },
    "training": {
        "root": str(default_training_root()),
        "root_history": [str(default_training_root())],
        "auto_match_prompt_aliases": True,
        "auto_match_filename": True,
    },
}


def ensure_dirs() -> None:
    training_root = Path(DEFAULT_SETTINGS["training"]["root"]).expanduser()
    for path in (DATA_DIR, UPLOADS_DIR, JOBS_DIR, INDEX_DIR, FACES_DIR, training_root):
        path.mkdir(parents=True, exist_ok=True)


def load_settings() -> dict:
    ensure_dirs()
    if not CONFIG_FILE.exists():
        save_settings(DEFAULT_SETTINGS)
        return json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    return _deep_merge(json.loads(json.dumps(DEFAULT_SETTINGS)), data)


def save_settings(settings: dict) -> None:
    ensure_dirs()
    CONFIG_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
