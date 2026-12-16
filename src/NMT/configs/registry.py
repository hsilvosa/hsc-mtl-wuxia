import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = Path(os.environ.get("WUXIA_MODELS_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.environ.get("WUXIA_DATA_DIR", BASE_DIR / "processed_data"))
CONFIGS_DIR = Path(__file__).resolve().parent

DEFAULT_DATASET_NAME = os.environ.get("WUXIA_DATASET_NAME", "wuxia_selected_100000")

MODEL_CONFIGS = {
    "marianmt": "Helsinki-NLP/opus-mt-zh-en",
    "m2m100": "facebook/m2m100_418M",
    "mbart": "facebook/mbart-large-50-many-to-many-mmt",
    "mt5": "google/mt5-small",
}

MODEL_DIR_NAMES = {
    "marianmt": "marianmt_wuxia",
    "m2m100": "m2m100_wuxia",
    "mbart": "mbart50_wuxia",
    "mt5": "mt5_small",
}


def get_config(model_name: str):
    if model_name not in MODEL_CONFIGS:
        raise KeyError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_CONFIGS)}")
    ckpt = MODEL_CONFIGS[model_name]
    dir_name = MODEL_DIR_NAMES[model_name]
    return {
        "dataset_dir": Path(os.environ.get("WUXIA_DATASET_DIR", DATA_DIR / DEFAULT_DATASET_NAME)),
        "output_dir": OUTPUTS_DIR / dir_name,
        "model_ckpt": ckpt,
    }
