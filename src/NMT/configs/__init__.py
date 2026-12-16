from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
PROJECT_ROOT = BASE_DIR
DATA_DIR = PROJECT_ROOT / "processed_data"
OUTPUTS_DIR = PROJECT_ROOT / "models"
CONFIGS_DIR = Path(__file__).resolve().parent
