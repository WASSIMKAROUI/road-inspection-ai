from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_WEIGHTS = MODELS_DIR / "pothole_seg_s.pt"
DATASET_YAML = str(DATA_DIR / "pothole-mix.yaml")  # built by scripts/prepare_pothole_mix.py
POTHOLE_CLASS, CRACK_CLASS = 0, 1
