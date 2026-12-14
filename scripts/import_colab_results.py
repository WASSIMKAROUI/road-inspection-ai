"""Put the results trained on Google Colab into this project.

Usage: .venv/Scripts/python scripts/import_colab_results.py path/to/colab_results.zip
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from road_inspection.colab_import import import_colab_results  # noqa: E402
from road_inspection.config import PROJECT_ROOT  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = import_colab_results(Path(sys.argv[1]), PROJECT_ROOT)
    print("Imported models:", ", ".join(out["models"]) or "none")
    print("Training times merged into results/train_info.json" if out["train_info"] else "No train_info.json found")
