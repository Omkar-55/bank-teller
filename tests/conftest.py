import os
from pathlib import Path

# tau2 reads this when first imported, so set it before any test imports it.
os.environ.setdefault("TAU2_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))
