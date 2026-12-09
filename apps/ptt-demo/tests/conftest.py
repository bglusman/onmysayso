import sys
from pathlib import Path

# Some tests share fakes from sibling test modules (``from test_pipeline import make``); test dirs have no
# __init__.py (import-mode=importlib), so put this dir on the path for those imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
