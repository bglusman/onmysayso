import sys
from pathlib import Path

# Tests share the in-process ASGI client from ws_harness.py; test dirs have no __init__.py (importlib mode).
sys.path.insert(0, str(Path(__file__).resolve().parent))
