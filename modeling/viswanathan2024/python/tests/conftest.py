"""Make the vtc package importable when pytest runs with python -I."""
import sys
from pathlib import Path

PYDIR = Path(__file__).resolve().parents[1]
if str(PYDIR) not in sys.path:
    sys.path.insert(0, str(PYDIR))
