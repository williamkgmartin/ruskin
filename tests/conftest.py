"""Lets a test module import helpers from its siblings under any pytest import mode (CI uses importlib)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
