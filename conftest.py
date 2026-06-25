"""Make the project root importable by the test-suite (modules live at root)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
