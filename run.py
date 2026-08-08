"""
run.py — Project entrypoint.

Usage:
    python run.py
"""

import sys
from pathlib import Path

# Add src/ to path so all module imports resolve correctly
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import run  # noqa: E402

if __name__ == "__main__":
    run()
