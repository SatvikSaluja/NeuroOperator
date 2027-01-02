"""Paths shared by the portable experiment and reporting tools."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BUILD = Path(os.environ.get("OUT", ROOT / ".build"))
