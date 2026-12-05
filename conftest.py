"""Put the project root on sys.path so pytest runs from anywhere in the repo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
