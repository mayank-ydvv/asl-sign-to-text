"""Put ml/ on sys.path so tests use the same flat imports as the scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
