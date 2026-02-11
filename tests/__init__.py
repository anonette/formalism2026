# Tests package — allows test modules to import pipeline code from parent directory.
import sys
from pathlib import Path

# Add project root to sys.path so tests can import pipeline modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
