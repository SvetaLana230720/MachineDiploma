import os
import sys
from pathlib import Path

# Ensure project root is on sys.path for imports like `import edge.agent`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Use a file-based SQLite DB for tests to keep state isolated.
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_gateway.db")
