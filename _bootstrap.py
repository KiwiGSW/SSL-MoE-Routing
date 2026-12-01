"""Put this directory on sys.path so scripts can use local imports (model, data_loader, ...)."""
import sys
from pathlib import Path

_COPY_DIR = Path(__file__).resolve().parent
if str(_COPY_DIR) not in sys.path:
    sys.path.insert(0, str(_COPY_DIR))
