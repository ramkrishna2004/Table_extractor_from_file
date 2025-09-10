import logging
from pathlib import Path
import hashlib


# Constants
ALLOWED_CONTENT_TYPES = {"application/pdf", "image/png", "image/jpeg"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50MB
TMP_DIR = Path("/home/mnrkc/Table_extraction_2/tmp")
PREPROCESS_VERSION = "v2"  # bump to invalidate cached processed images when algorithm changes

# LLM Configuration
LLM_ENDPOINT = "http://192.168.0.181:1234"
LLM_MODEL = "qwen/qwen2.5-vl-7b"
LLM_TIMEOUT = 1000  # seconds 
LLM_TEMPERATURE = 0.1  # Low for consistent extraction
LLM_MAX_TOKENS = 4000
ENABLE_LLM = True
LLM_FALLBACK_ENABLED = True


# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("table_extraction")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


