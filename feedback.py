"""
User feedback persistence for corrections/improvements.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from config import TMP_DIR, logger

FEEDBACK_FILE = TMP_DIR / "feedback.jsonl"


def save_feedback(payload: Dict[str, Any]) -> None:
    try:
        FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        record = {
            **payload,
            "timestamp": datetime.utcnow().isoformat()
        }
        with open(FEEDBACK_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as exc:
        logger.error(f"Failed to save feedback: {exc}")


def get_feedback_stats(limit: int = 100) -> Dict[str, Any]:
    stats = {
        "total": 0,
        "recent": []
    }
    if not FEEDBACK_FILE.exists():
        return stats
    try:
        lines = FEEDBACK_FILE.read_text().strip().splitlines()
        stats["total"] = len(lines)
        stats["recent"] = [json.loads(l) for l in lines[-limit:]]
        return stats
    except Exception as exc:
        logger.error(f"Failed reading feedback: {exc}")
        return stats

