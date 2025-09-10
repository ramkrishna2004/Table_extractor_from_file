"""
Lightweight table type detection and annotation.
"""

from typing import Dict, List
import re

from config import logger

FINANCE_HINTS = {"invoice", "amount", "total", "balance", "debit", "credit", "tax", "gst", "ledger"}
SCIENCE_HINTS = {"experiment", "sample", "measurement", "unit", "mean", "std", "sigma"}
ACADEMIC_HINTS = {"student", "grade", "subject", "semester", "score", "marks", "average"}
SCHEDULE_HINTS = {"task", "start", "end", "status", "deadline", "timeline", "date"}
SALES_HINTS = {"product", "price", "quantity", "unit", "revenue", "region"}
DATE_PATTERNS = [r"\d{4}-\d{2}-\d{2}", r"\d{2}/\d{2}/\d{4}"]

TYPE_PRIORITY = [
    ("finance", FINANCE_HINTS),
    ("science", SCIENCE_HINTS),
    ("academic", ACADEMIC_HINTS),
    ("schedule", SCHEDULE_HINTS),
    ("sales", SALES_HINTS),
]

def _flatten(table: Dict) -> List[str]:
    tokens: List[str] = []
    for h in table.get("headers", []) or []:
        tokens.append(str(h))
    for row in table.get("rows", []) or []:
        for cell in row:
            tokens.append(str(cell))
    return tokens

def detect_table_type(table: Dict) -> str:
    """Heuristic type detection based on keyword hints and simple patterns."""
    try:
        tokens = [t.lower() for t in _flatten(table)]
        token_set = set(tokens)
        # Quick keyword scoring
        scores = {}
        for type_name, hints in TYPE_PRIORITY:
            scores[type_name] = sum(1 for h in hints if any(h in t for t in tokens))
        # Date-heavy schedule detection
        date_hits = 0
        for t in tokens:
            for p in DATE_PATTERNS:
                if re.search(p, t):
                    date_hits += 1
        if date_hits >= max(3, len(table.get("rows", [])) // 2):
            scores["schedule"] = scores.get("schedule", 0) + 2
        # Choose best
        best = max(scores.items(), key=lambda kv: kv[1])[0] if scores else "generic"
        return best if scores.get(best, 0) > 0 else "generic"
    except Exception as exc:
        logger.warning(f"Type detection failed: {exc}")
        return "generic"

def annotate_table_type(table: Dict) -> Dict:
    table_type = detect_table_type(table)
    table["table_type"] = table_type
    return table

def annotate_types(tables: List[Dict]) -> List[Dict]:
    return [annotate_table_type(t) for t in tables]

