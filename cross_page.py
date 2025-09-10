"""
Cross-page table relationship detection.
"""

from typing import Dict, List, Tuple
from collections import defaultdict

from config import logger


def _header_signature(headers: List[str]) -> str:
    norm = [h.strip().lower() for h in headers or []]
    return "|".join(norm)


def group_tables_across_pages(tables: List[Dict]) -> List[Dict]:
    """Annotate tables with cross-page series_id if headers match across pages.
    Heuristic: same headers across consecutive pages => same series.
    """
    try:
        by_sig: Dict[str, List[Tuple[int, Dict]]] = defaultdict(list)
        for t in tables:
            sig = _header_signature(t.get("headers", []))
            by_sig[sig].append((t.get("source_page", 0), t))
        
        series_counter = 0
        for sig, items in by_sig.items():
            if not sig or len(items) <= 1:
                continue
            # Sort by page
            items.sort(key=lambda x: x[0])
            # Assign same series_id if pages are consecutive or near
            current_series = None
            prev_page = None
            for page, tbl in items:
                if current_series is None or (prev_page is not None and page - prev_page > 1):
                    series_counter += 1
                    current_series = f"series_{series_counter}"
                tbl["series_id"] = current_series
                prev_page = page
        return tables
    except Exception as exc:
        logger.warning(f"Cross-page grouping failed: {exc}")
        return tables

