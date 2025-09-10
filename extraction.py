from pathlib import Path
from typing import Dict, List, Optional, Tuple
import hashlib

from config import logger

try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    import camelot
except Exception:
    camelot = None

try:
    from img2table.document import Image as I2TImage
    from img2table.ocr import TesseractOCR
except Exception:
    I2TImage = None
    TesseractOCR = None

def pick_headers_and_rows(rows: List[List[Optional[str]]]) -> Tuple[List[str], List[List[str]]]:
    if not rows:
        return [], []
    headers: List[str] = []
    data_rows: List[List[str]] = []
    header_found = False
    for row in rows:
        non_empty = sum(1 for cell in row if cell is not None and str(cell).strip())
        total_cells = max(1, len(row))
        # Skip rows with <20% filled
        if non_empty / total_cells < 0.2:
            continue
        if not header_found and non_empty / total_cells >= 0.5:
            headers = [(cell if cell is not None else "").strip() for cell in row]
            header_found = True
            continue
        if header_found:
            normalized = [(cell if cell is not None else "").strip() for cell in row]
            # Pad or truncate to header length
            if len(normalized) < len(headers):
                normalized += [""] * (len(headers) - len(normalized))
            elif len(normalized) > len(headers):
                normalized = normalized[: len(headers)]
            data_rows.append(normalized)
    if not headers and rows:
        headers = [(cell if cell is not None else "").strip() for cell in rows[0]]
        for row in rows[1:]:
            normalized = [(cell if cell is not None else "").strip() for cell in row]
            if len(normalized) < len(headers):
                normalized += [""] * (len(headers) - len(normalized))
            elif len(normalized) > len(headers):
                normalized = normalized[: len(headers)]
            data_rows.append(normalized)
    return headers, data_rows

def detect_table_areas(image_path: str) -> List[str]:
    """Detect table regions in an image for Camelot using OpenCV."""
    import cv2
    import numpy as np
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    # Apply thresholding and contour detection
    _, thresh = cv2.threshold(img, 240, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 50 and h > 50:  # Filter small contours
            # Convert to Camelot's table_areas format: "x1,y1,x2,y2"
            areas.append(f"{x},{img.shape[0]-y},{x+w},{img.shape[0]-(y+h)}")
    return areas

def extract_with_pdfplumber(pdf_path: Path) -> List[Dict]:
    if pdfplumber is None:
        return []
    results: List[Dict] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            table_id = 1
            for page_num, page in enumerate(pdf.pages, start=1):
                # Try line-based strategy
                try:
                    tables = page.extract_tables({"vertical_strategy": "lines", "horizontal_strategy": "lines"})
                except Exception:
                    tables = []
                for tbl in tables or []:
                    norm_rows = [[str(c) if c is not None else "" for c in row] for row in (tbl or [])]
                    headers, data_rows = pick_headers_and_rows(norm_rows)
                    if headers and data_rows:
                        results.append({
                            "table_id": table_id,
                            "source_page": page_num,
                            "headers": headers,
                            "rows": data_rows,
                        })
                        table_id += 1
                # Fallback: default extraction (no explicit strategies)
                if not tables:
                    try:
                        tables = page.extract_tables()
                    except Exception:
                        tables = []
                    for tbl in tables or []:
                        norm_rows = [[str(c) if c is not None else "" for c in row] for row in (tbl or [])]
                        headers, data_rows = pick_headers_and_rows(norm_rows)
                        if headers and data_rows:
                            results.append({
                                "table_id": table_id,
                                "source_page": page_num,
                                "headers": headers,
                                "rows": data_rows,
                            })
                            table_id += 1
    except Exception as exc:
        logger.info("pdfplumber extraction failed: %s", exc)
    return results

def extract_with_camelot(pdf_path: Path, image_paths: List[str]) -> List[Dict]:
    if camelot is None:
        return []
    results: List[Dict] = []
    try:
        # 1) Lattice mode (good for ruled tables)
        table_areas = []
        for img_path in image_paths:
            table_areas.extend(detect_table_areas(img_path))
        if table_areas:
            tables_lattice = camelot.read_pdf(str(pdf_path), flavor="lattice", pages="all", table_areas=table_areas)
        else:
            tables_lattice = camelot.read_pdf(str(pdf_path), flavor="lattice", pages="all")
        table_id = 1
        for table in tables_lattice:
            df = table.df
            rows = [[str(c) if c is not None else "" for c in r] for r in df.values.tolist()]
            headers, data_rows = pick_headers_and_rows(rows)
            if headers and data_rows:
                page_num = int(getattr(table, "page", 0)) or None
                results.append({
                    "table_id": table_id,
                    "source_page": page_num,
                    "headers": headers,
                    "rows": data_rows,
                })
                table_id += 1

        # 2) Stream mode (good for borderless tables). Always run to catch missed pages.
        tables_stream = camelot.read_pdf(str(pdf_path), flavor="stream", pages="all", edge_tol=50, row_tol=10)
        for table in tables_stream:
            df = table.df
            rows = [[str(c) if c is not None else "" for c in r] for r in df.values.tolist()]
            headers, data_rows = pick_headers_and_rows(rows)
            if headers and data_rows:
                page_num = int(getattr(table, "page", 0)) or None
                results.append({
                    "table_id": table_id,
                    "source_page": page_num,
                    "headers": headers,
                    "rows": data_rows,
                })
                table_id += 1
    except Exception as exc:
        logger.info("camelot extraction failed: %s", exc)
    return results

def extract_with_img2table(image_paths: List[str]) -> List[Dict]:
    if I2TImage is None or TesseractOCR is None:
        return []
    results: List[Dict] = []
    table_id = 1
    try:
        ocr_engine = TesseractOCR(psm=6)
        for idx, img_path in enumerate(image_paths, start=1):
            img_doc = I2TImage(src=img_path)
            tables = img_doc.extract_tables(ocr=ocr_engine, implicit_rows=True)
            for t in tables or []:
                rows = []
                try:
                    df = getattr(t, "df", None)
                    if df is not None:
                        rows = [[str(c) if c is not None else "" for c in r] for r in df.values.tolist()]
                    else:
                        content = getattr(t, "content", None)
                        if content is not None:
                            rows = [[str(c) if c is not None else "" for c in row] for row in content]
                    headers, data_rows = pick_headers_and_rows(rows)
                    if headers and data_rows and all(len(row) == len(headers) for row in data_rows):
                        results.append({
                            "table_id": table_id,
                            "source_page": idx,
                            "headers": headers,
                            "rows": data_rows,
                        })
                        table_id += 1
                except Exception:
                    continue
    except Exception as exc:
        logger.info("img2table extraction failed: %s", exc)
    return results

def deduplicate_tables(tables: List[Dict]) -> List[Dict]:
    seen = set()
    unique_tables = []
    for table in tables:
        table_key = hashlib.md5(str((table["headers"], table["rows"])).encode()).hexdigest()
        if table_key not in seen:
            seen.add(table_key)
            unique_tables.append(table)
    return unique_tables

def extract_tables(pdf_path: Path, image_paths: List[str]) -> List[Dict]:
    results = []
    pdfplumber_results = extract_with_pdfplumber(pdf_path)
    results.extend(pdfplumber_results)
    camelot_results = extract_with_camelot(pdf_path, image_paths)
    results.extend(camelot_results)
    img2table_results = extract_with_img2table(image_paths)
    results.extend(img2table_results)
    results = deduplicate_tables(results)
    return [r for r in results if r["headers"] and r["rows"] and all(len(row) == len(r["headers"]) for row in r["rows"])]