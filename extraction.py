from pathlib import Path
from typing import Dict, List, Optional, Tuple
import hashlib

from config import logger, TROCR_ENABLED, TROCR_BATCH_SIZE, TROCR_MAX_CELLS_PER_PAGE, GOOD_ENOUGH_SCORE, MAX_WORKERS
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
import cv2
import numpy as np
try:
    from ocr_trocr import get_trocr_instance
except Exception:
    get_trocr_instance = None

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


def _estimate_grid_from_image(image_path: str) -> List[List[Tuple[int, int, int, int]]]:
    """Heuristic to estimate a table-like grid of cell boxes from a page image.
    Returns list of rows; each row is a list of (x1,y1,x2,y2) boxes.
    Used to provide cell crops for OCR when extractor lacks cell-level text.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    # Binarize and detect lines
    thr = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    horizontal = thr.copy()
    vertical = thr.copy()
    cols = img.shape[1]
    rows = img.shape[0]
    horizontal_size = max(10, cols // 30)
    vertical_size = max(10, rows // 30)
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    horizontal = cv2.erode(horizontal, hor_kernel)
    horizontal = cv2.dilate(horizontal, hor_kernel)
    vertical = cv2.erode(vertical, ver_kernel)
    vertical = cv2.dilate(vertical, ver_kernel)
    grid = cv2.add(horizontal, vertical)
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 15:
            continue
        cells.append((x, y, x + w, y + h))
    # Sort into rows by y, then by x
    cells.sort(key=lambda b: (b[1], b[0]))
    rows_out: List[List[Tuple[int, int, int, int]]] = []
    current_row: List[Tuple[int, int, int, int]] = []
    y_threshold = 10
    last_y = None
    for box in cells:
        if last_y is None or abs(box[1] - last_y) <= y_threshold:
            current_row.append(box)
            last_y = box[1] if last_y is None else (last_y + box[1]) // 2
        else:
            current_row.sort(key=lambda b: b[0])
            if current_row:
                rows_out.append(current_row)
            current_row = [box]
            last_y = box[1]
    if current_row:
        current_row.sort(key=lambda b: b[0])
        rows_out.append(current_row)
    return rows_out


def _crop_boxes_to_pil(image_path: str, boxes: List[Tuple[int, int, int, int]]) -> List[Image.Image]:
    pil_img = Image.open(image_path).convert("RGB")
    crops: List[Image.Image] = []
    for (x1, y1, x2, y2) in boxes:
        x1c, y1c, x2c, y2c = max(0, x1), max(0, y1), max(0, x2), max(0, y2)
        crops.append(pil_img.crop((x1c, y1c, x2c, y2c)))
    return crops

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
        # Parallelize per image with bounded processes
        workers = MAX_WORKERS if isinstance(MAX_WORKERS, int) and MAX_WORKERS > 0 else max(1, (os.cpu_count() or 2) - 1)

        def _worker(img_path: str):
            try:
                engine = TesseractOCR(psm=6)
                img_doc = I2TImage(src=img_path)
                tables = img_doc.extract_tables(ocr=engine, implicit_rows=True)
                out = []
                for t in tables or []:
                    try:
                        df = getattr(t, "df", None)
                        if df is not None:
                            rows = [[str(c) if c is not None else "" for c in r] for r in df.values.tolist()]
                        else:
                            content = getattr(t, "content", None)
                            rows = [[str(c) if c is not None else "" for c in row] for row in (content or [])]
                        headers, data_rows = pick_headers_and_rows(rows)
                        if headers and data_rows and all(len(row) == len(headers) for row in data_rows):
                            out.append({
                                "headers": headers,
                                "rows": data_rows,
                            })
                    except Exception:
                        continue
                return out
            except Exception:
                return []

        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {pool.submit(_worker, path): idx for idx, path in enumerate(image_paths, start=1)}
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    tables_list = fut.result()
                except Exception:
                    tables_list = []
                for t in tables_list:
                    results.append({
                        "table_id": table_id,
                        "source_page": idx,
                        "headers": t["headers"],
                        "rows": t["rows"],
                    })
                    table_id += 1
    except Exception as exc:
        logger.info("img2table extraction failed: %s", exc)
    return results


def fill_missing_cells_with_trocr(image_paths: List[str], tables: List[Dict]) -> List[Dict]:
    """Attempt to improve empty cells using TrOCR by estimating a grid and OCRing crops.
    This is a conservative heuristic when detailed cell coordinates are unavailable.
    """
    if not TROCR_ENABLED or get_trocr_instance is None:
        return tables
    try:
        trocr = get_trocr_instance()
    except Exception:
        return tables
    updated: List[Dict] = []
    for t in tables:
        page = t.get("source_page") or 1
        if page - 1 < 0 or page - 1 >= len(image_paths):
            updated.append(t)
            continue
        img_path = image_paths[page - 1]
        grid = _estimate_grid_from_image(img_path)
        if not grid:
            updated.append(t)
            continue
        rows = t.get("rows", [])
        headers = t.get("headers", [])
        max_cells = TROCR_MAX_CELLS_PER_PAGE
        needs_ocr_boxes: List[Tuple[int, int, int, int]] = []
        idx_map: List[Tuple[int, int]] = []
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                if max_cells <= 0:
                    break
                if not cell or not str(cell).strip():
                    # Map to grid if available
                    if r_idx < len(grid) and c_idx < len(grid[r_idx]):
                        needs_ocr_boxes.append(grid[r_idx][c_idx])
                        idx_map.append((r_idx, c_idx))
                        max_cells -= 1
            if max_cells <= 0:
                break
        if not needs_ocr_boxes:
            updated.append(t)
            continue
        crops = _crop_boxes_to_pil(img_path, needs_ocr_boxes)
        try:
            texts = trocr.ocr_batch(crops, batch_size=TROCR_BATCH_SIZE)
        except Exception:
            updated.append(t)
            continue
        # Write back
        for (r_idx, c_idx), txt in zip(idx_map, texts):
            t["rows"][r_idx][c_idx] = txt
        updated.append(t)
    return updated

def deduplicate_tables(tables: List[Dict]) -> List[Dict]:
    seen = set()
    unique_tables = []
    for table in tables:
        table_key = hashlib.md5(str((table["headers"], table["rows"])).encode()).hexdigest()
        if table_key not in seen:
            seen.add(table_key)
            unique_tables.append(table)
    return unique_tables

def _score_table(headers: List[str], rows: List[List[str]]) -> float:
    if not headers or not rows:
        return 0.0
    num_cells = len(headers) * len(rows)
    if num_cells == 0:
        return 0.0
    filled = sum(1 for r in rows for c in r if str(c).strip())
    structure = 1.0 if all(len(r) == len(headers) for r in rows) else 0.0
    header_quality = min(1.0, sum(1 for h in headers if str(h).strip()) / max(1, len(headers)))
    return 0.6 * (filled / num_cells) + 0.3 * structure + 0.1 * header_quality


def extract_tables(pdf_path: Path, image_paths: List[str]) -> List[Dict]:
    results = []
    # Try fast methods first with early-exit when good enough
    pdfplumber_results = extract_with_pdfplumber(pdf_path)
    results.extend(pdfplumber_results)
    if results:
        best = max((_score_table(r.get("headers", []), r.get("rows", [])) for r in results), default=0.0)
        logger.info(f"Best pdfplumber table score: {best:.2f}")
    if results:
        best = max((_score_table(r.get("headers", []), r.get("rows", [])) for r in results), default=0.0)
        if best >= GOOD_ENOUGH_SCORE:
            # Skip slower methods
            if image_paths and TROCR_ENABLED:
                try:
                    results = fill_missing_cells_with_trocr(image_paths, results)
                except Exception:
                    pass
            results = deduplicate_tables(results)
            return [r for r in results if r["headers"] and r["rows"] and all(len(row) == len(r["headers"]) for row in r["rows"])]

    camelot_results = extract_with_camelot(pdf_path, image_paths)
    results.extend(camelot_results)
    if camelot_results:
        best = max((_score_table(r.get("headers", []), r.get("rows", [])) for r in camelot_results), default=0.0)
        logger.info(f"Best camelot table score: {best:.2f}")
    if results:
        best = max((_score_table(r.get("headers", []), r.get("rows", [])) for r in results), default=0.0)
        if best >= GOOD_ENOUGH_SCORE:
            if image_paths and TROCR_ENABLED:
                try:
                    results = fill_missing_cells_with_trocr(image_paths, results)
                except Exception:
                    pass
            results = deduplicate_tables(results)
            return [r for r in results if r["headers"] and r["rows"] and all(len(row) == len(r["headers"]) for row in r["rows"])]

    img2table_results = extract_with_img2table(image_paths)
    results.extend(img2table_results)
    if img2table_results:
        best = max((_score_table(r.get("headers", []), r.get("rows", [])) for r in img2table_results), default=0.0)
        logger.info(f"Best img2table table score: {best:.2f}")
    # Phase 13: selectively fill with TrOCR
    if results and image_paths and TROCR_ENABLED:
        try:
            results = fill_missing_cells_with_trocr(image_paths, results)
        except Exception:
            pass
    results = deduplicate_tables(results)
    return [r for r in results if r["headers"] and r["rows"] and all(len(row) == len(r["headers"]) for row in r["rows"])]