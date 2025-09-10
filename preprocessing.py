from pathlib import Path
from typing import Dict, List
import uuid
import glob

import numpy as np
import cv2
from PIL import Image
from fastapi import HTTPException, UploadFile

from config import TMP_DIR, MAX_UPLOAD_BYTES, logger, sha256_file, PREPROCESS_VERSION

try:
    from pdf2image import convert_from_path
except Exception:
    convert_from_path = None

def sanitize_filename(original_name: str) -> str:
    import re
    if not original_name:
        original_name = f"upload-{uuid.uuid4().hex}"
    name = re.sub(r"[^A-Za-z0-9._-]", "_", original_name)
    if not name or name.startswith("."):
        name = f"upload-{uuid.uuid4().hex}"
    return name

def save_upload_to_tmp(upload: UploadFile) -> Dict[str, str]:
    sanitized_name = sanitize_filename(upload.filename or "")
    dest_path = TMP_DIR / sanitized_name
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    bytes_written = 0
    with dest_path.open("wb") as out_file:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                out_file.close()
                try:
                    dest_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise HTTPException(status_code=413, detail="File too large (max 50MB)")
            out_file.write(chunk)

    return {"filename": sanitized_name, "path": str(dest_path), "size_bytes": str(bytes_written)}

def detect_table_bounds(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = []
    for contour in contours:
        if cv2.contourArea(contour) < 1000:
            continue
        rect = cv2.minAreaRect(contour)
        angle = rect[2]
        if angle < -45:
            angle += 90
        if -30 <= angle <= 30:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0

def enhance_contrast_and_deskew(image_bgr: np.ndarray) -> np.ndarray:
    image_bgr = cv2.GaussianBlur(image_bgr, (3, 3), 0)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(gray)
    _, gray_enhanced = cv2.threshold(gray_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    angle = detect_table_bounds(image_bgr)
    if abs(angle) < 0.5:
        return cv2.cvtColor(gray_enhanced, cv2.COLOR_GRAY2BGR)
    (h, w) = image_bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - center[0]
    M[1, 2] += (nH / 2) - center[1]
    rotated = cv2.warpAffine(
        image_bgr,
        M,
        (nW, nH),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated

def resize_if_large(input_path: Path, image_bgr: np.ndarray) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    mega_pixels = (width * height) / 1_000_000.0
    if mega_pixels <= 10.0:
        return image_bgr
    scale = (10.0 / mega_pixels) ** 0.5
    new_w = max(1, int(width * scale))
    new_h = max(1, int(height * scale))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

def process_image_file(input_path: Path, output_path: Path) -> str:
    image_bgr = cv2.imread(str(input_path))
    if image_bgr is None:
        with Image.open(str(input_path)) as pil_img:
            image_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    image_bgr = resize_if_large(input_path, image_bgr)
    processed = enhance_contrast_and_deskew(image_bgr)
    ok = cv2.imwrite(str(output_path), processed)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to write processed image")
    return str(output_path)

def pdf_to_images(input_pdf: Path, base_stem: str) -> List[Path]:
    if convert_from_path is None:
        raise HTTPException(status_code=500, detail="pdf2image/poppler not available for PDF processing")
    pages = convert_from_path(str(input_pdf), dpi=200)
    output_paths: List[Path] = []
    for idx, page in enumerate(pages, start=1):
        out_path = TMP_DIR / f"{base_stem}-page-{idx:03d}.png"
        page.convert("RGB").save(str(out_path), format="PNG")
        output_paths.append(out_path)
    return output_paths

def preprocess_uploaded_file(saved_meta: Dict[str, str], content_type: str) -> Dict[str, List[str]]:
    src_path = Path(saved_meta["path"])
    try:
        file_hash = sha256_file(src_path)
    except Exception as exc:
        logger.warning("Failed to hash file for caching: %s", exc)
        file_hash = uuid.uuid4().hex
    original_stem = Path(saved_meta["filename"]).stem
    stem = f"{PREPROCESS_VERSION}-{file_hash}-{original_stem}"

    produced_paths: List[str] = []
    if content_type == "application/pdf":
        cached_processed = sorted(glob.glob(str(TMP_DIR / f"{stem}-page-*-processed.png")))
        if cached_processed:
            produced_paths.extend(cached_processed)
        else:
            page_pngs = pdf_to_images(src_path, stem)
            for png_path in page_pngs:
                processed_path = TMP_DIR / f"{png_path.stem}-processed.png"
                produced_paths.append(process_image_file(png_path, processed_path))
    else:
        cached_single = TMP_DIR / f"{stem}-processed.png"
        if cached_single.exists():
            produced_paths.append(str(cached_single))
        else:
            processed_path = cached_single
            produced_paths.append(process_image_file(src_path, processed_path))

    return {"preprocessed_images": produced_paths}