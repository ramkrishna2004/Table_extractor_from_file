#### Phase-by-Phase Action Plan

##### Phase 1: Environment Setup and Dependencies
- **Reason**: Set up a clean environment with LlamaIndex and non-LLM libraries (pdfplumber, Camelot, img2table, UnstructuredIO). Ensure system dependencies (Ghostscript, Tesseract) for robust table extraction.
- **Chain of Thought**: LlamaIndex requires minimal dependencies; external tools need system libraries. Verify compatibility to avoid runtime errors.
- **ReAct**: *Reason*: Ghostscript/Tesseract are critical for Camelot/img2table. *Act*: Install via package manager. *Observe*: Test imports to confirm setup.
- **Steps**:
  1. Create virtual environment: `python -m venv table_extractor_env` and activate (`source table_extractor_env/bin/activate`).
  2. Install Python dependencies: `pip install fastapi uvicorn llama-index pdfplumber camelot-py img2table unstructured[all-docs] pillow opencv-python tesseract python-dotenv`.
  3. Install system dependencies:
     - Ubuntu: `sudo apt-get update && sudo apt-get install -y ghostscript tesseract-ocr poppler-utils`.
  4. Create `main.py`: `from fastapi import FastAPI; app = FastAPI();`.
  5. Create `.env` file (empty, as no API keys needed).
- **Expected Outcome**: Environment ready; test with `python -c "import llama_index.core, pdfplumber, camelot, img2table, unstructured"` (no errors).
- **Complications**: Ghostscript/Tesseract installation may fail on some systems; fallback to pdfplumber-only if needed.

##### Phase 2: Implement Branch 1 - Input Ingestion (FastAPI with SimpleDirectoryReader)
- **Reason**: Use FastAPI for file uploads and LlamaIndex’s `SimpleDirectoryReader` to load files, ensuring seamless integration with later parsing steps.
- **Chain of Thought**: FastAPI handles async uploads; `SimpleDirectoryReader` supports PDFs/images and allows custom parsers for tables. Validate file types to prevent crashes.
- **ReAct**: *Reason*: File type validation ensures compatibility with parsers. *Act*: Check MIME types and size. *Observe*: Confirm files load correctly.
- **Steps**:
  1. Set up FastAPI endpoint: Create `POST /extract-tables` to accept `UploadFile`.
  2. Validate file: Check size (<50MB) and MIME type (`application/pdf`, `image/png`, `image/jpeg`).
  3. Save temporarily: Store file in `/tmp` with sanitized filename.
  4. Load with LlamaIndex: Use `SimpleDirectoryReader` to read file, preparing for custom parsers in Branch 3.
- **Expected Outcome**: Upload PDF/image via curl/Postman; `SimpleDirectoryReader` loads file without errors.
- **Complications**: Scanned PDFs may lack text layers, requiring image conversion in Branch 2.

##### Phase 3: Implement Branch 2 - Preprocessing
- **Reason**: Preprocess PDFs/images to ensure compatibility with table extraction tools (e.g., convert PDFs to images for img2table/UnstructuredIO; enhance images for OCR accuracy).
- **Chain of Thought**: Scanned PDFs and images need OCR; text-based PDFs can use pdfplumber/Camelot directly. Image enhancement (contrast, deskew) improves OCR results.
- **ReAct**: *Reason*: OCR tools like Tesseract (used by img2table) fail on low-quality images. *Act*: Apply OpenCV enhancements. *Observe*: Test enhanced images for better extraction.
- **Steps**:
  1. Convert PDFs to images: Use PyMuPDF (`fitz`) to render each page as a PNG.
  2. Enhance images: Apply OpenCV contrast adjustment (alpha=1.5) and deskewing to improve OCR for scanned PDFs/images.
  3. Handle images: Resize large images (>2MB) to reduce memory usage; ensure PNG format for img2table/UnstructuredIO.
  4. Integrate with LlamaIndex: Pass preprocessed images as `ImageDocument` or bytes to `SimpleDirectoryReader`.
- **Expected Outcome**: PDFs yield list of enhanced PNG bytes; images are resized/enhanced. Test with sample scanned PDF.
- **Complications**: Low-resolution images may still cause OCR errors; deskewing may not handle all rotations.

##### Phase 4: Implement Branch 3 - Core Extraction
- **Reason**: Use LlamaIndex’s `SimpleDirectoryReader` with custom parsers (pdfplumber, Camelot, img2table, UnstructuredIO) to extract tables, combining tools for robustness across text-based PDFs, scanned PDFs, and images.
- **Chain of Thought**: pdfplumber is fast for text-based PDFs; Camelot handles complex layouts; img2table/UnstructuredIO cover images/scans. LlamaIndex’s `file_extractor` unifies parsing. Fallback logic ensures reliability.
- **ReAct**: *Reason*: No single tool handles all cases (e.g., pdfplumber fails on scans). *Act*: Try tools sequentially (pdfplumber → Camelot → img2table/UnstructuredIO). *Observe*: Validate output against Pydantic schema.
- **Steps**:
  1. Define custom parsers: Create a `file_extractor` dictionary mapping file extensions (`.pdf`, `.png`, `.jpg`) to parsers.
     - **pdfplumber Parser**: Extract text-based tables; convert to JSON.
     - **Camelot Parser**: Handle complex PDF tables (lattice/stream modes); fallback if pdfplumber fails.
     - **img2table Parser**: Extract tables from images/scanned PDF pages using Tesseract OCR.
     - **UnstructuredIO Parser**: Extract tables from PDFs/images as markdown; convert to JSON.
  2. Configure `SimpleDirectoryReader`: Pass `file_extractor` to load and parse files.
  3. Fallback logic: For PDFs, try pdfplumber, then Camelot, then img2table on converted images. For images, use img2table and UnstructuredIO.
  4. Output structure: Ensure all parsers output JSON with `{table_id: int, headers: list[str], rows: list[list[str]]}`.
- **Expected Outcome**: Extracts tables from text PDFs (pdfplumber/Camelot), scanned PDFs (img2table/UnstructuredIO), and images; outputs consistent JSON.
- **Complications**: Accuracy drops (~70-80%) for complex layouts (e.g., rotated/nested tables); tool-specific tuning (e.g., Camelot’s table_areas) may be needed.

##### Phase 5: Implement Branch 4 - Postprocessing & Output
- **Reason**: Aggregate tables from all pages/images, validate against Pydantic schema, and output JSON.
- **Chain of Thought**: Parsers may produce inconsistent formats (e.g., DataFrames, markdown); Pydantic ensures uniformity. Handle empty outputs gracefully.
- **ReAct**: *Reason*: Inconsistent formats can break JSON output. *Act*: Use Pydantic for validation. *Observe*: Check for empty/malformed tables.
- **Steps**:
  1. Define Pydantic schema: `Table` (table_id, headers, rows) and `ExtractionResult` (tables).
  2. Aggregate results: Collect tables from all parsers; add `source_page` metadata for PDFs.
  3. Validate: Use Pydantic to ensure JSON structure; handle malformed outputs.
  4. Handle edge cases: Return `{message: "No tables found"}` if empty.
  5. Return JSON: Format as `{"extracted_tables": [...]}` via FastAPI.
- **Expected Outcome**: JSON response like `{"extracted_tables": [{"table_id": 1, "source_page": 1, "headers": [...], "rows": [...]}]}`.
- **Complications**: Markdown parsing (from UnstructuredIO) may require cleanup; OCR errors may produce misaligned rows.

##### Phase 6: Implement Branch 5 - Cross-Cutting Concerns
- **Reason**: Ensure reliability with error handling and performance optimization; minimal security (filename sanitization, size limits).
- **Chain of Thought**: Tool failures (e.g., Camelot’s Ghostscript errors) need handling; async I/O improves scalability. Caching reduces redundant processing.
- **ReAct**: *Reason*: Tool-specific errors can crash pipeline. *Act*: Wrap in try-except; log errors. *Observe*: Monitor performance on large PDFs.
- **Steps**:
  1. Error handling: Use try-except in FastAPI endpoint; log errors with `logging`.
  2. Performance: Use async FastAPI endpoints; cache preprocessed images (e.g., hash-based in `/tmp`).
  3. Security (minimal): Sanitize filenames; enforce 50MB file size limit.
  4. Testing: Write pytest cases for each parser and end-to-end flow.
  5. Scalability: Run with `uvicorn --workers 4` for parallel processing.
- **Expected Outcome**: System handles errors gracefully; processes 10-page PDF in ~5-20 seconds; tests pass.
- **Complications**: Ghostscript/Tesseract errors may require manual setup; caching needs cleanup to avoid disk issues.

##### Phase 7: Integration, Testing, and Deployment
- **Reason**: Tie components together; validate with diverse inputs; deploy locally.
- **Chain of Thought**: End-to-end testing ensures tool integration; Docker simplifies deployment. Diverse test cases (text PDFs, scanned PDFs, images) expose weaknesses.
- **ReAct**: *Reason*: Integration may fail due to parser inconsistencies. *Act*: Test with varied inputs. *Observe*: Tune parameters if accuracy is low.
- **Steps**:
  1. Integrate: Combine FastAPI, `SimpleDirectoryReader`, and parsers in `main.py`.
  2. Test: Use sample PDFs (text-based, scanned) and images; verify JSON output against expected schema.
  3. Tune: Adjust Camelot parameters (e.g., table_areas) or img2table OCR settings for low accuracy cases.
  4. Deploy: Create Dockerfile: `FROM python:3.12; RUN apt-get update && apt-get install -y ghostscript tesseract-ocr poppler-utils; COPY . /app; RUN pip install -r requirements.txt; CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]`.
- **Expected Outcome**: System processes diverse inputs; ~5-20 seconds for 10-page PDF; ~70-80% accuracy for complex tables.
- **Complications**: Tuning may be needed for specific documents; system dependencies complicate Docker setup.

##### Phase 8: LLM Integration Foundation
- **Reason**: Integrate local LLM (Ollama at http://192.168.0.181:1234) to achieve >99% accuracy while maintaining non-LLM fallback for reliability.
- **Chain of Thought**: LLM can handle complex layouts, context understanding, and edge cases that traditional parsers miss. Hybrid approach ensures reliability through fallback.
- **ReAct**: *Reason*: Current 70-80% accuracy insufficient for production. *Act*: Add LLM as enhancement layer. *Observe*: Monitor accuracy improvements and performance impact.
- **Steps**:
  1. Add `httpx` dependency for async HTTP client to `requirements.txt`.
  2. Create `llm_client.py`: Ollama API wrapper with timeout/retry logic.
  3. Update `config.py`: Add LLM endpoint, model, timeout, temperature settings.
  4. Create `prompts.py`: Structured prompt templates for table extraction.
  5. Add LLM configuration validation and health checks.
- **Expected Outcome**: LLM client ready; can make API calls to local Ollama instance.
- **Complications**: Network connectivity, model loading time, memory usage on LLM server.

##### Phase 9: Multi-Modal Input Preparation
- **Reason**: Prepare rich context (text + images) for LLM to maximize extraction accuracy across all document types.
- **Chain of Thought**: LLM needs both textual content and visual context to understand table structure, especially for scanned documents and complex layouts.
- **ReAct**: *Reason*: Text-only input misses visual cues; image-only misses text-based tables. *Act*: Combine both modalities. *Observe*: Measure accuracy improvement with multi-modal input.
- **Steps**:
  1. Extract text content from PDFs using pdfplumber for each page.
  2. Convert preprocessed images to base64 for LLM consumption.
  3. Create structured input combining text + image references in `enhancement.py`.
  4. Add input size optimization (chunking for large documents >10 pages).
  5. Implement context window management for long documents.
- **Expected Outcome**: Rich multi-modal input prepared for LLM; handles documents up to 50MB efficiently.
- **Complications**: Base64 encoding increases payload size; need chunking strategy for large documents.

##### Phase 10: LLM Enhancement Pipeline
- **Reason**: Implement LLM validation and enhancement of non-LLM extraction results to achieve >99% accuracy.
- **Chain of Thought**: LLM can correct errors, fill missing data, and understand context that traditional parsers miss. Compare and merge results for best accuracy.
- **ReAct**: *Reason*: Non-LLM results provide good baseline; LLM can enhance and correct. *Act*: Implement result comparison and enhancement. *Observe*: Track accuracy improvements and processing time.
- **Steps**:
  1. Create LLM extraction function in `enhancement.py` with structured prompts.
  2. Implement result comparison (non-LLM vs LLM) with confidence scoring.
  3. Add merge strategy for multiple extraction results (best of both worlds).
  4. Create LLM result validation against Pydantic schema.
  5. Add extraction quality metrics and logging.
- **Expected Outcome**: LLM enhances non-LLM results; achieves >99% accuracy on test documents.
- **Complications**: LLM may hallucinate; need validation and confidence scoring.

##### Phase 11: Smart Routing & Optimization
- **Reason**: Optimize when to use LLM vs non-LLM based on document complexity and system load for best performance/accuracy trade-off.
- **Chain of Thought**: Not all documents need LLM processing; simple tables can be handled quickly by traditional parsers. Smart routing improves efficiency.
- **ReAct**: *Reason*: LLM processing is slower and resource-intensive. *Act*: Implement complexity detection and smart routing. *Observe*: Monitor performance and accuracy trade-offs.
- **Steps**:
  1. Add document complexity detection in `routing.py` (table count, layout complexity, image quality).
  2. Implement smart routing logic (simple docs → non-LLM, complex docs → LLM).
  3. Add performance monitoring and A/B testing framework.
  4. Create caching for LLM results to avoid reprocessing identical documents.
  5. Add system load monitoring for dynamic routing decisions.
- **Expected Outcome**: Optimal routing decisions; 15-40 seconds average processing time with >99% accuracy.
- **Complications**: Complexity detection may be inaccurate; need fallback mechanisms.

##### Phase 12: Advanced Features & Monitoring
- **Reason**: Add advanced features for production deployment and continuous accuracy monitoring.
- **Chain of Thought**: Production systems need monitoring, feedback loops, and domain-specific optimizations for maximum accuracy.
- **ReAct**: *Reason*: Different document types need specialized handling. *Act*: Add domain-specific features and monitoring. *Observe*: Track accuracy trends and user feedback.
- **Steps**:
  1. Add table type detection (financial, scientific, academic, etc.) with specialized prompts.
  2. Implement table relationship detection across pages.
  3. Create confidence-based result ranking and user feedback loop.
  4. Add comprehensive monitoring in `monitoring.py` (accuracy, performance, errors).
  5. Create accuracy dashboard and alerting system.
- **Expected Outcome**: Production-ready system with >99% accuracy, comprehensive monitoring, and continuous improvement.
- **Complications**: Domain-specific prompts need tuning; monitoring adds complexity.

#### Summary
This enhanced plan leverages both traditional parsers (pdfplumber, Camelot, img2table) and local LLM (Ollama) for hybrid table extraction achieving >99% accuracy. The system maintains non-LLM fallback for reliability while using LLM enhancement for maximum accuracy. It's optimized for production deployment with smart routing, monitoring, and continuous improvement capabilities. The hybrid approach ensures both speed (15-40 seconds) and accuracy (>99%) across diverse document types.

##### Phase 13: TrOCR Selective OCR Add-on (Performance-Aware)
- **Reason**: Improve text accuracy in hard/borderless tables and low-quality scans without a large latency penalty by using TrOCR selectively where Tesseract is weak.
- **Chain of Thought**: Preserve existing structure detection (pdfplumber/Camelot/img2table). Apply TrOCR only to cell crops that are empty/low-confidence after the fast pass, or when routing flags a page as borderless/low SNR.
- **ReAct**: *Reason*: TrOCR is slower but more robust than Tesseract. *Act*: Batch crops, cache results, cap per-page cells, enable via routing. *Observe*: Track improved fill-rate and bounded time.
- **Steps**:
  1. Create `ocr_trocr.py` with a singleton loader for `TrOCRProcessor` + `VisionEncoderDecoderModel` and `ocr_batch(pil_images, batch_size)` under `torch.inference_mode()`.
  2. Extend `config.py` with toggles: `TROCR_ENABLED`, `TROCR_MODEL`, `TROCR_DEVICE`, `TROCR_BATCH_SIZE`, `TROCR_MAX_CELLS_PER_PAGE`.
  3. Add routing signal in `routing.py` (`use_trocr`) based on: Camelot `stream` (borderless), img2table low confidence/high empty-cell ratio, low SNR/scan quality.
  4. In `extraction.py`, after table structure detection:
     - Crop cells to PIL images.
     - First pass: Tesseract batch OCR.
     - Second pass (conditional): TrOCR for empty/low-confidence cells, batched and capped by `TROCR_MAX_CELLS_PER_PAGE`.
     - Write text back to cells.
  5. Add OCR result caching (keyed by `model,device,image_hash,bbox,PREPROCESS_VERSION`) to avoid duplicate work.
- **Expected Outcome**: +5–15% text accuracy improvement on difficult tables, with selective usage keeping end-to-end latency within targets.
- **Complications**: Model download size; GPU optional. Implement graceful CPU fallback and warmup.

##### Phase 14: Performance & Observability Enhancements
- **Reason**: Current end-to-end times are high. Precise timing, early-exit, and resource guards are needed to hit latency targets.
- **Chain of Thought**: Identify hotspots (PDF→image, Camelot lattice, OCR, LLM). Reduce work (early-exit), parallelize safely, cache aggressively, and tune DPI/thresholds.
- **ReAct**: *Reason*: Without measurement we guess. *Act*: Add timers and structured logs per layer; implement early-exit and bounded parallelism; tune routing thresholds. *Observe*: Monitor p50/p95 per layer and overall.
- **Steps**:
  1. Add lightweight timing decorators and structured logs for: PDF render (per page), preprocessing, each extractor (pdfplumber, Camelot stream/lattice), OCR (Tesseract/TrOCR), merging, validation, and LLM (if enabled).
  2. Early-exit orchestration: Try `pdfplumber` → `Camelot stream` and stop when score exceeds threshold; use `lattice`/`img2table` only if needed.
  3. Parallelism: Process pages with a bounded process pool (`MAX_WORKERS = cores-1`), chunk large docs; avoid oversubscription.
  4. DPI/routing tuning: Default `PDF_RENDER_DPI=200`; escalate only for low-res scans. Skip PDF→image for text-layer PDFs handled by `pdfplumber`.
  5. Caching: Ensure page image cache keyed by `(file_hash,page,PREPROCESS_VERSION)`; add OCR cache as in Phase 13.
  6. Controls: Cap TrOCR cells per page; set Tesseract `--oem/--psm` appropriately; prefer digits/alnum modes when applicable.
- **Expected Outcome**: Simple documents finish in 8–12s (10 pages), medium 12–20s, complex 15–25s on CPU; faster with GPU for TrOCR.
- **Complications**: Memory pressure from parallelism; mitigate via chunking and worker caps.

##### Configuration Additions (to `config.py`)
```
# Performance
PDF_RENDER_DPI = 200
PREPROCESS_VERSION = "v2"
MAX_WORKERS = None  # auto: max(1, os.cpu_count()-1)

# Routing thresholds
SIMPLE_THRESHOLD = 0.3
COMPLEX_THRESHOLD = 0.7

# TrOCR
TROCR_ENABLED = False
TROCR_MODEL = "microsoft/trocr-small-printed"
TROCR_DEVICE = "cuda"  # or auto-detect at runtime
TROCR_BATCH_SIZE = 32
TROCR_MAX_CELLS_PER_PAGE = 300
```

##### Milestones (incremental delivery)
1. Baseline endpoint + config (Phases 1–2).
2. Preprocessing + traditional extraction with early-exit (Phases 3–4).
3. Add timing/metrics to identify bottlenecks (Phase 14 steps 1–2).
4. Integrate TrOCR selectively with caching (Phase 13 full).
5. Merge/validate/output polish (Phase 5) and routing optimization (Phase 11 tune thresholds).
6. Keep LLM foundation present but disabled by default (Phases 8–10 off by default).