from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import time
from pathlib import Path
from typing import Dict, List

from config import ALLOWED_CONTENT_TYPES, TMP_DIR, logger, ENABLE_LLM, LLM_FALLBACK_ENABLED, TROCR_ENABLED
from preprocessing import save_upload_to_tmp, preprocess_uploaded_file
from extraction import (
    extract_with_pdfplumber,
    extract_with_camelot,
    extract_with_img2table,
    deduplicate_tables,
)
from models import Table, ExtractionResult
from llm_client import get_llm_client, cleanup_llm_client
from enhancement import get_enhancer
from result_comparison import get_result_merger, get_confidence_scorer
from validation import get_batch_validator
from metrics import get_metrics_collector, get_quality_logger, generate_operation_id
from routing import get_smart_router, get_document_analyzer
from ab_testing import get_performance_monitor
from caching import get_cache_manager
from system_monitor import get_load_balancer, get_system_monitor
from classification import annotate_types
from cross_page import group_tables_across_pages
from feedback import save_feedback, get_feedback_stats
from monitoring import get_monitoring_summary, check_alerts

try:
    # Phase 2: prepare for later parsing by ensuring we can load the file with LlamaIndex
    from llama_index.core import SimpleDirectoryReader  # type: ignore
except Exception:  # pragma: no cover - optional in minimal phase
    SimpleDirectoryReader = None  # type: ignore

app = FastAPI()

# Initialize system monitoring
load_balancer = get_load_balancer()
load_balancer.start_monitoring()

# CORS for local frontend (Vite default port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Table Extraction API"}

@app.get("/health")
async def health_check():
    """Health check endpoint including LLM status."""
    health_status = {
        "status": "healthy",
        "llm_enabled": ENABLE_LLM,
        "llm_available": False,
        "llm_fallback_enabled": LLM_FALLBACK_ENABLED
    }
    
    if ENABLE_LLM:
        try:
            llm_client = await get_llm_client()
            if llm_client:
                health_status["llm_available"] = await llm_client.health_check()
        except Exception as exc:
            logger.warning(f"LLM health check failed: {exc}")
            health_status["llm_available"] = False
    
    return health_status

@app.get("/metrics")
async def get_metrics():
    """Get performance metrics and statistics."""
    metrics_collector = get_metrics_collector()
    return metrics_collector.get_performance_summary()

@app.get("/system-status")
async def get_system_status():
    """Get system status and load information."""
    system_monitor = get_system_monitor()
    load_balancer = get_load_balancer()
    
    return {
        "system_stats": system_monitor.get_system_stats(),
        "load_balancing": load_balancer.get_load_balancing_recommendation(),
        "operation_status": load_balancer.get_operation_status()
    }

@app.get("/routing-stats")
async def get_routing_stats():
    """Get smart routing statistics."""
    smart_router = get_smart_router()
    return smart_router.get_routing_statistics()

@app.get("/ab-test-results")
async def get_ab_test_results():
    """Get A/B testing results."""
    performance_monitor = get_performance_monitor()
    return performance_monitor.get_performance_summary()

@app.get("/cache-stats")
async def get_cache_stats():
    """Get cache statistics."""
    cache_manager = get_cache_manager()
    return cache_manager.get_cache_performance()

@app.get("/monitoring-summary")
async def monitoring_summary():
    """Get aggregated monitoring summary."""
    return get_monitoring_summary()

@app.get("/alerts")
async def alerts():
    """Get simple alert checks for system and accuracy."""
    return check_alerts()

@app.post("/feedback")
async def submit_feedback(payload: Dict):
    """Submit user feedback/corrections for continuous improvement."""
    save_feedback(payload)
    return {"status": "ok"}

@app.get("/feedback")
async def feedback_stats():
    """Get recent feedback stats."""
    return get_feedback_stats()

@app.get("/test-multimodal/{filename}")
async def test_multimodal_preparation(filename: str):
    """Test endpoint for multi-modal input preparation."""
    if not ENABLE_LLM:
        return {"error": "LLM not enabled"}
    
    try:
        # Find the file in tmp directory
        pdf_path = TMP_DIR / filename
        if not pdf_path.exists():
            return {"error": f"File {filename} not found in tmp directory"}
        
        # Get preprocessed images
        img_paths = []
        for img_file in TMP_DIR.glob(f"*{filename.split('.')[0]}*processed.png"):
            img_paths.append(str(img_file))
        
        if not img_paths:
            return {"error": "No preprocessed images found"}
        
        # Test multi-modal input preparation
        enhancer = get_enhancer()
        page_inputs = enhancer.input_preparer.prepare_document_input(
            pdf_path, img_paths, "PDF"
        )
        
        # Return summary
        summary = {
            "filename": filename,
            "pages_prepared": len(page_inputs),
            "preprocessed_images": len(img_paths),
            "page_summaries": []
        }
        
        for page_input in page_inputs:
            summary["page_summaries"].append({
                "page_number": page_input["page_number"],
                "text_length": len(page_input["text_content"]),
                "text_tokens": page_input["text_tokens"],
                "has_image": page_input["has_image"],
                "image_path": page_input.get("image_path")
            })
        
        return summary
        
    except Exception as exc:
        logger.error(f"Multi-modal test failed: {exc}")
        return {"error": str(exc)}

@app.post("/extract-tables")
async def extract_tables(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported file type. Use PDF/PNG/JPEG.")

    # Initialize metrics collection and load balancing
    operation_id = generate_operation_id(file.filename or "unknown", file.size or 0)
    metrics_collector = get_metrics_collector()
    quality_logger = get_quality_logger()
    load_balancer = get_load_balancer()
    
    # Check if we can start a new operation
    if not load_balancer.can_start_operation():
        raise HTTPException(status_code=503, detail="System overloaded, please try again later")
    
    current_metrics = metrics_collector.start_operation(
        operation_id, file.content_type, file.size or 0
    )

    try:
        saved_meta = save_upload_to_tmp(file)
    except HTTPException:
        logger.warning("Upload rejected due to size limit or IO error")
        load_balancer.finish_operation()
        metrics_collector.finish_operation(success=False)
        raise
    except Exception as exc:
        logger.exception("Unexpected error saving upload: %s", exc)
        load_balancer.finish_operation()
        metrics_collector.finish_operation(success=False)
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")

    # Phase 3: Preprocess into enhanced PNG(s)
    preprocessing_start = time.time()
    try:
        preprocessing_info = preprocess_uploaded_file(saved_meta, file.content_type)
        preprocessing_time = time.time() - preprocessing_start
        metrics_collector.record_preprocessing_time(preprocessing_time)
        
        # Update page count
        page_count = len(preprocessing_info.get("preprocessed_images", []))
        metrics_collector.update_page_count(page_count)
        
    except HTTPException:
        logger.warning("Preprocessing failed with HTTPException")
        load_balancer.finish_operation()
        metrics_collector.finish_operation(success=False)
        raise
    except Exception as exc:
        logger.exception("Preprocessing error: %s", exc)
        preprocessing_info = {"preprocessed_images": []}
        metrics_collector.record_preprocessing_time(time.time() - preprocessing_start)

    # Minimal Phase 2 behavior: attempt to load via SimpleDirectoryReader if available
    loaded_ok = False
    load_error = None
    if SimpleDirectoryReader is not None:
        try:
            # Using input_files to target exactly the uploaded file
            _ = SimpleDirectoryReader(input_files=[saved_meta["path"]]).load_data()
            loaded_ok = True
        except Exception as exc:  # prepare for later phases
            load_error = str(exc)
            logger.info("LlamaIndex load attempt failed: %s", exc)

    # Phase 11: Smart Routing Decision
    routing_start = time.time()
    smart_router = get_smart_router()
    system_monitor = get_system_monitor()
    cache_manager = get_cache_manager()
    performance_monitor = get_performance_monitor()
    
    # Analyze document complexity
    pdf_path = Path(saved_meta["path"])
    document_analyzer = get_document_analyzer()
    complexity = document_analyzer.analyze_document(pdf_path, file.content_type, file.size or 0)
    
    # Get system load
    system_load = system_monitor.get_current_load()
    llm_available = ENABLE_LLM
    
    # Make routing decision
    routing_decision = smart_router.make_routing_decision(
        pdf_path, file.content_type, file.size or 0, system_load, llm_available
    )
    
    # Generate document hash for caching and A/B testing
    document_hash = cache_manager.llm_cache.generate_document_hash(
        pdf_path, file.size or 0, preprocessing_info
    )
    
    # Start A/B testing
    test_id, variant = performance_monitor.start_ab_test(document_hash)
    
    routing_time = time.time() - routing_start
    logger.info(f"Routing decision: {routing_decision.routing_strategy} "
               f"(complexity: {routing_decision.complexity_score:.2f}, "
               f"LLM: {routing_decision.use_llm}, variant: {variant})")

    # Phase 4: Core extraction (traditional methods) + Phase 13 selective TrOCR
    traditional_start = time.time()
    extracted: List[Dict] = []
    extraction_notes: List[str] = []
    extraction_methods = []
    
    if file.content_type == "application/pdf":
        pdf_path = Path(saved_meta["path"])
        img_paths = preprocessing_info.get("preprocessed_images", [])
        # Run all three for PDFs: plumber → camelot → img2table on images
        via_plumber = extract_with_pdfplumber(pdf_path)
        if via_plumber:
            extracted.extend(via_plumber)
            extraction_methods.extend(["pdfplumber"] * len(via_plumber))
        else:
            extraction_notes.append("pdfplumber found no tables or failed")
        via_camelot = extract_with_camelot(pdf_path, img_paths)
        if via_camelot:
            extracted.extend(via_camelot)
            extraction_methods.extend(["camelot"] * len(via_camelot))
        else:
            extraction_notes.append("camelot found no tables or failed")
        if img_paths:
            via_i2t = extract_with_img2table(img_paths)
            if via_i2t:
                extracted.extend(via_i2t)
                extraction_methods.extend(["img2table"] * len(via_i2t))
            else:
                extraction_notes.append("img2table found no tables or failed")
    else:
        img_paths = preprocessing_info.get("preprocessed_images", [])
        if img_paths:
            via_i2t = extract_with_img2table(img_paths)
            if via_i2t:
                extracted.extend(via_i2t)
                extraction_methods.extend(["img2table"] * len(via_i2t))
            else:
                extraction_notes.append("img2table found no tables or failed")
        else:
            extraction_notes.append("no preprocessed images available for extraction")
    
    # Note: TrOCR selection is handled inside extraction when enabled
    traditional_time = time.time() - traditional_start
    metrics_collector.record_traditional_extraction_time(traditional_time)

    # Phase 9: LLM Enhancement (based on routing decision)
    llm_start = time.time()
    llm_used = False
    
    if routing_decision.use_llm and file.content_type == "application/pdf":
        # Check cache first
        cached_result = cache_manager.get_cached_extraction(document_hash, "llm")
        
        if cached_result:
            cached_tables, cached_metrics = cached_result
            extracted.extend(cached_tables)
            extraction_methods.extend(["llm_cached"] * len(cached_tables))
            extraction_notes.append(f"LLM cache hit: {len(cached_tables)} tables")
            llm_used = True
        else:
            try:
                enhancer = get_enhancer()
                img_paths = preprocessing_info.get("preprocessed_images", [])
                
                # Prepare multi-modal input
                page_inputs = enhancer.input_preparer.prepare_document_input(
                    pdf_path, img_paths, "PDF"
                )
                
                # Extract tables with LLM
                llm_tables = await enhancer.extract_tables_with_llm(page_inputs)
                if llm_tables:
                    extracted.extend(llm_tables)
                    extraction_methods.extend(["llm_text"] * len(llm_tables))
                    extraction_notes.append(f"LLM extracted {len(llm_tables)} additional tables")
                    llm_used = True
                    
                    # Cache the result
                    cache_manager.cache_extraction_result(
                        document_hash, "llm", llm_tables, 
                        {"accuracy": 0.9, "confidence": 0.85}, 
                        time.time() - llm_start
                    )
                else:
                    extraction_notes.append("LLM found no additional tables")
                
                # Enhance existing tables with LLM
                if extracted:
                    enhanced_tables = await enhancer.enhance_tables_with_llm(extracted, page_inputs)
                    if enhanced_tables:
                        extracted = enhanced_tables
                        extraction_notes.append("LLM enhanced existing table extractions")
                        
            except Exception as exc:
                logger.error(f"LLM enhancement failed: {exc}")
                extraction_notes.append(f"LLM enhancement failed: {str(exc)}")
                metrics_collector.record_fallback_usage(True)
    elif ENABLE_LLM and not routing_decision.use_llm:
        extraction_notes.append(f"LLM skipped due to routing decision: {routing_decision.routing_strategy}")
    elif ENABLE_LLM:
        extraction_notes.append("LLM enhancement only available for PDF documents")
    
    llm_time = time.time() - llm_start
    metrics_collector.record_llm_extraction_time(llm_time)

    # Phase 10: Result comparison, merging, and validation
    merge_start = time.time()
    
    # Add extraction methods to results
    for i, result in enumerate(extracted):
        if i < len(extraction_methods):
            result["extraction_method"] = extraction_methods[i]
        else:
            result["extraction_method"] = "unknown"
    
    # Merge results using intelligent comparison
    result_merger = get_result_merger()
    merged_results = result_merger.merge_results(extracted)
    
    # Phase 12: annotate table types and cross-page relationships
    merged_results = annotate_types(merged_results)
    merged_results = group_tables_across_pages(merged_results)
    
    merge_time = time.time() - merge_start
    metrics_collector.record_merge_time(merge_time)
    
    # Sort and renumber
    merged_results.sort(key=lambda t: (t.get("source_page") or 0, t.get("table_id") or 0))
    for new_id, t in enumerate(merged_results, start=1):
        t["table_id"] = new_id

    # Phase 10: Validation and quality metrics
    validation_start = time.time()
    batch_validator = get_batch_validator()
    confidence_scorer = get_confidence_scorer()
    
    # Calculate confidence scores
    for result in merged_results:
        method = result.get("extraction_method", "unknown")
        confidence = confidence_scorer.calculate_confidence(result, method)
        result["confidence_score"] = confidence
    
    # Batch validation
    validation_results = batch_validator.validate_batch(merged_results, extraction_methods)
    
    validation_time = time.time() - validation_start
    metrics_collector.record_validation_time(validation_time)
    
    # Record results and quality metrics
    metrics_collector.record_results(merged_results, validation_results)
    
    # Calculate overall quality metrics
    quality_metrics = {}
    if merged_results:
        avg_structure = sum(confidence_scorer._calculate_structure_consistency(
            r.get("headers", []), r.get("rows", [])
        ) for r in merged_results) / len(merged_results)
        
        avg_completeness = sum(confidence_scorer._calculate_data_completeness(
            r.get("headers", []), r.get("rows", [])
        ) for r in merged_results) / len(merged_results)
        
        avg_header_quality = sum(confidence_scorer._calculate_header_quality(
            r.get("headers", [])
        ) for r in merged_results) / len(merged_results)
        
        avg_row_consistency = sum(confidence_scorer._calculate_row_consistency(
            r.get("rows", []), len(r.get("headers", []))
        ) for r in merged_results) / len(merged_results)
        
        quality_metrics = {
            "structure_consistency": avg_structure,
            "data_completeness": avg_completeness,
            "header_quality": avg_header_quality,
            "row_consistency": avg_row_consistency
        }
        
        metrics_collector.record_quality_metrics(quality_metrics)
        
        # Log quality achievement
        overall_accuracy = validation_results.get("average_confidence", 0.0)
        quality_logger.log_accuracy_achievement(operation_id, overall_accuracy)

    # Validate and normalize via Pydantic
    validated_tables = [Table(**t) for t in merged_results if isinstance(t, dict)]
    result_payload = ExtractionResult(
        extracted_tables=validated_tables,
        message=("No tables found" if not validated_tables else None),
    )

    # Record A/B test result
    overall_accuracy = validation_results.get("average_confidence", 0.0)
    processing_time = time.time() - current_metrics.start_time.timestamp()
    success = len(validated_tables) > 0
    
    performance_monitor.record_ab_result(
        test_id, variant, operation_id, document_hash,
        processing_time, overall_accuracy, len(validated_tables),
        quality_metrics, success
    )
    
    # Finish metrics collection and load balancing
    load_balancer.finish_operation()
    metrics_collector.finish_operation(success=True)
    
    response = {
        "message": "File received",
        "filename": saved_meta["filename"],
        "content_type": file.content_type,
        "size_bytes": int(saved_meta["size_bytes"]),
        "saved_path": saved_meta["path"],
        "llamaindex_loaded": loaded_ok,
        "extracted_tables": [t.model_dump() for t in result_payload.extracted_tables],
        "operation_id": operation_id,
        "quality_metrics": {
            "overall_quality": validation_results.get("overall_quality", "unknown"),
            "average_confidence": validation_results.get("average_confidence", 0.0),
            "tables_found": validation_results.get("total_tables", 0),
            "tables_valid": validation_results.get("valid_tables", 0),
            "validation_errors": validation_results.get("errors_count", 0),
            "validation_warnings": validation_results.get("warnings_count", 0)
        },
        "routing_info": {
            "complexity_score": complexity.complexity_score,
            "routing_strategy": routing_decision.routing_strategy,
            "use_llm": routing_decision.use_llm,
            "system_load": system_load,
            "ab_test_variant": variant
        }
    }
    if load_error:
        response["note"] = "Load attempt failed in minimal phase; will handle in later phases"
    response.update(preprocessing_info)
    if extraction_notes:
        response["extraction_notes"] = extraction_notes
    if result_payload.message:
        response["message"] = result_payload.message

    return JSONResponse(content=response)

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown."""
    # Stop system monitoring
    load_balancer = get_load_balancer()
    load_balancer.stop_monitoring()
    
    # Cleanup LLM client
    await cleanup_llm_client()
    
    # Cleanup cache
    cache_manager = get_cache_manager()
    cache_manager.cleanup_cache()