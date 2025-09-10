"""
Extraction quality metrics and logging for table extraction pipeline.
"""

import time
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib

from config import logger

@dataclass
class ExtractionMetrics:
    """Metrics for a single extraction operation."""
    operation_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    
    # Input metrics
    file_type: str = ""
    file_size_bytes: int = 0
    page_count: int = 0
    
    # Processing metrics
    preprocessing_time: float = 0.0
    traditional_extraction_time: float = 0.0
    llm_extraction_time: float = 0.0
    validation_time: float = 0.0
    merge_time: float = 0.0
    
    # Results metrics
    tables_found: int = 0
    tables_valid: int = 0
    tables_invalid: int = 0
    average_confidence: float = 0.0
    
    # Method breakdown
    pdfplumber_tables: int = 0
    camelot_tables: int = 0
    img2table_tables: int = 0
    llm_tables: int = 0
    merged_tables: int = 0
    
    # Quality metrics
    structure_consistency: float = 0.0
    data_completeness: float = 0.0
    header_quality: float = 0.0
    row_consistency: float = 0.0
    
    # Error metrics
    errors_count: int = 0
    warnings_count: int = 0
    fallback_used: bool = False
    
    # Performance metrics
    memory_usage_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    
    def finish(self):
        """Mark the operation as finished and calculate duration."""
        self.end_time = datetime.now()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return asdict(self)

class MetricsCollector:
    """Collects and manages extraction metrics."""
    
    def __init__(self):
        self.current_operation: Optional[ExtractionMetrics] = None
        self.operation_history: List[ExtractionMetrics] = []
        self.performance_stats = {
            "total_operations": 0,
            "successful_operations": 0,
            "failed_operations": 0,
            "average_duration": 0.0,
            "average_confidence": 0.0,
            "average_tables_per_document": 0.0
        }
    
    def start_operation(self, operation_id: str, file_type: str, file_size: int) -> ExtractionMetrics:
        """Start tracking a new extraction operation."""
        self.current_operation = ExtractionMetrics(
            operation_id=operation_id,
            start_time=datetime.now(),
            file_type=file_type,
            file_size_bytes=file_size
        )
        logger.info(f"Started extraction operation {operation_id}")
        return self.current_operation
    
    def update_page_count(self, page_count: int):
        """Update page count for current operation."""
        if self.current_operation:
            self.current_operation.page_count = page_count
    
    def record_preprocessing_time(self, duration: float):
        """Record preprocessing duration."""
        if self.current_operation:
            self.current_operation.preprocessing_time = duration
    
    def record_traditional_extraction_time(self, duration: float):
        """Record traditional extraction duration."""
        if self.current_operation:
            self.current_operation.traditional_extraction_time = duration
    
    def record_llm_extraction_time(self, duration: float):
        """Record LLM extraction duration."""
        if self.current_operation:
            self.current_operation.llm_extraction_time = duration
    
    def record_validation_time(self, duration: float):
        """Record validation duration."""
        if self.current_operation:
            self.current_operation.validation_time = duration
    
    def record_merge_time(self, duration: float):
        """Record merge duration."""
        if self.current_operation:
            self.current_operation.merge_time = duration
    
    def record_results(self, results: List[Dict[str, Any]], validation_results: Dict[str, Any]):
        """Record extraction results and validation metrics."""
        if not self.current_operation:
            return
        
        self.current_operation.tables_found = len(results)
        self.current_operation.tables_valid = validation_results.get("valid_tables", 0)
        self.current_operation.tables_invalid = validation_results.get("invalid_tables", 0)
        self.current_operation.average_confidence = validation_results.get("average_confidence", 0.0)
        self.current_operation.errors_count = validation_results.get("errors_count", 0)
        self.current_operation.warnings_count = validation_results.get("warnings_count", 0)
        
        # Method breakdown
        for result in results:
            method = result.get("extraction_method", "unknown")
            if method == "pdfplumber":
                self.current_operation.pdfplumber_tables += 1
            elif method == "camelot":
                self.current_operation.camelot_tables += 1
            elif method == "img2table":
                self.current_operation.img2table_tables += 1
            elif method.startswith("llm"):
                self.current_operation.llm_tables += 1
            elif method == "merged":
                self.current_operation.merged_tables += 1
    
    def record_quality_metrics(self, quality_metrics: Dict[str, float]):
        """Record quality metrics."""
        if not self.current_operation:
            return
        
        self.current_operation.structure_consistency = quality_metrics.get("structure_consistency", 0.0)
        self.current_operation.data_completeness = quality_metrics.get("data_completeness", 0.0)
        self.current_operation.header_quality = quality_metrics.get("header_quality", 0.0)
        self.current_operation.row_consistency = quality_metrics.get("row_consistency", 0.0)
    
    def record_fallback_usage(self, used: bool):
        """Record if fallback was used."""
        if self.current_operation:
            self.current_operation.fallback_used = used
    
    def finish_operation(self, success: bool = True):
        """Finish the current operation and update statistics."""
        if not self.current_operation:
            return
        
        self.current_operation.finish()
        
        # Log operation completion
        logger.info(f"Completed extraction operation {self.current_operation.operation_id} "
                   f"in {self.current_operation.duration_seconds:.2f}s "
                   f"({self.current_operation.tables_found} tables, "
                   f"confidence: {self.current_operation.average_confidence:.2f})")
        
        # Add to history
        self.operation_history.append(self.current_operation)
        
        # Update performance stats
        self._update_performance_stats(success)
        
        # Log detailed metrics
        self._log_detailed_metrics()
        
        self.current_operation = None
    
    def _update_performance_stats(self, success: bool):
        """Update overall performance statistics."""
        self.performance_stats["total_operations"] += 1
        
        if success:
            self.performance_stats["successful_operations"] += 1
        else:
            self.performance_stats["failed_operations"] += 1
        
        # Calculate averages
        if self.operation_history:
            total_duration = sum(op.duration_seconds for op in self.operation_history if op.duration_seconds)
            total_confidence = sum(op.average_confidence for op in self.operation_history)
            total_tables = sum(op.tables_found for op in self.operation_history)
            
            self.performance_stats["average_duration"] = total_duration / len(self.operation_history)
            self.performance_stats["average_confidence"] = total_confidence / len(self.operation_history)
            self.performance_stats["average_tables_per_document"] = total_tables / len(self.operation_history)
    
    def _log_detailed_metrics(self):
        """Log detailed metrics for the completed operation."""
        if not self.operation_history:
            return
        
        latest = self.operation_history[-1]
        
        # Performance breakdown
        logger.info(f"Performance breakdown for {latest.operation_id}:")
        logger.info(f"  Preprocessing: {latest.preprocessing_time:.2f}s")
        logger.info(f"  Traditional extraction: {latest.traditional_extraction_time:.2f}s")
        logger.info(f"  LLM extraction: {latest.llm_extraction_time:.2f}s")
        logger.info(f"  Validation: {latest.validation_time:.2f}s")
        logger.info(f"  Merge: {latest.merge_time:.2f}s")
        
        # Method breakdown
        logger.info(f"Method breakdown:")
        logger.info(f"  pdfplumber: {latest.pdfplumber_tables} tables")
        logger.info(f"  camelot: {latest.camelot_tables} tables")
        logger.info(f"  img2table: {latest.img2table_tables} tables")
        logger.info(f"  LLM: {latest.llm_tables} tables")
        logger.info(f"  Merged: {latest.merged_tables} tables")
        
        # Quality metrics
        logger.info(f"Quality metrics:")
        logger.info(f"  Structure consistency: {latest.structure_consistency:.2f}")
        logger.info(f"  Data completeness: {latest.data_completeness:.2f}")
        logger.info(f"  Header quality: {latest.header_quality:.2f}")
        logger.info(f"  Row consistency: {latest.row_consistency:.2f}")
        
        # Issues
        if latest.errors_count > 0:
            logger.warning(f"Found {latest.errors_count} validation errors")
        if latest.warnings_count > 0:
            logger.info(f"Found {latest.warnings_count} validation warnings")
        if latest.fallback_used:
            logger.info("Fallback mechanisms were used")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get overall performance summary."""
        return {
            "performance_stats": self.performance_stats,
            "recent_operations": len(self.operation_history[-10:]) if self.operation_history else 0,
            "current_operation": self.current_operation.to_dict() if self.current_operation else None
        }
    
    def export_metrics(self, file_path: str):
        """Export metrics to JSON file."""
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "performance_stats": self.performance_stats,
            "operation_history": [op.to_dict() for op in self.operation_history]
        }
        
        with open(file_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logger.info(f"Exported metrics to {file_path}")

class QualityLogger:
    """Specialized logger for quality metrics and issues."""
    
    def __init__(self):
        self.quality_logger = logging.getLogger("quality_metrics")
        self.quality_logger.setLevel(logging.INFO)
        
        # Create file handler for quality logs
        handler = logging.FileHandler("quality_metrics.log")
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        self.quality_logger.addHandler(handler)
    
    def log_extraction_quality(self, operation_id: str, metrics: ExtractionMetrics):
        """Log extraction quality metrics."""
        self.quality_logger.info(f"Quality metrics for {operation_id}: {metrics.to_dict()}")
    
    def log_validation_issues(self, operation_id: str, issues: List[str]):
        """Log validation issues."""
        for issue in issues:
            self.quality_logger.warning(f"Validation issue in {operation_id}: {issue}")
    
    def log_performance_issue(self, operation_id: str, issue: str):
        """Log performance issues."""
        self.quality_logger.warning(f"Performance issue in {operation_id}: {issue}")
    
    def log_accuracy_achievement(self, operation_id: str, accuracy: float, target: float = 0.99):
        """Log accuracy achievements."""
        if accuracy >= target:
            self.quality_logger.info(f"Target accuracy achieved in {operation_id}: {accuracy:.3f} >= {target}")
        else:
            self.quality_logger.warning(f"Target accuracy not met in {operation_id}: {accuracy:.3f} < {target}")

# Global instances
_metrics_collector = MetricsCollector()
_quality_logger = QualityLogger()

def get_metrics_collector() -> MetricsCollector:
    """Get global metrics collector instance."""
    return _metrics_collector

def get_quality_logger() -> QualityLogger:
    """Get global quality logger instance."""
    return _quality_logger

def generate_operation_id(file_path: str, file_size: int) -> str:
    """Generate a unique operation ID."""
    content = f"{file_path}_{file_size}_{datetime.now().isoformat()}"
    return hashlib.md5(content.encode()).hexdigest()[:12]

