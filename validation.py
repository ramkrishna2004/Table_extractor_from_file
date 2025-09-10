"""
LLM result validation against Pydantic schema and quality metrics.
"""

import json
from typing import Dict, List, Optional, Any, Tuple
from pydantic import BaseModel, ValidationError
import logging

from config import logger
from models import Table, ExtractionResult
from result_comparison import get_confidence_scorer, ExtractionResult as ComparisonExtractionResult

class ValidationError(BaseModel):
    """Represents a validation error."""
    field: str
    message: str
    severity: str  # 'error', 'warning', 'info'

class QualityMetrics(BaseModel):
    """Quality metrics for table extraction."""
    confidence_score: float
    structure_consistency: float
    data_completeness: float
    header_quality: float
    row_consistency: float
    extraction_method: str
    validation_errors: List[ValidationError]
    warnings: List[str]

class TableValidator:
    """Validates table extraction results against schema and quality standards."""
    
    def __init__(self):
        self.scorer = get_confidence_scorer()
        self.min_confidence_threshold = 0.3
        self.min_structure_consistency = 0.5
        self.min_data_completeness = 0.2
    
    def validate_table(self, table_data: Dict[str, Any], method: str = "unknown") -> Tuple[bool, QualityMetrics, List[str]]:
        """Validate a single table extraction result."""
        try:
            # Pydantic validation
            validation_errors = []
            warnings = []
            
            try:
                table = Table(**table_data)
            except ValidationError as e:
                validation_errors.append(ValidationError(
                    field="schema",
                    message=f"Schema validation failed: {str(e)}",
                    severity="error"
                ))
                return False, None, [f"Schema validation failed: {str(e)}"]
            
            # Quality metrics calculation
            confidence_score = self.scorer.calculate_confidence(table_data, method)
            
            quality_metrics = QualityMetrics(
                confidence_score=confidence_score,
                structure_consistency=self.scorer._calculate_structure_consistency(
                    table_data.get("headers", []), table_data.get("rows", [])
                ),
                data_completeness=self.scorer._calculate_data_completeness(
                    table_data.get("headers", []), table_data.get("rows", [])
                ),
                header_quality=self.scorer._calculate_header_quality(
                    table_data.get("headers", [])
                ),
                row_consistency=self.scorer._calculate_row_consistency(
                    table_data.get("rows", []), len(table_data.get("headers", []))
                ),
                extraction_method=method,
                validation_errors=validation_errors,
                warnings=warnings
            )
            
            # Additional validation checks
            self._validate_table_structure(table_data, quality_metrics)
            self._validate_data_quality(table_data, quality_metrics)
            self._validate_business_rules(table_data, quality_metrics)
            
            # Overall validation result
            is_valid = (
                confidence_score >= self.min_confidence_threshold and
                quality_metrics.structure_consistency >= self.min_structure_consistency and
                quality_metrics.data_completeness >= self.min_data_completeness and
                len(quality_metrics.validation_errors) == 0
            )
            
            return is_valid, quality_metrics, warnings
            
        except Exception as exc:
            logger.error(f"Error validating table: {exc}")
            return False, None, [f"Validation error: {str(exc)}"]
    
    def _validate_table_structure(self, table_data: Dict[str, Any], metrics: QualityMetrics):
        """Validate table structure."""
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])
        
        # Check for empty table
        if not headers and not rows:
            metrics.validation_errors.append(ValidationError(
                field="structure",
                message="Table is completely empty",
                severity="error"
            ))
        
        # Check for headers without rows
        if headers and not rows:
            metrics.warnings.append("Table has headers but no data rows")
        
        # Check for rows without headers
        if rows and not headers:
            metrics.validation_errors.append(ValidationError(
                field="structure",
                message="Table has data rows but no headers",
                severity="warning"
            ))
        
        # Check for inconsistent column counts
        if headers and rows:
            header_count = len(headers)
            inconsistent_rows = 0
            for i, row in enumerate(rows):
                if len(row) != header_count:
                    inconsistent_rows += 1
                    if inconsistent_rows <= 3:  # Only report first few
                        metrics.warnings.append(f"Row {i+1} has {len(row)} columns, expected {header_count}")
            
            if inconsistent_rows > len(rows) * 0.5:
                metrics.validation_errors.append(ValidationError(
                    field="structure",
                    message=f"More than 50% of rows have inconsistent column counts",
                    severity="error"
                ))
    
    def _validate_data_quality(self, table_data: Dict[str, Any], metrics: QualityMetrics):
        """Validate data quality."""
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])
        
        # Check for empty headers
        empty_headers = [i for i, h in enumerate(headers) if not h or not str(h).strip()]
        if empty_headers:
            metrics.warnings.append(f"Empty headers found at positions: {empty_headers}")
        
        # Check for duplicate headers
        header_counts = {}
        for header in headers:
            if header:
                normalized = str(header).lower().strip()
                header_counts[normalized] = header_counts.get(normalized, 0) + 1
        
        duplicates = [h for h, count in header_counts.items() if count > 1]
        if duplicates:
            metrics.warnings.append(f"Duplicate headers found: {duplicates}")
        
        # Check for completely empty rows
        empty_rows = 0
        for i, row in enumerate(rows):
            if not any(cell and str(cell).strip() for cell in row):
                empty_rows += 1
        
        if empty_rows > 0:
            metrics.warnings.append(f"Found {empty_rows} completely empty rows")
        
        # Check for rows with mostly empty cells
        mostly_empty_rows = 0
        for row in rows:
            non_empty_cells = sum(1 for cell in row if cell and str(cell).strip())
            if len(row) > 0 and non_empty_cells / len(row) < 0.3:
                mostly_empty_rows += 1
        
        if mostly_empty_rows > len(rows) * 0.3:
            metrics.warnings.append(f"Found {mostly_empty_rows} rows with mostly empty cells")
    
    def _validate_business_rules(self, table_data: Dict[str, Any], metrics: QualityMetrics):
        """Validate business rules and common patterns."""
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])
        
        # Check for potential numeric columns
        numeric_headers = []
        for i, header in enumerate(headers):
            if header and any(keyword in str(header).lower() for keyword in 
                            ['price', 'amount', 'cost', 'value', 'total', 'sum', 'count', 'number']):
                numeric_headers.append(i)
        
        # Validate numeric columns
        for col_idx in numeric_headers:
            non_numeric_count = 0
            for row in rows:
                if col_idx < len(row):
                    cell_value = str(row[col_idx]).strip()
                    if cell_value and not self._is_numeric(cell_value):
                        non_numeric_count += 1
            
            if non_numeric_count > len(rows) * 0.2:
                metrics.warnings.append(f"Column '{headers[col_idx]}' appears to be numeric but has {non_numeric_count} non-numeric values")
        
        # Check for potential date columns
        date_headers = []
        for i, header in enumerate(headers):
            if header and any(keyword in str(header).lower() for keyword in 
                            ['date', 'time', 'created', 'updated', 'modified']):
                date_headers.append(i)
        
        # Validate date columns
        for col_idx in date_headers:
            invalid_date_count = 0
            for row in rows:
                if col_idx < len(row):
                    cell_value = str(row[col_idx]).strip()
                    if cell_value and not self._is_valid_date(cell_value):
                        invalid_date_count += 1
            
            if invalid_date_count > len(rows) * 0.3:
                metrics.warnings.append(f"Column '{headers[col_idx]}' appears to be a date but has {invalid_date_count} invalid date values")
    
    def _is_numeric(self, value: str) -> bool:
        """Check if a string represents a numeric value."""
        try:
            # Remove common currency symbols and commas
            cleaned = value.replace('$', '').replace(',', '').replace('€', '').replace('£', '').strip()
            float(cleaned)
            return True
        except (ValueError, TypeError):
            return False
    
    def _is_valid_date(self, value: str) -> bool:
        """Check if a string represents a valid date."""
        import re
        # Common date patterns
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
            r'\d{1,2}/\d{1,2}/\d{2,4}',  # M/D/YY or MM/DD/YYYY
        ]
        
        for pattern in date_patterns:
            if re.match(pattern, value.strip()):
                return True
        
        return False

class BatchValidator:
    """Validates multiple table extraction results in batch."""
    
    def __init__(self):
        self.validator = TableValidator()
    
    def validate_batch(self, tables: List[Dict[str, Any]], methods: List[str] = None) -> Dict[str, Any]:
        """Validate a batch of table extraction results."""
        if methods is None:
            methods = ["unknown"] * len(tables)
        
        validation_results = {
            "total_tables": len(tables),
            "valid_tables": 0,
            "invalid_tables": 0,
            "warnings_count": 0,
            "errors_count": 0,
            "average_confidence": 0.0,
            "table_details": [],
            "overall_quality": "unknown"
        }
        
        total_confidence = 0.0
        valid_count = 0
        
        for i, (table_data, method) in enumerate(zip(tables, methods)):
            is_valid, metrics, warnings = self.validator.validate_table(table_data, method)
            
            table_detail = {
                "table_id": table_data.get("table_id", i + 1),
                "source_page": table_data.get("source_page", 0),
                "is_valid": is_valid,
                "confidence_score": metrics.confidence_score if metrics else 0.0,
                "validation_errors": len(metrics.validation_errors) if metrics else 0,
                "warnings": len(metrics.warnings) if metrics else 0,
                "extraction_method": method
            }
            
            validation_results["table_details"].append(table_detail)
            
            if is_valid:
                valid_count += 1
                total_confidence += metrics.confidence_score
            
            validation_results["warnings_count"] += len(metrics.warnings) if metrics else 0
            validation_results["errors_count"] += len(metrics.validation_errors) if metrics else 0
        
        validation_results["valid_tables"] = valid_count
        validation_results["invalid_tables"] = len(tables) - valid_count
        validation_results["average_confidence"] = total_confidence / valid_count if valid_count > 0 else 0.0
        
        # Determine overall quality
        if validation_results["average_confidence"] >= 0.8 and validation_results["errors_count"] == 0:
            validation_results["overall_quality"] = "excellent"
        elif validation_results["average_confidence"] >= 0.6 and validation_results["errors_count"] <= 2:
            validation_results["overall_quality"] = "good"
        elif validation_results["average_confidence"] >= 0.4:
            validation_results["overall_quality"] = "fair"
        else:
            validation_results["overall_quality"] = "poor"
        
        return validation_results

# Global instances
_table_validator = TableValidator()
_batch_validator = BatchValidator()

def get_table_validator() -> TableValidator:
    """Get global table validator instance."""
    return _table_validator

def get_batch_validator() -> BatchValidator:
    """Get global batch validator instance."""
    return _batch_validator

