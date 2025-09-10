"""
Result comparison and confidence scoring for table extraction.
Handles comparison between traditional and LLM extraction results.
"""

import json
import hashlib
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from difflib import SequenceMatcher

from config import logger
from models import Table

@dataclass
class ExtractionResult:
    """Represents a single table extraction result with metadata."""
    table_id: int
    source_page: int
    headers: List[str]
    rows: List[List[str]]
    extraction_method: str  # 'pdfplumber', 'camelot', 'img2table', 'llm_text', 'llm_image'
    confidence_score: float
    quality_metrics: Dict[str, Any]
    raw_data: Optional[Dict] = None

@dataclass
class ComparisonResult:
    """Result of comparing two extraction results."""
    similarity_score: float
    is_duplicate: bool
    differences: List[str]
    better_result: Optional[ExtractionResult]
    merge_suggestion: Optional[Dict]

class ConfidenceScorer:
    """Calculates confidence scores for table extraction results."""
    
    def __init__(self):
        self.weights = {
            'structure_consistency': 0.3,
            'data_completeness': 0.25,
            'header_quality': 0.2,
            'row_consistency': 0.15,
            'extraction_method': 0.1
        }
    
    def calculate_confidence(self, result: Dict[str, Any], method: str) -> float:
        """Calculate confidence score for a table extraction result."""
        try:
            headers = result.get("headers", [])
            rows = result.get("rows", [])
            
            # Structure consistency (0-1)
            structure_score = self._calculate_structure_consistency(headers, rows)
            
            # Data completeness (0-1)
            completeness_score = self._calculate_data_completeness(headers, rows)
            
            # Header quality (0-1)
            header_score = self._calculate_header_quality(headers)
            
            # Row consistency (0-1)
            row_score = self._calculate_row_consistency(rows, len(headers))
            
            # Method reliability (0-1)
            method_score = self._get_method_reliability(method)
            
            # Weighted average
            confidence = (
                structure_score * self.weights['structure_consistency'] +
                completeness_score * self.weights['data_completeness'] +
                header_score * self.weights['header_quality'] +
                row_score * self.weights['row_consistency'] +
                method_score * self.weights['extraction_method']
            )
            
            return min(max(confidence, 0.0), 1.0)
            
        except Exception as exc:
            logger.error(f"Error calculating confidence score: {exc}")
            return 0.0
    
    def _calculate_structure_consistency(self, headers: List[str], rows: List[List[str]]) -> float:
        """Calculate how consistent the table structure is."""
        if not headers or not rows:
            return 0.0
        
        header_count = len(headers)
        consistent_rows = 0
        
        for row in rows:
            if len(row) == header_count:
                consistent_rows += 1
        
        return consistent_rows / len(rows) if rows else 0.0
    
    def _calculate_data_completeness(self, headers: List[str], rows: List[List[str]]) -> float:
        """Calculate how complete the data is (non-empty cells)."""
        if not headers or not rows:
            return 0.0
        
        total_cells = len(headers) * len(rows)
        if total_cells == 0:
            return 0.0
        
        non_empty_cells = 0
        for row in rows:
            for cell in row:
                if cell and str(cell).strip():
                    non_empty_cells += 1
        
        return non_empty_cells / total_cells
    
    def _calculate_header_quality(self, headers: List[str]) -> float:
        """Calculate quality of headers."""
        if not headers:
            return 0.0
        
        # Check for empty headers
        empty_headers = sum(1 for h in headers if not h or not str(h).strip())
        if empty_headers > len(headers) / 2:
            return 0.3
        
        # Check for duplicate headers
        unique_headers = set(h.lower().strip() for h in headers if h)
        if len(unique_headers) < len(headers) * 0.8:
            return 0.5
        
        # Check for descriptive headers (not just "Column1", "Column2")
        descriptive_headers = sum(1 for h in headers if h and len(h) > 3 and not h.lower().startswith('column'))
        
        return min(descriptive_headers / len(headers) + 0.5, 1.0)
    
    def _calculate_row_consistency(self, rows: List[List[str]], expected_cols: int) -> float:
        """Calculate consistency of row lengths."""
        if not rows or expected_cols == 0:
            return 0.0
        
        consistent_rows = sum(1 for row in rows if len(row) == expected_cols)
        return consistent_rows / len(rows)
    
    def _get_method_reliability(self, method: str) -> float:
        """Get reliability score for extraction method."""
        method_scores = {
            'llm_text': 0.9,
            'llm_image': 0.85,
            'camelot': 0.8,
            'pdfplumber': 0.75,
            'img2table': 0.7
        }
        return method_scores.get(method, 0.5)

class ResultComparator:
    """Compares and merges table extraction results."""
    
    def __init__(self):
        self.scorer = ConfidenceScorer()
    
    def compare_results(self, result1: Dict, result2: Dict) -> ComparisonResult:
        """Compare two table extraction results."""
        try:
            # Calculate similarity
            similarity = self._calculate_similarity(result1, result2)
            
            # Determine if they're duplicates
            is_duplicate = similarity > 0.8
            
            # Find differences
            differences = self._find_differences(result1, result2)
            
            # Determine better result
            better_result = self._determine_better_result(result1, result2)
            
            # Suggest merge if not duplicates but similar
            merge_suggestion = None
            if 0.3 < similarity < 0.8:
                merge_suggestion = self._suggest_merge(result1, result2)
            
            return ComparisonResult(
                similarity_score=similarity,
                is_duplicate=is_duplicate,
                differences=differences,
                better_result=better_result,
                merge_suggestion=merge_suggestion
            )
            
        except Exception as exc:
            logger.error(f"Error comparing results: {exc}")
            return ComparisonResult(0.0, False, [str(exc)], None, None)
    
    def _calculate_similarity(self, result1: Dict, result2: Dict) -> float:
        """Calculate similarity between two results."""
        # Compare headers
        headers1 = result1.get("headers", [])
        headers2 = result2.get("headers", [])
        header_similarity = self._compare_lists(headers1, headers2)
        
        # Compare rows
        rows1 = result1.get("rows", [])
        rows2 = result2.get("rows", [])
        row_similarity = self._compare_row_sets(rows1, rows2)
        
        # Weighted average
        return header_similarity * 0.4 + row_similarity * 0.6
    
    def _compare_lists(self, list1: List[str], list2: List[str]) -> float:
        """Compare two lists of strings."""
        if not list1 and not list2:
            return 1.0
        if not list1 or not list2:
            return 0.0
        
        # Normalize lists
        norm1 = [str(item).lower().strip() for item in list1]
        norm2 = [str(item).lower().strip() for item in list2]
        
        # Use SequenceMatcher for similarity
        matcher = SequenceMatcher(None, norm1, norm2)
        return matcher.ratio()
    
    def _compare_row_sets(self, rows1: List[List[str]], rows2: List[List[str]]) -> float:
        """Compare sets of rows."""
        if not rows1 and not rows2:
            return 1.0
        if not rows1 or not rows2:
            return 0.0
        
        # Convert rows to comparable format
        set1 = {tuple(str(cell).lower().strip() for cell in row) for row in rows1}
        set2 = {tuple(str(cell).lower().strip() for cell in row) for row in rows2}
        
        # Calculate Jaccard similarity
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0
    
    def _find_differences(self, result1: Dict, result2: Dict) -> List[str]:
        """Find differences between two results."""
        differences = []
        
        headers1 = result1.get("headers", [])
        headers2 = result2.get("headers", [])
        rows1 = result1.get("rows", [])
        rows2 = result2.get("rows", [])
        
        # Header differences
        if len(headers1) != len(headers2):
            differences.append(f"Header count differs: {len(headers1)} vs {len(headers2)}")
        
        # Row count differences
        if len(rows1) != len(rows2):
            differences.append(f"Row count differs: {len(rows1)} vs {len(rows2)}")
        
        # Data differences
        if len(rows1) > 0 and len(rows2) > 0:
            max_rows = min(len(rows1), len(rows2))
            data_differences = 0
            for i in range(max_rows):
                if rows1[i] != rows2[i]:
                    data_differences += 1
            
            if data_differences > 0:
                differences.append(f"Data differs in {data_differences}/{max_rows} rows")
        
        return differences
    
    def _determine_better_result(self, result1: Dict, result2: Dict) -> Optional[ExtractionResult]:
        """Determine which result is better based on quality metrics."""
        method1 = result1.get("extraction_method", "unknown")
        method2 = result2.get("extraction_method", "unknown")
        
        score1 = self.scorer.calculate_confidence(result1, method1)
        score2 = self.scorer.calculate_confidence(result2, method2)
        
        if score1 > score2:
            return self._create_extraction_result(result1, method1, score1)
        elif score2 > score1:
            return self._create_extraction_result(result2, method2, score2)
        else:
            return None  # Tie
    
    def _suggest_merge(self, result1: Dict, result2: Dict) -> Dict:
        """Suggest how to merge two similar results."""
        headers1 = result1.get("headers", [])
        headers2 = result2.get("headers", [])
        rows1 = result1.get("rows", [])
        rows2 = result2.get("rows", [])
        
        # Use longer header list
        merged_headers = headers1 if len(headers1) >= len(headers2) else headers2
        
        # Combine rows, removing duplicates
        all_rows = rows1 + rows2
        unique_rows = []
        seen = set()
        
        for row in all_rows:
            row_key = tuple(str(cell).lower().strip() for cell in row)
            if row_key not in seen:
                seen.add(row_key)
                unique_rows.append(row)
        
        return {
            "headers": merged_headers,
            "rows": unique_rows,
            "merge_reason": "Combined similar results to maximize data completeness"
        }
    
    def _create_extraction_result(self, result: Dict, method: str, confidence: float) -> ExtractionResult:
        """Create an ExtractionResult object."""
        quality_metrics = {
            "structure_consistency": self.scorer._calculate_structure_consistency(
                result.get("headers", []), result.get("rows", [])
            ),
            "data_completeness": self.scorer._calculate_data_completeness(
                result.get("headers", []), result.get("rows", [])
            ),
            "header_quality": self.scorer._calculate_header_quality(result.get("headers", [])),
            "row_consistency": self.scorer._calculate_row_consistency(
                result.get("rows", []), len(result.get("headers", []))
            )
        }
        
        return ExtractionResult(
            table_id=result.get("table_id", 0),
            source_page=result.get("source_page", 0),
            headers=result.get("headers", []),
            rows=result.get("rows", []),
            extraction_method=method,
            confidence_score=confidence,
            quality_metrics=quality_metrics,
            raw_data=result
        )

class ResultMerger:
    """Merges multiple table extraction results intelligently."""
    
    def __init__(self):
        self.comparator = ResultComparator()
        self.scorer = ConfidenceScorer()
    
    def merge_results(self, all_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge multiple extraction results, removing duplicates and combining best data."""
        if not all_results:
            return []
        
        logger.info(f"Merging {len(all_results)} extraction results")
        
        # Group results by page
        results_by_page = {}
        for result in all_results:
            page = result.get("source_page", 0)
            if page not in results_by_page:
                results_by_page[page] = []
            results_by_page[page].append(result)
        
        merged_results = []
        
        for page, page_results in results_by_page.items():
            page_merged = self._merge_page_results(page_results)
            merged_results.extend(page_merged)
        
        # Sort and renumber
        merged_results.sort(key=lambda x: (x.get("source_page", 0), x.get("table_id", 0)))
        for i, result in enumerate(merged_results, 1):
            result["table_id"] = i
        
        logger.info(f"Merged to {len(merged_results)} final results")
        return merged_results
    
    def _merge_page_results(self, page_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge results from a single page."""
        if len(page_results) == 1:
            return page_results
        
        # Calculate confidence scores
        scored_results = []
        for result in page_results:
            method = result.get("extraction_method", "unknown")
            confidence = self.scorer.calculate_confidence(result, method)
            result["confidence_score"] = confidence
            scored_results.append(result)
        
        # Sort by confidence
        scored_results.sort(key=lambda x: x["confidence_score"], reverse=True)
        
        merged = []
        processed = set()
        
        for i, result1 in enumerate(scored_results):
            if i in processed:
                continue
            
            best_result = result1
            to_merge = [result1]
            
            # Find similar results to merge
            for j, result2 in enumerate(scored_results[i+1:], i+1):
                if j in processed:
                    continue
                
                comparison = self.comparator.compare_results(result1, result2)
                
                if comparison.is_duplicate:
                    # Keep the better one
                    if comparison.better_result:
                        best_result = comparison.better_result.raw_data
                    processed.add(j)
                elif comparison.merge_suggestion and comparison.similarity_score > 0.3:
                    # Merge similar results
                    to_merge.append(result2)
                    processed.add(j)
            
            # Apply merge if multiple results
            if len(to_merge) > 1:
                merged_result = self._apply_merge(to_merge)
                merged.append(merged_result)
            else:
                merged.append(best_result)
            
            processed.add(i)
        
        return merged
    
    def _apply_merge(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Apply merge strategy to multiple results."""
        # Use the highest confidence result as base
        base_result = max(results, key=lambda x: x.get("confidence_score", 0))
        
        # Collect all unique rows
        all_rows = []
        seen_rows = set()
        
        for result in results:
            for row in result.get("rows", []):
                row_key = tuple(str(cell).lower().strip() for cell in row)
                if row_key not in seen_rows:
                    seen_rows.add(row_key)
                    all_rows.append(row)
        
        # Use the most complete headers
        best_headers = max(results, key=lambda x: len(x.get("headers", [])))["headers"]
        
        merged = {
            "table_id": base_result.get("table_id", 0),
            "source_page": base_result.get("source_page", 0),
            "headers": best_headers,
            "rows": all_rows,
            "extraction_method": "merged",
            "confidence_score": max(r.get("confidence_score", 0) for r in results),
            "merge_info": {
                "merged_methods": [r.get("extraction_method", "unknown") for r in results],
                "original_count": len(results)
            }
        }
        
        return merged

# Global instances
_confidence_scorer = ConfidenceScorer()
_result_comparator = ResultComparator()
_result_merger = ResultMerger()

def get_confidence_scorer() -> ConfidenceScorer:
    """Get global confidence scorer instance."""
    return _confidence_scorer

def get_result_comparator() -> ResultComparator:
    """Get global result comparator instance."""
    return _result_comparator

def get_result_merger() -> ResultMerger:
    """Get global result merger instance."""
    return _result_merger

