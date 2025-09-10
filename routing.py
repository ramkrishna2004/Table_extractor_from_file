"""
Smart routing and optimization for table extraction.
Handles document complexity detection and routing decisions.
"""

import hashlib
import json
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pdfplumber

from config import logger, ENABLE_LLM, LLM_FALLBACK_ENABLED

@dataclass
class DocumentComplexity:
    """Represents document complexity analysis."""
    complexity_score: float  # 0.0 (simple) to 1.0 (complex)
    table_count_estimate: int
    layout_complexity: float
    image_quality_score: float
    text_density: float
    has_tables: bool
    routing_recommendation: str  # 'simple', 'complex', 'hybrid'
    confidence: float

@dataclass
class RoutingDecision:
    """Represents a routing decision for document processing."""
    use_llm: bool
    use_traditional: bool
    use_trocr: bool
    routing_strategy: str  # 'traditional_only', 'llm_only', 'hybrid', 'fallback'
    complexity_score: float
    reasoning: List[str]
    estimated_processing_time: float
    confidence: float

class DocumentAnalyzer:
    """Analyzes document complexity for routing decisions."""
    
    def __init__(self):
        self.complexity_weights = {
            'table_count': 0.3,
            'layout_complexity': 0.25,
            'image_quality': 0.2,
            'text_density': 0.15,
            'document_size': 0.1
        }
    
    def analyze_document(self, file_path: Path, file_type: str, file_size: int) -> DocumentComplexity:
        """Analyze document complexity for routing decisions."""
        try:
            logger.info(f"Analyzing document complexity for {file_path.name}")
            
            # Initialize complexity metrics
            table_count = 0
            layout_complexity = 0.0
            image_quality_score = 0.0
            text_density = 0.0
            
            if file_type == "application/pdf":
                table_count, layout_complexity, text_density = self._analyze_pdf(file_path)
            elif file_type in ["image/png", "image/jpeg"]:
                image_quality_score = self._analyze_image_quality(file_path)
                table_count = self._estimate_tables_from_image(file_path)
                layout_complexity = 0.5  # Default for images
            
            # Calculate overall complexity score
            complexity_score = self._calculate_complexity_score(
                table_count, layout_complexity, image_quality_score, text_density, file_size
            )
            
            # Determine routing recommendation
            routing_recommendation = self._get_routing_recommendation(complexity_score)
            
            # Calculate confidence
            confidence = self._calculate_confidence(
                table_count, layout_complexity, image_quality_score, text_density
            )
            
            return DocumentComplexity(
                complexity_score=complexity_score,
                table_count_estimate=table_count,
                layout_complexity=layout_complexity,
                image_quality_score=image_quality_score,
                text_density=text_density,
                has_tables=table_count > 0,
                routing_recommendation=routing_recommendation,
                confidence=confidence
            )
            
        except Exception as exc:
            logger.error(f"Error analyzing document {file_path}: {exc}")
            # Return default complexity for error cases
            return DocumentComplexity(
                complexity_score=0.5,
                table_count_estimate=1,
                layout_complexity=0.5,
                image_quality_score=0.5,
                text_density=0.5,
                has_tables=True,
                routing_recommendation='hybrid',
                confidence=0.3
            )
    
    def _analyze_pdf(self, pdf_path: Path) -> Tuple[int, float, float]:
        """Analyze PDF document for complexity metrics."""
        table_count = 0
        layout_complexity = 0.0
        text_density = 0.0
        
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                total_pages = len(pdf.pages)
                total_text_length = 0
                total_chars = 0
                
                for page_num, page in enumerate(pdf.pages, 1):
                    # Count tables using pdfplumber
                    tables = page.extract_tables()
                    if tables:
                        table_count += len(tables)
                    
                    # Analyze text density
                    text = page.extract_text() or ""
                    total_text_length += len(text)
                    
                    # Analyze layout complexity
                    chars = page.chars
                    if chars:
                        total_chars += len(chars)
                        
                        # Calculate layout complexity based on character positioning
                        if len(chars) > 10:
                            x_positions = [char['x0'] for char in chars]
                            y_positions = [char['top'] for char in chars]
                            
                            # Measure text spread and alignment
                            x_variance = np.var(x_positions) if len(x_positions) > 1 else 0
                            y_variance = np.var(y_positions) if len(y_positions) > 1 else 0
                            
                            # Higher variance indicates more complex layout
                            page_layout_complexity = min((x_variance + y_variance) / 10000, 1.0)
                            layout_complexity += page_layout_complexity
                
                # Calculate averages
                if total_pages > 0:
                    layout_complexity /= total_pages
                    text_density = total_text_length / (total_pages * 1000)  # Normalize
                
                # Estimate additional tables that might be missed
                estimated_missed_tables = max(0, int(total_pages * 0.3) - table_count)
                table_count += estimated_missed_tables
                
        except Exception as exc:
            logger.warning(f"Error analyzing PDF {pdf_path}: {exc}")
            # Default estimates
            table_count = 2
            layout_complexity = 0.5
            text_density = 0.5
        
        return table_count, layout_complexity, text_density
    
    def _analyze_image_quality(self, image_path: Path) -> float:
        """Analyze image quality for complexity assessment."""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return 0.5
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Calculate image quality metrics
            # 1. Sharpness (Laplacian variance)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 2. Contrast (standard deviation)
            contrast = np.std(gray)
            
            # 3. Brightness (mean)
            brightness = np.mean(gray)
            
            # 4. Noise level (high frequency content)
            noise_level = self._estimate_noise_level(gray)
            
            # Combine metrics (higher is better quality)
            quality_score = (
                min(sharpness / 1000, 1.0) * 0.3 +
                min(contrast / 100, 1.0) * 0.3 +
                (1.0 - abs(brightness - 128) / 128) * 0.2 +
                (1.0 - noise_level) * 0.2
            )
            
            return min(max(quality_score, 0.0), 1.0)
            
        except Exception as exc:
            logger.warning(f"Error analyzing image quality {image_path}: {exc}")
            return 0.5
    
    def _estimate_noise_level(self, gray_image: np.ndarray) -> float:
        """Estimate noise level in grayscale image."""
        try:
            # Use high-pass filter to detect noise
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            filtered = cv2.filter2D(gray_image, -1, kernel)
            noise_level = np.std(filtered) / 255.0
            return min(noise_level, 1.0)
        except:
            return 0.5
    
    def _estimate_tables_from_image(self, image_path: Path) -> int:
        """Estimate number of tables in an image."""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return 1
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect horizontal and vertical lines
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
            
            # Detect lines
            horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
            vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
            
            # Count line intersections (rough table estimate)
            intersections = cv2.bitwise_and(horizontal_lines, vertical_lines)
            table_count = max(1, int(np.sum(intersections > 0) / 1000))
            
            return min(table_count, 5)  # Cap at 5 tables per image
            
        except Exception as exc:
            logger.warning(f"Error estimating tables from image {image_path}: {exc}")
            return 1
    
    def _calculate_complexity_score(
        self, 
        table_count: int, 
        layout_complexity: float, 
        image_quality: float, 
        text_density: float, 
        file_size: int
    ) -> float:
        """Calculate overall complexity score."""
        # Normalize table count (0-1 scale)
        table_score = min(table_count / 5.0, 1.0)
        
        # Normalize file size (0-1 scale)
        size_score = min(file_size / (50 * 1024 * 1024), 1.0)  # 50MB max
        
        # Calculate weighted complexity score
        complexity = (
            table_score * self.complexity_weights['table_count'] +
            layout_complexity * self.complexity_weights['layout_complexity'] +
            (1.0 - image_quality) * self.complexity_weights['image_quality'] +  # Lower quality = higher complexity
            text_density * self.complexity_weights['text_density'] +
            size_score * self.complexity_weights['document_size']
        )
        
        return min(max(complexity, 0.0), 1.0)
    
    def _get_routing_recommendation(self, complexity_score: float) -> str:
        """Get routing recommendation based on complexity score."""
        if complexity_score < 0.3:
            return 'simple'
        elif complexity_score < 0.7:
            return 'hybrid'
        else:
            return 'complex'
    
    def _calculate_confidence(
        self, 
        table_count: int, 
        layout_complexity: float, 
        image_quality: float, 
        text_density: float
    ) -> float:
        """Calculate confidence in the analysis."""
        # Higher confidence when we have clear indicators
        confidence_factors = []
        
        if table_count > 0:
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.6)
        
        if layout_complexity > 0.1:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        if image_quality > 0.3:
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.6)
        
        if text_density > 0.1:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        return sum(confidence_factors) / len(confidence_factors)

class SmartRouter:
    """Makes intelligent routing decisions for document processing."""
    
    def __init__(self):
        self.analyzer = DocumentAnalyzer()
        self.routing_history = []
        self.performance_cache = {}
    
    def make_routing_decision(
        self, 
        file_path: Path, 
        file_type: str, 
        file_size: int,
        system_load: float = 0.0,
        llm_available: bool = True
    ) -> RoutingDecision:
        """Make intelligent routing decision for document processing."""
        try:
            # Analyze document complexity
            complexity = self.analyzer.analyze_document(file_path, file_type, file_size)
            
            # Make routing decision
            decision = self._decide_routing_strategy(
                complexity, system_load, llm_available
            )
            
            # Log decision
            self._log_routing_decision(complexity, decision)
            
            return decision
            
        except Exception as exc:
            logger.error(f"Error making routing decision: {exc}")
            # Fallback decision
            return RoutingDecision(
                use_llm=False,
                use_traditional=True,
                routing_strategy='fallback',
                complexity_score=0.5,
                reasoning=[f"Error in routing: {str(exc)}"],
                estimated_processing_time=30.0,
                confidence=0.3
            )
    
    def _decide_routing_strategy(
        self, 
        complexity: DocumentComplexity, 
        system_load: float, 
        llm_available: bool
    ) -> RoutingDecision:
        """Decide on routing strategy based on complexity and system state."""
        reasoning = []
        use_llm = False
        use_traditional = True
        use_trocr = False
        strategy = 'traditional_only'
        estimated_time = 15.0
        
        # Check if LLM is available and enabled
        if not ENABLE_LLM or not llm_available:
            reasoning.append("LLM not available or disabled")
            strategy = 'traditional_only'
            estimated_time = 20.0
        else:
            # Make routing decision based on complexity
            if complexity.routing_recommendation == 'simple':
                # Simple documents: use traditional methods only
                reasoning.append(f"Simple document (complexity: {complexity.complexity_score:.2f})")
                reasoning.append("Traditional methods sufficient")
                strategy = 'traditional_only'
                estimated_time = 10.0
                
            elif complexity.routing_recommendation == 'complex':
                # Complex documents: use LLM primarily
                reasoning.append(f"Complex document (complexity: {complexity.complexity_score:.2f})")
                reasoning.append("LLM processing recommended")
                use_llm = True
                strategy = 'llm_primary'
                estimated_time = 40.0
                
            else:  # hybrid
                # Medium complexity: use hybrid approach
                reasoning.append(f"Medium complexity document (complexity: {complexity.complexity_score:.2f})")
                reasoning.append("Hybrid approach recommended")
                use_llm = True
                strategy = 'hybrid'
                estimated_time = 30.0
        
        # Decide TrOCR usage based on complexity/image quality
        # Enable TrOCR on hybrid/complex or low image quality (more robust OCR needed)
        if complexity.routing_recommendation in ('hybrid', 'complex') or complexity.image_quality_score < 0.4:
            use_trocr = True

        # Adjust for system load
        if system_load > 0.8:
            reasoning.append(f"High system load ({system_load:.2f}), reducing LLM usage")
            if use_llm and complexity.complexity_score < 0.6:
                use_llm = False
                strategy = 'traditional_only'
                estimated_time = 20.0
        
        # Adjust for fallback scenarios
        if LLM_FALLBACK_ENABLED and use_llm:
            reasoning.append("LLM fallback enabled")
            strategy = 'hybrid'  # Always have fallback
        
        # Calculate confidence
        confidence = complexity.confidence
        if system_load > 0.7:
            confidence *= 0.8  # Reduce confidence under high load
        
        return RoutingDecision(
            use_llm=use_llm,
            use_traditional=use_traditional,
            use_trocr=use_trocr,
            routing_strategy=strategy,
            complexity_score=complexity.complexity_score,
            reasoning=reasoning,
            estimated_processing_time=estimated_time,
            confidence=confidence
        )
    
    def _log_routing_decision(self, complexity: DocumentComplexity, decision: RoutingDecision):
        """Log routing decision for analysis."""
        log_entry = {
            'timestamp': time.time(),
            'complexity_score': complexity.complexity_score,
            'table_count': complexity.table_count_estimate,
            'routing_strategy': decision.routing_strategy,
            'use_llm': decision.use_llm,
            'estimated_time': decision.estimated_processing_time,
            'confidence': decision.confidence
        }
        
        self.routing_history.append(log_entry)
        
        # Keep only recent history (last 100 decisions)
        if len(self.routing_history) > 100:
            self.routing_history = self.routing_history[-100:]
        
        logger.info(f"Routing decision: {decision.routing_strategy} "
                   f"(complexity: {complexity.complexity_score:.2f}, "
                   f"LLM: {decision.use_llm}, "
                   f"time: {decision.estimated_processing_time:.1f}s)")
    
    def get_routing_statistics(self) -> Dict[str, Any]:
        """Get routing statistics for monitoring."""
        if not self.routing_history:
            return {"message": "No routing history available"}
        
        recent_decisions = self.routing_history[-20:]  # Last 20 decisions
        
        strategies = [d['routing_strategy'] for d in recent_decisions]
        llm_usage = [d['use_llm'] for d in recent_decisions]
        avg_complexity = sum(d['complexity_score'] for d in recent_decisions) / len(recent_decisions)
        avg_estimated_time = sum(d['estimated_time'] for d in recent_decisions) / len(recent_decisions)
        
        return {
            "total_decisions": len(self.routing_history),
            "recent_decisions": len(recent_decisions),
            "strategy_distribution": {
                strategy: strategies.count(strategy) for strategy in set(strategies)
            },
            "llm_usage_rate": sum(llm_usage) / len(llm_usage) if llm_usage else 0,
            "average_complexity": avg_complexity,
            "average_estimated_time": avg_estimated_time,
            "recent_decisions": recent_decisions
        }

# Global instances
_document_analyzer = DocumentAnalyzer()
_smart_router = SmartRouter()

def get_document_analyzer() -> DocumentAnalyzer:
    """Get global document analyzer instance."""
    return _document_analyzer

def get_smart_router() -> SmartRouter:
    """Get global smart router instance."""
    return _smart_router

