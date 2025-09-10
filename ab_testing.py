"""
A/B testing framework for table extraction performance monitoring.
"""

import json
import time
import random
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path

from config import logger

@dataclass
class ABTestResult:
    """Represents a single A/B test result."""
    test_id: str
    variant: str  # 'A' (traditional) or 'B' (LLM)
    operation_id: str
    document_hash: str
    processing_time: float
    accuracy_score: float
    table_count: int
    quality_metrics: Dict[str, float]
    timestamp: datetime
    success: bool

@dataclass
class ABTestConfig:
    """Configuration for A/B testing."""
    test_name: str
    enabled: bool
    traffic_split: float  # 0.0 to 1.0 (percentage for variant B)
    min_sample_size: int
    max_duration_days: int
    success_metrics: List[str]
    confidence_threshold: float

class ABTestManager:
    """Manages A/B testing for table extraction performance."""
    
    def __init__(self):
        self.active_tests: Dict[str, ABTestConfig] = {}
        self.test_results: List[ABTestResult] = []
        self.test_cache: Dict[str, str] = {}  # document_hash -> variant
        
        # Default test configuration
        self.default_config = ABTestConfig(
            test_name="table_extraction_performance",
            enabled=True,
            traffic_split=0.5,  # 50% traditional, 50% LLM
            min_sample_size=50,
            max_duration_days=7,
            success_metrics=["accuracy_score", "processing_time", "quality_metrics"],
            confidence_threshold=0.95
        )
        
        self._load_test_configs()
    
    def _load_test_configs(self):
        """Load A/B test configurations."""
        try:
            config_file = Path("ab_test_configs.json")
            if config_file.exists():
                with open(config_file, 'r') as f:
                    configs_data = json.load(f)
                    for test_name, config_data in configs_data.items():
                        self.active_tests[test_name] = ABTestConfig(**config_data)
            else:
                # Create default configuration
                self.active_tests[self.default_config.test_name] = self.default_config
                self._save_test_configs()
        except Exception as exc:
            logger.error(f"Error loading A/B test configs: {exc}")
            self.active_tests[self.default_config.test_name] = self.default_config
    
    def _save_test_configs(self):
        """Save A/B test configurations."""
        try:
            config_file = Path("ab_test_configs.json")
            configs_data = {}
            for test_name, config in self.active_tests.items():
                configs_data[test_name] = asdict(config)
            
            with open(config_file, 'w') as f:
                json.dump(configs_data, f, indent=2, default=str)
        except Exception as exc:
            logger.error(f"Error saving A/B test configs: {exc}")
    
    def assign_variant(self, document_hash: str, test_name: str = None) -> str:
        """Assign a variant (A or B) for A/B testing."""
        if test_name is None:
            test_name = self.default_config.test_name
        
        # Check if already assigned
        cache_key = f"{test_name}:{document_hash}"
        if cache_key in self.test_cache:
            return self.test_cache[cache_key]
        
        # Get test configuration
        config = self.active_tests.get(test_name)
        if not config or not config.enabled:
            return 'A'  # Default to traditional
        
        # Check if test is still active
        if not self._is_test_active(config):
            return 'A'
        
        # Assign variant based on traffic split
        variant = 'B' if random.random() < config.traffic_split else 'A'
        
        # Cache assignment
        self.test_cache[cache_key] = variant
        
        logger.info(f"A/B test assignment: {test_name} -> variant {variant} for document {document_hash[:8]}")
        return variant
    
    def _is_test_active(self, config: ABTestConfig) -> bool:
        """Check if A/B test is still active."""
        # Check sample size
        test_results = [r for r in self.test_results if r.test_id == config.test_name]
        if len(test_results) >= config.min_sample_size:
            return False
        
        # Check duration (would need to track test start time)
        # For now, assume test is active if sample size not reached
        return True
    
    def record_result(
        self,
        test_id: str,
        variant: str,
        operation_id: str,
        document_hash: str,
        processing_time: float,
        accuracy_score: float,
        table_count: int,
        quality_metrics: Dict[str, float],
        success: bool
    ):
        """Record A/B test result."""
        result = ABTestResult(
            test_id=test_id,
            variant=variant,
            operation_id=operation_id,
            document_hash=document_hash,
            processing_time=processing_time,
            accuracy_score=accuracy_score,
            table_count=table_count,
            quality_metrics=quality_metrics,
            timestamp=datetime.now(),
            success=success
        )
        
        self.test_results.append(result)
        
        # Log result
        logger.info(f"A/B test result: {test_id} variant {variant} - "
                   f"time: {processing_time:.2f}s, accuracy: {accuracy_score:.3f}, "
                   f"tables: {table_count}, success: {success}")
        
        # Check if test should be concluded
        self._check_test_completion(test_id)
    
    def _check_test_completion(self, test_id: str):
        """Check if A/B test should be concluded."""
        config = self.active_tests.get(test_id)
        if not config:
            return
        
        test_results = [r for r in self.test_results if r.test_id == test_id]
        
        if len(test_results) >= config.min_sample_size:
            # Analyze results
            analysis = self._analyze_test_results(test_id, test_results)
            
            if analysis['statistically_significant']:
                logger.info(f"A/B test {test_id} completed with significant results")
                logger.info(f"Winner: {analysis['winner']} (confidence: {analysis['confidence']:.3f})")
                
                # Disable test
                config.enabled = False
                self._save_test_configs()
    
    def _analyze_test_results(self, test_id: str, results: List[ABTestResult]) -> Dict[str, Any]:
        """Analyze A/B test results for statistical significance."""
        # Separate results by variant
        variant_a_results = [r for r in results if r.variant == 'A']
        variant_b_results = [r for r in results if r.variant == 'B']
        
        if not variant_a_results or not variant_b_results:
            return {
                'statistically_significant': False,
                'winner': 'inconclusive',
                'confidence': 0.0,
                'analysis': 'Insufficient data for both variants'
            }
        
        # Calculate metrics for each variant
        a_metrics = self._calculate_variant_metrics(variant_a_results)
        b_metrics = self._calculate_variant_metrics(variant_b_results)
        
        # Perform statistical analysis
        analysis = self._perform_statistical_analysis(a_metrics, b_metrics)
        
        return analysis
    
    def _calculate_variant_metrics(self, results: List[ABTestResult]) -> Dict[str, Any]:
        """Calculate metrics for a variant."""
        if not results:
            return {}
        
        processing_times = [r.processing_time for r in results]
        accuracy_scores = [r.accuracy_score for r in results]
        success_rates = [r.success for r in results]
        
        return {
            'sample_size': len(results),
            'avg_processing_time': sum(processing_times) / len(processing_times),
            'avg_accuracy': sum(accuracy_scores) / len(accuracy_scores),
            'success_rate': sum(success_rates) / len(success_rates),
            'processing_time_std': self._calculate_std(processing_times),
            'accuracy_std': self._calculate_std(accuracy_scores)
        }
    
    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    def _perform_statistical_analysis(
        self, 
        a_metrics: Dict[str, Any], 
        b_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform statistical analysis to determine winner."""
        # Simple t-test approximation for processing time
        time_diff = abs(a_metrics['avg_processing_time'] - b_metrics['avg_processing_time'])
        time_std = (a_metrics['processing_time_std'] + b_metrics['processing_time_std']) / 2
        
        # Simple t-test approximation for accuracy
        accuracy_diff = abs(a_metrics['avg_accuracy'] - b_metrics['avg_accuracy'])
        accuracy_std = (a_metrics['accuracy_std'] + b_metrics['accuracy_std']) / 2
        
        # Calculate confidence (simplified)
        time_confidence = min(time_diff / (time_std + 0.1), 1.0) if time_std > 0 else 0.0
        accuracy_confidence = min(accuracy_diff / (accuracy_std + 0.1), 1.0) if accuracy_std > 0 else 0.0
        
        overall_confidence = (time_confidence + accuracy_confidence) / 2
        
        # Determine winner based on accuracy (primary) and processing time (secondary)
        if a_metrics['avg_accuracy'] > b_metrics['avg_accuracy']:
            winner = 'A'
        elif b_metrics['avg_accuracy'] > a_metrics['avg_accuracy']:
            winner = 'B'
        else:
            # Tie-breaker: faster processing time
            winner = 'A' if a_metrics['avg_processing_time'] < b_metrics['avg_processing_time'] else 'B'
        
        return {
            'statistically_significant': overall_confidence > 0.7,
            'winner': winner,
            'confidence': overall_confidence,
            'analysis': {
                'variant_a': a_metrics,
                'variant_b': b_metrics,
                'time_confidence': time_confidence,
                'accuracy_confidence': accuracy_confidence
            }
        }
    
    def get_test_results(self, test_id: str = None) -> Dict[str, Any]:
        """Get A/B test results and analysis."""
        if test_id is None:
            test_id = self.default_config.test_name
        
        test_results = [r for r in self.test_results if r.test_id == test_id]
        
        if not test_results:
            return {"message": f"No results found for test {test_id}"}
        
        # Separate by variant
        variant_a_results = [r for r in test_results if r.variant == 'A']
        variant_b_results = [r for r in test_results if r.variant == 'B']
        
        # Calculate summary statistics
        summary = {
            "test_id": test_id,
            "total_results": len(test_results),
            "variant_a_count": len(variant_a_results),
            "variant_b_count": len(variant_b_results),
            "variant_a_metrics": self._calculate_variant_metrics(variant_a_results),
            "variant_b_metrics": self._calculate_variant_metrics(variant_b_results)
        }
        
        # Add statistical analysis if enough data
        if len(variant_a_results) >= 10 and len(variant_b_results) >= 10:
            analysis = self._analyze_test_results(test_id, test_results)
            summary["statistical_analysis"] = analysis
        
        return summary
    
    def create_test(self, config: ABTestConfig):
        """Create a new A/B test."""
        self.active_tests[config.test_name] = config
        self._save_test_configs()
        logger.info(f"Created A/B test: {config.test_name}")
    
    def stop_test(self, test_id: str):
        """Stop an A/B test."""
        if test_id in self.active_tests:
            self.active_tests[test_id].enabled = False
            self._save_test_configs()
            logger.info(f"Stopped A/B test: {test_id}")

class PerformanceMonitor:
    """Monitors performance metrics for A/B testing."""
    
    def __init__(self):
        self.ab_manager = ABTestManager()
        self.performance_history: List[Dict[str, Any]] = []
    
    def generate_document_hash(self, file_path: Path, file_size: int) -> str:
        """Generate hash for document identification."""
        content = f"{file_path.name}_{file_size}_{file_path.stat().st_mtime}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def start_ab_test(
        self, 
        document_hash: str, 
        test_name: str = None
    ) -> Tuple[str, str]:
        """Start A/B test for a document."""
        variant = self.ab_manager.assign_variant(document_hash, test_name)
        test_id = test_name or self.ab_manager.default_config.test_name
        
        return test_id, variant
    
    def record_ab_result(
        self,
        test_id: str,
        variant: str,
        operation_id: str,
        document_hash: str,
        processing_time: float,
        accuracy_score: float,
        table_count: int,
        quality_metrics: Dict[str, float],
        success: bool
    ):
        """Record A/B test result."""
        self.ab_manager.record_result(
            test_id, variant, operation_id, document_hash,
            processing_time, accuracy_score, table_count,
            quality_metrics, success
        )
        
        # Also record in performance history
        self.performance_history.append({
            'timestamp': datetime.now(),
            'test_id': test_id,
            'variant': variant,
            'operation_id': operation_id,
            'processing_time': processing_time,
            'accuracy_score': accuracy_score,
            'table_count': table_count,
            'success': success
        })
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary for monitoring."""
        if not self.performance_history:
            return {"message": "No performance data available"}
        
        recent_results = self.performance_history[-50:]  # Last 50 results
        
        # Calculate overall metrics
        total_results = len(recent_results)
        successful_results = sum(1 for r in recent_results if r['success'])
        avg_processing_time = sum(r['processing_time'] for r in recent_results) / total_results
        avg_accuracy = sum(r['accuracy_score'] for r in recent_results) / total_results
        
        # Calculate by variant
        variant_a_results = [r for r in recent_results if r['variant'] == 'A']
        variant_b_results = [r for r in recent_results if r['variant'] == 'B']
        
        return {
            "total_results": total_results,
            "success_rate": successful_results / total_results,
            "average_processing_time": avg_processing_time,
            "average_accuracy": avg_accuracy,
            "variant_a_results": len(variant_a_results),
            "variant_b_results": len(variant_b_results),
            "ab_test_summary": self.ab_manager.get_test_results()
        }

# Global instances
_ab_test_manager = ABTestManager()
_performance_monitor = PerformanceMonitor()

def get_ab_test_manager() -> ABTestManager:
    """Get global A/B test manager instance."""
    return _ab_test_manager

def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor instance."""
    return _performance_monitor

