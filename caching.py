"""
Caching system for LLM results to avoid reprocessing identical documents.
"""

import json
import hashlib
import time
import os
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path

from config import logger, TMP_DIR

@dataclass
class CacheEntry:
    """Represents a cached LLM result."""
    document_hash: str
    extraction_method: str
    results: List[Dict[str, Any]]
    quality_metrics: Dict[str, float]
    processing_time: float
    timestamp: datetime
    cache_hit_count: int = 0
    last_accessed: Optional[datetime] = None

@dataclass
class CacheStats:
    """Cache statistics for monitoring."""
    total_entries: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    total_size_mb: float
    oldest_entry: Optional[datetime]
    newest_entry: Optional[datetime]

class LLMCache:
    """Caching system for LLM extraction results."""
    
    def __init__(self, cache_dir: Path = None, max_size_mb: int = 500, ttl_hours: int = 24):
        self.cache_dir = cache_dir or TMP_DIR / "llm_cache"
        self.max_size_mb = max_size_mb
        self.ttl_hours = ttl_hours
        self.cache_index: Dict[str, CacheEntry] = {}
        self.cache_stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0
        }
        
        # Create cache directory
        self.cache_dir.mkdir(exist_ok=True)
        
        # Load existing cache
        self._load_cache_index()
    
    def _load_cache_index(self):
        """Load cache index from disk."""
        try:
            index_file = self.cache_dir / "cache_index.json"
            if index_file.exists():
                with open(index_file, 'r') as f:
                    index_data = json.load(f)
                    for hash_key, entry_data in index_data.items():
                        # Convert timestamp strings back to datetime
                        entry_data['timestamp'] = datetime.fromisoformat(entry_data['timestamp'])
                        if entry_data.get('last_accessed'):
                            entry_data['last_accessed'] = datetime.fromisoformat(entry_data['last_accessed'])
                        self.cache_index[hash_key] = CacheEntry(**entry_data)
                
                logger.info(f"Loaded {len(self.cache_index)} cache entries")
        except Exception as exc:
            logger.error(f"Error loading cache index: {exc}")
            self.cache_index = {}
    
    def _save_cache_index(self):
        """Save cache index to disk."""
        try:
            index_file = self.cache_dir / "cache_index.json"
            index_data = {}
            for hash_key, entry in self.cache_index.items():
                entry_dict = asdict(entry)
                # Convert datetime to string for JSON serialization
                entry_dict['timestamp'] = entry.timestamp.isoformat()
                if entry.last_accessed:
                    entry_dict['last_accessed'] = entry.last_accessed.isoformat()
                index_data[hash_key] = entry_dict
            
            with open(index_file, 'w') as f:
                json.dump(index_data, f, indent=2)
        except Exception as exc:
            logger.error(f"Error saving cache index: {exc}")
    
    def generate_document_hash(
        self, 
        file_path: Path, 
        file_size: int, 
        preprocessing_info: Dict[str, Any]
    ) -> str:
        """Generate hash for document identification."""
        # Include file metadata and preprocessing info in hash
        content = f"{file_path.name}_{file_size}_{file_path.stat().st_mtime}"
        
        # Include preprocessing info that affects extraction
        if preprocessing_info:
            content += f"_{preprocessing_info.get('preprocessed_images', [])}"
        
        return hashlib.md5(content.encode()).hexdigest()
    
    def get_cached_result(
        self, 
        document_hash: str, 
        extraction_method: str = "llm"
    ) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, float]]]:
        """Get cached result for document."""
        cache_key = f"{document_hash}:{extraction_method}"
        
        if cache_key not in self.cache_index:
            self.cache_stats['misses'] += 1
            return None
        
        entry = self.cache_index[cache_key]
        
        # Check if entry is expired
        if self._is_entry_expired(entry):
            self._remove_entry(cache_key)
            self.cache_stats['misses'] += 1
            return None
        
        # Update access statistics
        entry.cache_hit_count += 1
        entry.last_accessed = datetime.now()
        
        self.cache_stats['hits'] += 1
        
        logger.info(f"Cache hit for {document_hash[:8]} ({extraction_method})")
        return entry.results, entry.quality_metrics
    
    def cache_result(
        self,
        document_hash: str,
        extraction_method: str,
        results: List[Dict[str, Any]],
        quality_metrics: Dict[str, float],
        processing_time: float
    ):
        """Cache LLM extraction result."""
        cache_key = f"{document_hash}:{extraction_method}"
        
        # Create cache entry
        entry = CacheEntry(
            document_hash=document_hash,
            extraction_method=extraction_method,
            results=results,
            quality_metrics=quality_metrics,
            processing_time=processing_time,
            timestamp=datetime.now(),
            cache_hit_count=0,
            last_accessed=datetime.now()
        )
        
        # Check cache size and evict if necessary
        self._check_cache_size()
        
        # Add to cache
        self.cache_index[cache_key] = entry
        
        # Save to disk
        self._save_cache_entry(entry)
        self._save_cache_index()
        
        logger.info(f"Cached result for {document_hash[:8]} ({extraction_method})")
    
    def _is_entry_expired(self, entry: CacheEntry) -> bool:
        """Check if cache entry is expired."""
        age = datetime.now() - entry.timestamp
        return age > timedelta(hours=self.ttl_hours)
    
    def _remove_entry(self, cache_key: str):
        """Remove cache entry."""
        if cache_key in self.cache_index:
            entry = self.cache_index[cache_key]
            
            # Remove cache file
            cache_file = self.cache_dir / f"{entry.document_hash}_{entry.extraction_method}.json"
            if cache_file.exists():
                cache_file.unlink()
            
            # Remove from index
            del self.cache_index[cache_key]
            self.cache_stats['evictions'] += 1
    
    def _check_cache_size(self):
        """Check cache size and evict old entries if necessary."""
        current_size = self._calculate_cache_size()
        
        if current_size > self.max_size_mb:
            logger.info(f"Cache size ({current_size:.1f}MB) exceeds limit ({self.max_size_mb}MB), evicting old entries")
            self._evict_old_entries()
    
    def _calculate_cache_size(self) -> float:
        """Calculate current cache size in MB."""
        total_size = 0
        for cache_file in self.cache_dir.glob("*.json"):
            if cache_file.name != "cache_index.json":
                total_size += cache_file.stat().st_size
        return total_size / (1024 * 1024)  # Convert to MB
    
    def _evict_old_entries(self):
        """Evict old cache entries to free up space."""
        # Sort entries by last accessed time (oldest first)
        sorted_entries = sorted(
            self.cache_index.items(),
            key=lambda x: x[1].last_accessed or x[1].timestamp
        )
        
        # Remove oldest 25% of entries
        evict_count = max(1, len(sorted_entries) // 4)
        
        for i in range(evict_count):
            cache_key, _ = sorted_entries[i]
            self._remove_entry(cache_key)
        
        logger.info(f"Evicted {evict_count} old cache entries")
    
    def _save_cache_entry(self, entry: CacheEntry):
        """Save individual cache entry to disk."""
        try:
            cache_file = self.cache_dir / f"{entry.document_hash}_{entry.extraction_method}.json"
            cache_data = {
                'results': entry.results,
                'quality_metrics': entry.quality_metrics,
                'processing_time': entry.processing_time,
                'timestamp': entry.timestamp.isoformat(),
                'cache_hit_count': entry.cache_hit_count,
                'last_accessed': entry.last_accessed.isoformat() if entry.last_accessed else None
            }
            
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f, indent=2)
        except Exception as exc:
            logger.error(f"Error saving cache entry: {exc}")
    
    def _load_cache_entry(self, document_hash: str, extraction_method: str) -> Optional[CacheEntry]:
        """Load individual cache entry from disk."""
        try:
            cache_file = self.cache_dir / f"{document_hash}_{extraction_method}.json"
            if not cache_file.exists():
                return None
            
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
            
            return CacheEntry(
                document_hash=document_hash,
                extraction_method=extraction_method,
                results=cache_data['results'],
                quality_metrics=cache_data['quality_metrics'],
                processing_time=cache_data['processing_time'],
                timestamp=datetime.fromisoformat(cache_data['timestamp']),
                cache_hit_count=cache_data.get('cache_hit_count', 0),
                last_accessed=datetime.fromisoformat(cache_data['last_accessed']) if cache_data.get('last_accessed') else None
            )
        except Exception as exc:
            logger.error(f"Error loading cache entry: {exc}")
            return None
    
    def get_cache_stats(self) -> CacheStats:
        """Get cache statistics."""
        total_requests = self.cache_stats['hits'] + self.cache_stats['misses']
        hit_rate = self.cache_stats['hits'] / total_requests if total_requests > 0 else 0.0
        
        timestamps = [entry.timestamp for entry in self.cache_index.values()]
        oldest_entry = min(timestamps) if timestamps else None
        newest_entry = max(timestamps) if timestamps else None
        
        return CacheStats(
            total_entries=len(self.cache_index),
            cache_hits=self.cache_stats['hits'],
            cache_misses=self.cache_stats['misses'],
            hit_rate=hit_rate,
            total_size_mb=self._calculate_cache_size(),
            oldest_entry=oldest_entry,
            newest_entry=newest_entry
        )
    
    def clear_cache(self):
        """Clear all cache entries."""
        # Remove all cache files
        for cache_file in self.cache_dir.glob("*.json"):
            cache_file.unlink()
        
        # Clear index
        self.cache_index.clear()
        
        # Reset stats
        self.cache_stats = {'hits': 0, 'misses': 0, 'evictions': 0}
        
        logger.info("Cache cleared")
    
    def cleanup_expired_entries(self):
        """Remove expired cache entries."""
        expired_keys = []
        
        for cache_key, entry in self.cache_index.items():
            if self._is_entry_expired(entry):
                expired_keys.append(cache_key)
        
        for cache_key in expired_keys:
            self._remove_entry(cache_key)
        
        if expired_keys:
            logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")
            self._save_cache_index()

class CacheManager:
    """Manages caching operations for the extraction pipeline."""
    
    def __init__(self):
        self.llm_cache = LLMCache()
    
    def should_use_cache(self, document_hash: str, extraction_method: str) -> bool:
        """Determine if cached result should be used."""
        # Check if result exists in cache
        cached_result = self.llm_cache.get_cached_result(document_hash, extraction_method)
        return cached_result is not None
    
    def get_cached_extraction(
        self, 
        document_hash: str, 
        extraction_method: str = "llm"
    ) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, float]]]:
        """Get cached extraction result."""
        return self.llm_cache.get_cached_result(document_hash, extraction_method)
    
    def cache_extraction_result(
        self,
        document_hash: str,
        extraction_method: str,
        results: List[Dict[str, Any]],
        quality_metrics: Dict[str, float],
        processing_time: float
    ):
        """Cache extraction result."""
        self.llm_cache.cache_result(
            document_hash, extraction_method, results, quality_metrics, processing_time
        )
    
    def get_cache_performance(self) -> Dict[str, Any]:
        """Get cache performance metrics."""
        stats = self.llm_cache.get_cache_stats()
        return {
            "cache_stats": asdict(stats),
            "cache_directory": str(self.llm_cache.cache_dir),
            "max_size_mb": self.llm_cache.max_size_mb,
            "ttl_hours": self.llm_cache.ttl_hours
        }
    
    def cleanup_cache(self):
        """Clean up expired cache entries."""
        self.llm_cache.cleanup_expired_entries()
    
    def clear_all_cache(self):
        """Clear all cache entries."""
        self.llm_cache.clear_cache()

# Global instances
_cache_manager = CacheManager()

def get_cache_manager() -> CacheManager:
    """Get global cache manager instance."""
    return _cache_manager

