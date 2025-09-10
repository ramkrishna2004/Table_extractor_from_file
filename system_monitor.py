"""
System load monitoring for dynamic routing decisions.
"""

import psutil
import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from collections import deque

from config import logger

@dataclass
class SystemMetrics:
    """System performance metrics."""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    memory_available_mb: float
    disk_usage_percent: float
    active_connections: int
    load_average: float
    process_count: int

@dataclass
class LoadThresholds:
    """Load thresholds for routing decisions."""
    cpu_high: float = 80.0
    cpu_critical: float = 95.0
    memory_high: float = 85.0
    memory_critical: float = 95.0
    disk_high: float = 90.0
    disk_critical: float = 98.0

class SystemMonitor:
    """Monitors system load for dynamic routing decisions."""
    
    def __init__(self, history_size: int = 100, update_interval: float = 5.0):
        self.history_size = history_size
        self.update_interval = update_interval
        self.metrics_history: deque = deque(maxlen=history_size)
        self.thresholds = LoadThresholds()
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        # Load categories
        self.load_categories = {
            'low': 0.0,
            'medium': 0.5,
            'high': 0.8,
            'critical': 1.0
        }
    
    def start_monitoring(self):
        """Start system monitoring in background thread."""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("System monitoring started")
    
    def stop_monitoring(self):
        """Stop system monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        logger.info("System monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                metrics = self._collect_system_metrics()
                with self.lock:
                    self.metrics_history.append(metrics)
                
                time.sleep(self.update_interval)
            except Exception as exc:
                logger.error(f"Error in system monitoring: {exc}")
                time.sleep(self.update_interval)
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system metrics."""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1.0)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_available_mb = memory.available / (1024 * 1024)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_usage_percent = (disk.used / disk.total) * 100
            
            # Network connections
            connections = len(psutil.net_connections())
            
            # Load average (Unix-like systems)
            try:
                load_avg = psutil.getloadavg()[0]  # 1-minute load average
            except AttributeError:
                load_avg = cpu_percent / 100.0  # Fallback for Windows
            
            # Process count
            process_count = len(psutil.pids())
            
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=cpu_percent,
                memory_percent=memory_percent,
                memory_available_mb=memory_available_mb,
                disk_usage_percent=disk_usage_percent,
                active_connections=connections,
                load_average=load_avg,
                process_count=process_count
            )
            
        except Exception as exc:
            logger.error(f"Error collecting system metrics: {exc}")
            # Return default metrics
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=50.0,
                memory_percent=50.0,
                memory_available_mb=1000.0,
                disk_usage_percent=50.0,
                active_connections=0,
                load_average=1.0,
                process_count=100
            )
    
    def get_current_load(self) -> float:
        """Get current system load (0.0 to 1.0)."""
        with self.lock:
            if not self.metrics_history:
                return 0.5  # Default medium load
            
            latest_metrics = self.metrics_history[-1]
        
        # Calculate composite load score
        cpu_load = latest_metrics.cpu_percent / 100.0
        memory_load = latest_metrics.memory_percent / 100.0
        disk_load = latest_metrics.disk_usage_percent / 100.0
        
        # Weighted average (CPU is most important for processing)
        composite_load = (
            cpu_load * 0.5 +
            memory_load * 0.3 +
            disk_load * 0.2
        )
        
        return min(max(composite_load, 0.0), 1.0)
    
    def get_load_category(self) -> str:
        """Get current load category."""
        load = self.get_current_load()
        
        if load >= self.load_categories['critical']:
            return 'critical'
        elif load >= self.load_categories['high']:
            return 'high'
        elif load >= self.load_categories['medium']:
            return 'medium'
        else:
            return 'low'
    
    def should_throttle_llm(self) -> bool:
        """Determine if LLM processing should be throttled due to high load."""
        load_category = self.get_load_category()
        return load_category in ['high', 'critical']
    
    def get_routing_recommendation(self) -> Dict[str, Any]:
        """Get routing recommendations based on system load."""
        load = self.get_current_load()
        load_category = self.get_load_category()
        
        with self.lock:
            if not self.metrics_history:
                return {
                    "load_level": "unknown",
                    "recommendation": "use_traditional",
                    "reasoning": "No system metrics available"
                }
            
            latest_metrics = self.metrics_history[-1]
        
        # Determine routing recommendation
        if load_category == 'critical':
            recommendation = "traditional_only"
            reasoning = "Critical system load - use traditional methods only"
        elif load_category == 'high':
            recommendation = "limited_llm"
            reasoning = "High system load - limit LLM usage to complex documents only"
        elif load_category == 'medium':
            recommendation = "hybrid"
            reasoning = "Medium system load - use hybrid approach"
        else:
            recommendation = "full_llm"
            reasoning = "Low system load - full LLM processing available"
        
        return {
            "load_level": load_category,
            "load_score": load,
            "recommendation": recommendation,
            "reasoning": reasoning,
            "current_metrics": asdict(latest_metrics),
            "thresholds": asdict(self.thresholds)
        }
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics."""
        with self.lock:
            if not self.metrics_history:
                return {"message": "No system metrics available"}
            
            latest_metrics = self.metrics_history[-1]
            metrics_list = list(self.metrics_history)
        
        # Calculate averages over recent history
        recent_metrics = metrics_list[-10:] if len(metrics_list) >= 10 else metrics_list
        
        avg_cpu = sum(m.cpu_percent for m in recent_metrics) / len(recent_metrics)
        avg_memory = sum(m.memory_percent for m in recent_metrics) / len(recent_metrics)
        avg_disk = sum(m.disk_usage_percent for m in recent_metrics) / len(recent_metrics)
        
        # Calculate trends
        cpu_trend = self._calculate_trend([m.cpu_percent for m in recent_metrics])
        memory_trend = self._calculate_trend([m.memory_percent for m in recent_metrics])
        
        return {
            "current_load": self.get_current_load(),
            "load_category": self.get_load_category(),
            "should_throttle_llm": self.should_throttle_llm(),
            "routing_recommendation": self.get_routing_recommendation(),
            "current_metrics": asdict(latest_metrics),
            "average_metrics": {
                "cpu_percent": avg_cpu,
                "memory_percent": avg_memory,
                "disk_usage_percent": avg_disk
            },
            "trends": {
                "cpu_trend": cpu_trend,
                "memory_trend": memory_trend
            },
            "history_size": len(self.metrics_history),
            "monitoring_active": self.monitoring
        }
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction for a series of values."""
        if len(values) < 2:
            return "stable"
        
        # Simple linear trend calculation
        first_half = values[:len(values)//2]
        second_half = values[len(values)//2:]
        
        first_avg = sum(first_half) / len(first_half)
        second_avg = sum(second_half) / len(second_half)
        
        change_percent = ((second_avg - first_avg) / first_avg) * 100 if first_avg > 0 else 0
        
        if change_percent > 5:
            return "increasing"
        elif change_percent < -5:
            return "decreasing"
        else:
            return "stable"
    
    def update_thresholds(self, thresholds: LoadThresholds):
        """Update load thresholds."""
        self.thresholds = thresholds
        logger.info(f"Updated load thresholds: {asdict(thresholds)}")
    
    def get_metrics_history(self, minutes: int = 60) -> List[Dict[str, Any]]:
        """Get metrics history for specified time period."""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        with self.lock:
            recent_metrics = [
                asdict(m) for m in self.metrics_history 
                if m.timestamp >= cutoff_time
            ]
        
        return recent_metrics

class LoadBalancer:
    """Load balancer for managing processing resources."""
    
    def __init__(self):
        self.system_monitor = SystemMonitor()
        self.active_operations = 0
        self.max_concurrent_operations = 10
        self.operation_lock = threading.Lock()
    
    def start_monitoring(self):
        """Start system monitoring."""
        self.system_monitor.start_monitoring()
    
    def stop_monitoring(self):
        """Stop system monitoring."""
        self.system_monitor.stop_monitoring()
    
    def can_start_operation(self) -> bool:
        """Check if a new operation can be started."""
        with self.operation_lock:
            current_load = self.system_monitor.get_current_load()
            load_category = self.system_monitor.get_load_category()
            
            # Adjust max concurrent operations based on load
            if load_category == 'critical':
                max_ops = 2
            elif load_category == 'high':
                max_ops = 4
            elif load_category == 'medium':
                max_ops = 6
            else:
                max_ops = self.max_concurrent_operations
            
            can_start = self.active_operations < max_ops
            
            if can_start:
                self.active_operations += 1
            
            return can_start
    
    def finish_operation(self):
        """Mark an operation as finished."""
        with self.operation_lock:
            self.active_operations = max(0, self.active_operations - 1)
    
    def get_operation_status(self) -> Dict[str, Any]:
        """Get current operation status."""
        with self.operation_lock:
            return {
                "active_operations": self.active_operations,
                "max_concurrent_operations": self.max_concurrent_operations,
                "can_start_new": self.active_operations < self.max_concurrent_operations,
                "system_load": self.system_monitor.get_current_load(),
                "load_category": self.system_monitor.get_load_category()
            }
    
    def get_load_balancing_recommendation(self) -> Dict[str, Any]:
        """Get load balancing recommendations."""
        system_stats = self.system_monitor.get_system_stats()
        operation_status = self.get_operation_status()
        
        # Combine system and operation metrics
        recommendation = {
            "system_recommendation": system_stats.get("routing_recommendation", {}),
            "operation_status": operation_status,
            "overall_recommendation": "proceed",
            "throttling_required": False
        }
        
        # Determine if throttling is required
        if (system_stats.get("should_throttle_llm", False) or 
            operation_status.get("active_operations", 0) >= self.max_concurrent_operations):
            recommendation["overall_recommendation"] = "throttle"
            recommendation["throttling_required"] = True
        
        return recommendation

# Global instances
_system_monitor = SystemMonitor()
_load_balancer = LoadBalancer()

def get_system_monitor() -> SystemMonitor:
    """Get global system monitor instance."""
    return _system_monitor

def get_load_balancer() -> LoadBalancer:
    """Get global load balancer instance."""
    return _load_balancer

