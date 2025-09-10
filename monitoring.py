"""
Monitoring aggregation and simple alerting.
"""

from typing import Dict, Any
from datetime import datetime

from metrics import get_metrics_collector
from system_monitor import get_system_monitor
from config import logger

ALERTS = {
    "low_accuracy_threshold": 0.7,
    "high_processing_time_seconds": 60.0,
}


def get_monitoring_summary() -> Dict[str, Any]:
    metrics = get_metrics_collector()
    perf = metrics.get_performance_summary()
    system = get_system_monitor()
    sys_stats = system.get_system_stats()
    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "performance": perf,
        "system": sys_stats
    }
    return summary


def check_alerts() -> Dict[str, Any]:
    metrics = get_metrics_collector()
    perf = metrics.get_performance_summary()
    avg_conf = perf.get("performance_stats", {}).get("average_confidence", 0.0)
    avg_duration = perf.get("performance_stats", {}).get("average_duration", 0.0)
    alerts = []
    if avg_conf and avg_conf < ALERTS["low_accuracy_threshold"]:
        alerts.append({"type": "accuracy_low", "value": avg_conf})
    if avg_duration and avg_duration > ALERTS["high_processing_time_seconds"]:
        alerts.append({"type": "processing_time_high", "value": avg_duration})
    return {"alerts": alerts, "thresholds": ALERTS}

