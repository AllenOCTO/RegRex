"""Customized colored logger with optional GPU/RAM reporting."""

import logging
import os
import socket

import coloredlogs

# Optional GPU/RAM monitoring
try:
    import psutil

    RAM_AVAILABLE = True
except ImportError:
    RAM_AVAILABLE = False

try:
    import GPUtil

    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False


def get_system_stats() -> str:
    """Get current RAM and GPU stats if available."""
    stats = []

    if RAM_AVAILABLE:
        ram = psutil.virtual_memory()
        ram_used_gb = ram.used / (1024**3)
        ram_total_gb = ram.total / (1024**3)
        stats.append(f"RAM: {ram_used_gb:.1f}/{ram_total_gb:.1f}GB")

    if GPU_AVAILABLE:
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # First GPU
                stats.append(f"GPU: {gpu.memoryUsed:.0f}/{gpu.memoryTotal:.0f}MB")
        except Exception:
            pass

    return " | ".join(stats) if stats else ""


class SystemStatsFilter(logging.Filter):
    """Add system stats to log records."""

    def filter(self, record):
        record.system_stats = get_system_stats()
        return True


def setup_logger(name: str = "python_pkg", level: str = "INFO", show_stats: bool = False) -> logging.Logger:
    """Set up a colored logger with optional system stats.

    In distributed (multi-GPU) training, only rank 0 logs at the requested level.
    Non-zero ranks are set to WARNING to avoid duplicate log lines.

    Args:
        name: Logger name.
        level: Log level (``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``).
        show_stats: Whether to show GPU/RAM stats in log lines.

    Returns:
        Configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # In DDP, suppress INFO/DEBUG logs from non-rank-0 processes
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        try:
            if int(local_rank) != 0:
                requested = getattr(logging, level.upper(), logging.INFO)
                effective = max(requested, logging.WARNING)
                level = logging.getLevelName(effective)
        except ValueError:
            pass

    # Format: [date] [hostname] [logger name] [log type] [message]
    if show_stats:
        fmt = "%(asctime)s | %(hostname)s | %(name)s | %(levelname)-8s | %(system_stats)s | %(message)s"
    else:
        fmt = "%(asctime)s | %(hostname)s | %(name)s | %(levelname)-8s | %(message)s"

    # Color configuration
    field_styles = {
        "asctime": {"color": "cyan"},
        "hostname": {"color": "magenta"},
        "levelname": {"color": "black", "bold": True},
        "name": {"color": "blue"},
        "system_stats": {"color": "green"},
    }

    level_styles = {
        "debug": {"color": "green"},
        "info": {"color": "white"},
        "warning": {"color": "yellow", "bold": True},
        "error": {"color": "red", "bold": True},
        "critical": {"color": "red", "bold": True, "background": "white"},
    }

    # Install coloredlogs
    effective_level = level.upper()
    coloredlogs.install(
        level=effective_level,
        logger=logger,
        fmt=fmt,
        field_styles=field_styles,
        level_styles=level_styles,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.setLevel(effective_level)

    # Add hostname to all log records
    class HostnameFilter(logging.Filter):
        hostname = socket.gethostname()

        def filter(self, record):
            record.hostname = self.hostname
            return True

    logger.addFilter(HostnameFilter())

    # Add system stats if requested
    if show_stats:
        logger.addFilter(SystemStatsFilter())

    return logger


# Create default logger
logger = setup_logger()


def enable_stats():
    """Enable GPU/RAM stats in the default logger."""
    global logger
    # Remove old handlers and recreate
    logger.handlers.clear()
    logger.filters.clear()
    logger = setup_logger(logger.name, show_stats=True)
