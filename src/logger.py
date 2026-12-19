import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from typing import Optional

def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = "logs/cctv.log",
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5
):
    """
    Configures standard logging to stdout and optionally to a rotating log file.
    Also silences verbose logging for third-party libraries (urllib3, ultralytics, httpx).

    Args:
        log_level: String representation of the logging level (e.g., "INFO", "DEBUG").
        log_file: Optional file path to write log output to. Set to None/null to disable file logging.
        max_bytes: Maximum size in bytes before rotating the log file.
        backup_count: Number of rotated backup log files to retain.
    """
    # Convert string log level to numeric
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    # Create formatters
    log_format = "[%(asctime)s] [%(levelname)s] [%(threadName)s] [%(name)s:%(lineno)d]: %(message)s"
    formatter = logging.Formatter(log_format)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear any existing handlers to prevent duplicate logging
    root_logger.handlers = []

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File Handler (Optional, rotating to prevent unbounded disk growth)
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Silencing noise from standard third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    
    # Silence httpx logs unless level is explicitly set to DEBUG
    if numeric_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
