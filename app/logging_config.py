"""Centralized logging configuration for the whole project.

Usage:
    # At the entry point of every executable (FastAPI startup, CLI scripts):
    from app.logging_config import setup_logging
    setup_logging()

    # In each module:
    import logging
    logger = logging.getLogger(__name__)
    logger.info("loading model...")
    logger.debug("low level detail")

The log level is controlled by the LOG_LEVEL env var
(DEBUG / INFO / WARNING / ERROR), defaults to INFO.

Output format:
    2026-05-27 20:57:12 | INFO  | app.rag             | indexed 12 new chunks (total: 12)
                          ^^^^^   ^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                          level   module path          message
"""

from __future__ import annotations

import logging
import os
import sys

# ANSI color codes - safe on modern Windows terminals (PowerShell, Windows
# Terminal). If colors look broken in your terminal, set NO_COLOR=1.
_COLORS = {
    "DEBUG":    "\033[36m",  # cyan
    "INFO":     "\033[32m",  # green
    "WARNING":  "\033[33m",  # yellow
    "ERROR":    "\033[31m",  # red
    "CRITICAL": "\033[35m",  # magenta
}
_RESET = "\033[0m"
_GREY = "\033[90m"


class _ColorFormatter(logging.Formatter):
    """Formatter that colors the log level and dims the metadata."""

    def __init__(self, *, use_color: bool) -> None:
        super().__init__()
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S")
        level = f"{record.levelname:<7}"
        name = f"{record.name:<22}"
        msg = record.getMessage()

        if self.use_color:
            color = _COLORS.get(record.levelname, "")
            level = f"{color}{level}{_RESET}"
            ts = f"{_GREY}{ts}{_RESET}"
            name = f"{_GREY}{name}{_RESET}"

        line = f"{ts} | {level} | {name} | {msg}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


_CONFIGURED = False


def setup_logging(level: str | None = None, *, force: bool = False) -> None:
    """Install the project's root logger configuration. Idempotent.

    Args:
        level: Override the log level. Defaults to the LOG_LEVEL env var or INFO.
        force: Reconfigure even if setup_logging was already called.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    # Color only when writing to a real TTY and the user did not opt out.
    use_color = sys.stderr.isatty() and not os.getenv("NO_COLOR")

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_ColorFormatter(use_color=use_color))

    root = logging.getLogger()
    # Replace any existing handlers so we control the format.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(numeric_level)

    # Tame chatty third-party libraries unless the user explicitly asked
    # for DEBUG everywhere.
    if numeric_level > logging.DEBUG:
        for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    logging.getLogger(__name__).debug(
        "logging configured: level=%s color=%s", resolved_level, use_color
    )
