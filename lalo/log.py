"""
Centralized logging configuration for Lalo.

Uses ``structlog`` wrapping the standard library ``logging`` module so
that every Lalo module can simply call ``structlog.get_logger()`` and
get consistent, structured log output.

Console output is routed through ``rich.logging.RichHandler`` for
seamless integration with Rich progress bars and tables.  An optional
log file can be configured for persistent logging.

Verbosity levels
----------------
- **quiet** (``--quiet``): Only ERROR and above reach the console.
- **default** (no flags): WARNING level.
- **verbose** (``--verbose``): INFO level.
- **debug** (``--debug``): DEBUG level (implies verbose).

Call :func:`setup_logging` once at CLI startup before any log messages
are emitted.
"""

from __future__ import annotations

import logging
from pathlib import Path

import structlog


def setup_logging(
    *,
    verbosity: int = 0,
    quiet: bool = False,
    log_file: str | None = None,
    log_format: str = "text",
) -> None:
    """Configure structured logging for the entire application.

    Parameters
    ----------
    verbosity:
        0 = WARNING (default), 1 = INFO (``--verbose``),
        2+ = DEBUG (``--debug``).
    quiet:
        If ``True``, suppress all console output below ERROR.
        Overrides *verbosity* for the console handler.
    log_file:
        Optional path to a log file.  When provided, a
        ``FileHandler`` is attached to the root logger.
    log_format:
        ``"text"`` (default) or ``"json"``.  Controls the output
        format for both console and file handlers.
    """
    # Determine effective log level
    if quiet:
        console_level = logging.ERROR
    elif verbosity >= 2:
        console_level = logging.DEBUG
    elif verbosity >= 1:
        console_level = logging.INFO
    else:
        console_level = logging.WARNING

    # Shared structlog pre-chain (runs inside ProcessorFormatter)
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    # Configure structlog itself
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Build renderers
    console_renderer: structlog.typing.Processor
    if log_format == "json":
        console_renderer = structlog.processors.JSONRenderer()
    else:
        console_renderer = structlog.dev.ConsoleRenderer()

    console_formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            console_renderer,
        ],
    )

    # Console handler — uses RichHandler when text mode so Rich's live
    # rendering doesn't clash with log lines, plain StreamHandler for JSON.
    console_handler: logging.Handler
    if log_format == "json":
        console_handler = logging.StreamHandler()
    else:
        from rich.logging import RichHandler

        console_handler = RichHandler(
            show_time=False,
            show_path=False,
            markup=False,
            rich_tracebacks=True,
        )
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(console_level)

    # Reset root logger
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(console_handler)
    # Root level should be the most permissive; handlers filter further.
    root.setLevel(logging.DEBUG)

    # Optional file handler
    if log_file is not None:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_renderer: structlog.typing.Processor
        if log_format == "json":
            file_renderer = structlog.processors.JSONRenderer()
        else:
            file_renderer = structlog.dev.ConsoleRenderer(colors=False)

        file_formatter = structlog.stdlib.ProcessorFormatter(
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                file_renderer,
            ],
        )

        file_handler = logging.FileHandler(str(file_path))
        file_handler.setFormatter(file_formatter)
        # File always gets the full verbosity requested
        file_handler.setLevel(console_level if not quiet else logging.DEBUG)
        root.addHandler(file_handler)

    # Suppress noisy third-party loggers regardless of verbosity
    _suppress_third_party_loggers()


def _suppress_third_party_loggers() -> None:
    """Set third-party library loggers to ERROR to reduce noise."""
    noisy_loggers = [
        "transformers",
        "transformers.generation.utils",
        "torch",
        "huggingface_hub",
        "urllib3",
        "filelock",
    ]
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(logging.ERROR)
