"""
Tests for the centralized logging module.
"""

import json
import logging

import pytest
import structlog

from lalo.log import setup_logging


@pytest.fixture(autouse=True)
def _reset_logging():
    """Reset logging and structlog state between tests."""
    yield
    # Clean up root logger handlers
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    # Reset structlog configuration
    structlog.reset_defaults()


class TestSetupLogging:
    """Tests for the setup_logging function."""

    def test_default_level_is_warning(self):
        """Default verbosity should configure WARNING level on console."""
        setup_logging()
        root = logging.getLogger()
        # At least one handler should be present
        assert len(root.handlers) >= 1
        console_handler = root.handlers[0]
        assert console_handler.level == logging.WARNING

    def test_verbose_sets_info_level(self):
        """Verbosity=1 should set console handler to INFO."""
        setup_logging(verbosity=1)
        console_handler = logging.getLogger().handlers[0]
        assert console_handler.level == logging.INFO

    def test_debug_sets_debug_level(self):
        """Verbosity=2 should set console handler to DEBUG."""
        setup_logging(verbosity=2)
        console_handler = logging.getLogger().handlers[0]
        assert console_handler.level == logging.DEBUG

    def test_quiet_sets_error_level(self):
        """Quiet mode should set console handler to ERROR."""
        setup_logging(quiet=True)
        console_handler = logging.getLogger().handlers[0]
        assert console_handler.level == logging.ERROR

    def test_quiet_overrides_verbosity(self):
        """Quiet should override verbosity for the console handler."""
        setup_logging(verbosity=2, quiet=True)
        console_handler = logging.getLogger().handlers[0]
        assert console_handler.level == logging.ERROR

    def test_root_logger_level_is_debug(self):
        """Root logger should be set to DEBUG so handlers do the filtering."""
        setup_logging()
        assert logging.getLogger().level == logging.DEBUG


class TestLogFile:
    """Tests for log file output."""

    def test_log_file_creates_handler(self, tmp_path):
        """When --log-file is specified, a FileHandler should be added."""
        log_path = tmp_path / "test.log"
        setup_logging(log_file=str(log_path))
        root = logging.getLogger()
        # Should have console handler + file handler
        assert len(root.handlers) == 2
        file_handler = root.handlers[1]
        assert isinstance(file_handler, logging.FileHandler)

    def test_log_file_is_writable(self, tmp_path):
        """Log messages should appear in the log file."""
        log_path = tmp_path / "test.log"
        setup_logging(verbosity=1, log_file=str(log_path))
        test_logger = structlog.get_logger("test")
        test_logger.info("hello from test")
        # Flush handlers
        for handler in logging.getLogger().handlers:
            handler.flush()
        content = log_path.read_text()
        assert "hello from test" in content

    def test_log_file_creates_parent_dirs(self, tmp_path):
        """Log file creation should create parent directories."""
        log_path = tmp_path / "sub" / "dir" / "test.log"
        setup_logging(log_file=str(log_path))
        assert log_path.parent.exists()

    def test_log_file_receives_messages_in_quiet_mode(self, tmp_path):
        """In quiet mode, the file handler should still get DEBUG messages."""
        log_path = tmp_path / "test.log"
        setup_logging(quiet=True, log_file=str(log_path))
        test_logger = structlog.get_logger("test")
        test_logger.debug("debug message in quiet mode")
        for handler in logging.getLogger().handlers:
            handler.flush()
        content = log_path.read_text()
        assert "debug message in quiet mode" in content


class TestLogFormat:
    """Tests for log output formats."""

    def test_json_format_produces_valid_json(self, tmp_path):
        """JSON format should produce parseable JSON lines."""
        log_path = tmp_path / "test.log"
        setup_logging(verbosity=1, log_file=str(log_path), log_format="json")
        test_logger = structlog.get_logger("test")
        test_logger.info("json test", key="value")
        for handler in logging.getLogger().handlers:
            handler.flush()
        content = log_path.read_text().strip()
        # Should be valid JSON
        parsed = json.loads(content)
        assert parsed["event"] == "json test"
        assert parsed["key"] == "value"
        assert parsed["level"] == "info"

    def test_text_format_is_default(self):
        """Text format should be the default (no crash)."""
        setup_logging(log_format="text")
        test_logger = structlog.get_logger("test")
        # Should not raise
        test_logger.warning("text format test")


class TestThirdPartyLoggerSuppression:
    """Tests for third-party logger suppression."""

    def test_transformers_logger_is_suppressed(self):
        """Transformers logger should be set to ERROR."""
        setup_logging()
        assert logging.getLogger("transformers").level == logging.ERROR

    def test_torch_logger_is_suppressed(self):
        """Torch logger should be set to ERROR."""
        setup_logging()
        assert logging.getLogger("torch").level == logging.ERROR

    def test_huggingface_hub_logger_is_suppressed(self):
        """HuggingFace Hub logger should be set to ERROR."""
        setup_logging()
        assert logging.getLogger("huggingface_hub").level == logging.ERROR


class TestStructlogIntegration:
    """Tests for structlog integration."""

    def test_structlog_logger_works_after_setup(self):
        """structlog.get_logger() should work after setup_logging()."""
        setup_logging(verbosity=1)
        log = structlog.get_logger("test.module")
        # Should not raise
        log.info("integration test", foo="bar")

    def test_structlog_bound_context(self, tmp_path):
        """Bound context should appear in log output."""
        log_path = tmp_path / "test.log"
        setup_logging(verbosity=1, log_file=str(log_path), log_format="json")
        log = structlog.get_logger("test").bind(request_id="abc123")
        log.info("context test")
        for handler in logging.getLogger().handlers:
            handler.flush()
        content = log_path.read_text().strip()
        parsed = json.loads(content)
        assert parsed["request_id"] == "abc123"

    def test_handlers_are_cleared_between_calls(self):
        """Calling setup_logging twice should not duplicate handlers."""
        setup_logging()
        count_first = len(logging.getLogger().handlers)
        setup_logging()
        count_second = len(logging.getLogger().handlers)
        assert count_first == count_second
