"""
Tests for the ``lalo convert`` command flow, with the TTS model replaced by a fake.
"""

import logging
import signal
from typing import ClassVar

import numpy as np
import pytest
import soundfile as sf
import structlog
from click.testing import CliRunner

import lalo.cli as cli_module
from lalo.epub_parser import Book, Chapter

MODEL_SR = 24000


class FakeTTSEngine:
    """Stands in for TTSEngine: returns one second of quiet noise per chapter."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    @staticmethod
    def _chunk_text(text, max_chars=2000):
        return [text]

    def generate(self, text, language, speaker, instruct=None, progress_callback=None):
        self.calls += 1
        if progress_callback:
            progress_callback(1, 1)
        rng = np.random.default_rng(self.calls)
        return (rng.uniform(-0.1, 0.1, MODEL_SR).astype(np.float32), MODEL_SR)


def _make_book(num_chapters: int) -> Book:
    chapters = [
        Chapter(
            number=i, title=f"Title {i}", content="Some words to speak. " * 10, language="English"
        )
        for i in range(1, num_chapters + 1)
    ]
    return Book(title="Fake Book", author="Fake Author", language="en", chapters=chapters)


@pytest.fixture(autouse=True)
def _restore_global_state():
    """convert changes process-wide logging and signal state; put it back."""
    yield
    signal.signal(signal.SIGINT, signal.default_int_handler)
    structlog.reset_defaults()
    logging.getLogger().handlers.clear()
    cli_module.console.quiet = False


@pytest.fixture
def convert_env(tmp_path, monkeypatch):
    """Patch the model and EPUB parser, and isolate the checkpoint cache."""
    epub = tmp_path / "book.epub"
    epub.write_bytes(b"not really an epub")
    cache_dir = tmp_path / "cache"

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))
    monkeypatch.setattr(cli_module, "TTSEngine", FakeTTSEngine)
    monkeypatch.setattr(cli_module, "parse_epub", lambda path: _make_book(3))
    monkeypatch.setattr(cli_module, "CHECKPOINT_ENABLED", True)
    monkeypatch.chdir(tmp_path)
    return {"epub": epub, "cache": cache_dir / "lalo", "tmp": tmp_path}


def _run(args):
    runner = CliRunner()
    return runner.invoke(cli_module.main, ["convert", *args], catch_exceptions=False)


class TestConvertCheckpointCleanup:
    """The checkpoint must outlive finalization, then be removed."""

    @pytest.mark.parametrize("fmt", ["wav", "mp3"])
    def test_successful_run_writes_output_and_removes_checkpoint(self, convert_env, fmt):
        output = convert_env["tmp"] / f"out.{fmt}"
        result = _run([str(convert_env["epub"]), "--no-parallel", "-f", fmt, "-o", str(output)])

        assert result.exit_code == 0, result.output
        assert output.exists()
        assert output.stat().st_size > 0
        # The per-book checkpoint directory is gone after success
        cache = convert_env["cache"]
        assert not cache.exists() or not any(cache.iterdir())

    def test_no_resume_run_also_succeeds(self, convert_env):
        output = convert_env["tmp"] / "out.wav"
        result = _run(
            [
                str(convert_env["epub"]),
                "--no-parallel",
                "--no-resume",
                "-f",
                "wav",
                "-o",
                str(output),
            ]
        )
        assert result.exit_code == 0, result.output
        assert output.exists()

    def test_successful_run_without_checkpoint(self, convert_env, monkeypatch):
        monkeypatch.setattr(cli_module, "CHECKPOINT_ENABLED", False)
        output = convert_env["tmp"] / "out.wav"
        result = _run([str(convert_env["epub"]), "--no-parallel", "-f", "wav", "-o", str(output)])
        assert result.exit_code == 0, result.output
        assert output.exists()


class TestConvertSampleRate:
    """AUDIO_SAMPLE_RATE sets the output rate without changing playback speed."""

    @pytest.mark.parametrize("checkpoint", [True, False])
    def test_output_uses_configured_sample_rate(self, convert_env, monkeypatch, checkpoint):
        monkeypatch.setattr(cli_module, "CHECKPOINT_ENABLED", checkpoint)
        monkeypatch.setattr(cli_module, "AUDIO_SAMPLE_RATE", 48000)
        output = convert_env["tmp"] / "out.wav"

        result = _run([str(convert_env["epub"]), "--no-parallel", "-f", "wav", "-o", str(output)])

        assert result.exit_code == 0, result.output
        info = sf.info(str(output))
        assert info.samplerate == 48000
        # Three chapters of one second each
        assert info.duration == pytest.approx(3.0, abs=0.01)


class TestConvertChapterSelection:
    """Malformed --chapters input is reported as a selection error, not a crash."""

    def test_malformed_range_is_a_selection_error(self, convert_env):
        result = _run([str(convert_env["epub"]), "--no-parallel", "-c", "1-2-3"])
        assert result.exit_code != 0
        assert "Invalid chapter selection" in result.output
        assert "This is a bug" not in result.output


class _RecordingProcessor:
    """Stands in for ParallelChapterProcessor: records max_parallel, then declines."""

    seen: ClassVar[list[int | None]] = []

    def __init__(self, max_parallel=None, **kwargs):
        _RecordingProcessor.seen.append(max_parallel)

    def should_use_parallel(self, num_chapters):
        return False


class TestConvertMaxParallel:
    """--max-parallel falls back to the configured value instead of auto-detecting."""

    @pytest.fixture(autouse=True)
    def _processor(self, monkeypatch):
        import lalo.config
        import lalo.parallel_processor

        _RecordingProcessor.seen = []
        monkeypatch.setattr(
            lalo.parallel_processor, "ParallelChapterProcessor", _RecordingProcessor
        )
        monkeypatch.setattr(lalo.config, "PARALLEL_PROCESSING_ENABLED", True)
        monkeypatch.setattr(lalo.config, "MAX_PARALLEL_CHAPTERS", 1)

    def test_configured_value_is_used_without_flag(self, convert_env):
        result = _run([str(convert_env["epub"])])
        assert result.exit_code == 0, result.output
        assert _RecordingProcessor.seen == [1]

    def test_flag_overrides_configured_value(self, convert_env):
        result = _run([str(convert_env["epub"]), "--max-parallel", "3"])
        assert result.exit_code == 0, result.output
        assert _RecordingProcessor.seen == [3]


class _LanguageRecordingProcessor:
    """Stands in for ParallelChapterProcessor: records languages, then falls back."""

    languages: ClassVar[list] = []
    actual_parallel = 2

    def __init__(self, max_parallel=None, **kwargs):
        pass

    def should_use_parallel(self, num_chapters):
        return True

    def process_chapters(self, chapters, language, speaker, **kwargs):
        # Returning nothing tells convert to run sequentially
        _LanguageRecordingProcessor.languages.append(language)

    def cleanup(self):
        pass


def test_parallel_auto_language_is_per_chapter(convert_env, monkeypatch):
    """With --language auto, parallel mode used chapter 1's language for all chapters."""
    import lalo.config
    import lalo.parallel_processor

    book = _make_book(3)
    for chapter, chapter_language in zip(
        book.chapters, ["English", "Portuguese", None], strict=True
    ):
        chapter.language = chapter_language
    monkeypatch.setattr(cli_module, "parse_epub", lambda path: book)
    monkeypatch.setattr(
        lalo.parallel_processor, "ParallelChapterProcessor", _LanguageRecordingProcessor
    )
    monkeypatch.setattr(lalo.config, "PARALLEL_PROCESSING_ENABLED", True)
    _LanguageRecordingProcessor.languages = []

    result = _run([str(convert_env["epub"]), "--language", "auto"])

    assert result.exit_code == 0, result.output
    # A chapter with no detected language falls back to English, as in sequential mode
    assert _LanguageRecordingProcessor.languages == [["English", "Portuguese", "English"]]


def test_output_help_text_matches_default():
    runner = CliRunner()
    result = runner.invoke(cli_module.main, ["convert", "--help"])
    assert "<epub_file_name>.<format>" in result.output
    assert "book_title" not in result.output


def test_settings_logs_are_deferred_until_logging_is_configured(tmp_path, monkeypatch, capsys):
    """init_settings(defer_logs=True) queues events; flush emits them."""
    from lalo import settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    # An unparseable value is skipped, so config values are left unchanged
    monkeypatch.setenv("LALO_CHUNK_SIZE", "not_a_number")

    settings.init_settings(defer_logs=True)
    assert "LALO_CHUNK_SIZE" not in capsys.readouterr().out

    settings.flush_deferred_logs()
    assert "LALO_CHUNK_SIZE" in capsys.readouterr().out
