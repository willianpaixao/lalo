"""
Regression tests for behaviour found by the lalo/README.md drift review.
"""

import json
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from lalo.audio_manager import AudioManager, StreamingAudioWriter, _float_to_int16, resample_audio
from lalo.checkpoint import CheckpointManager
from lalo.exceptions import (
    CheckpointCorruptedError,
    FFmpegNotFoundError,
    InvalidChapterSelectionError,
    ProcessingInterruptedError,
    TTSError,
)
from lalo.parallel_processor import GPUManager, ParallelChapterProcessor
from lalo.settings import resolve_settings
from lalo.text_normalization import normalize_numbers
from lalo.utils import parse_chapter_selection


class TestNumberNormalization:
    def test_comma_free_integers_are_expanded(self):
        result = normalize_numbers("There were 1234 soldiers and 12345 horses.")
        assert "1234" not in result
        assert "one thousand, two hundred and thirty-four" in result
        assert "twelve thousand, three hundred and forty-five" in result

    def test_bare_year_reads_as_year_in_english(self):
        assert normalize_numbers("1984 was a long year.") == "nineteen eighty-four was a long year."

    def test_bare_year_uses_cardinal_in_other_languages(self):
        result = normalize_numbers("Es gibt 1984 Artikel.", language="German")
        assert "1984" not in result
        assert "eintausendneunhundertvierundachtzig" in result

    def test_comma_free_percentage(self):
        assert normalize_numbers("1500% growth") == "one thousand, five hundred percent growth"

    def test_long_digit_runs_still_skipped(self):
        assert "5551234567" in normalize_numbers("Call 5551234567 now.")

    def test_decades_untouched(self):
        assert normalize_numbers("the 1990s") == "the 1990s"


class TestChapterSelection:
    @pytest.mark.parametrize("selection", ["1-2-3", "1,,2", "-3", "1-", "a-b"])
    def test_malformed_input_raises_selection_error(self, selection):
        with pytest.raises(InvalidChapterSelectionError):
            parse_chapter_selection(selection, 10)

    def test_all_with_whitespace(self):
        assert parse_chapter_selection(" ALL ", 3) == [0, 1, 2]


class TestCheckpointLoad:
    def test_non_object_json_is_corrupted(self, tmp_path):
        epub = tmp_path / "book.epub"
        epub.write_bytes(b"x")
        mgr = CheckpointManager(epub, tmp_path / "out.mp3", cache_dir=tmp_path / "cache")
        path = mgr.get_checkpoint_path("sha256:" + "a" * 64)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([1, 2, 3]))

        with pytest.raises(CheckpointCorruptedError, match="Expected a JSON object"):
            mgr.load("sha256:" + "a" * 64)


class TestSettingsFileErrors:
    def test_unreadable_config_file_falls_back_to_defaults(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        (tmp_path / "lalo.toml").write_text("[model]\nname = 'x'\n")

        with mock.patch("lalo.settings.load_config_file", side_effect=PermissionError("denied")):
            resolved = resolve_settings()

        assert resolved["MODEL_NAME"].source == "default"


class TestAudioExport:
    def test_resample_preserves_duration(self):
        audio = np.sin(np.linspace(0, 100, 24000)).astype(np.float32)
        out = resample_audio(audio, 24000, 48000)
        assert len(out) == 48000
        assert out.dtype == np.float32
        assert resample_audio(audio, 24000, 24000) is audio

    def test_int16_conversion_clips(self):
        converted = _float_to_int16(np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32))
        assert converted.tolist() == [-32767, -32767, 0, 32767, 32767]

    def test_mp3_export_without_ffmpeg_raises_ffmpeg_error(self, tmp_path):
        manager = AudioManager(sample_rate=24000)
        audio = np.zeros(2400, dtype=np.float32)
        with (
            mock.patch("pydub.AudioSegment.export", side_effect=FileNotFoundError("ffmpeg")),
            pytest.raises(FFmpegNotFoundError),
        ):
            manager.export_mp3(audio, tmp_path / "out.mp3")

    def test_streaming_mp3_finalize_without_ffmpeg_raises_ffmpeg_error(self, tmp_path):
        writer = StreamingAudioWriter(tmp_path / "out.mp3", format="mp3", sample_rate=24000)
        writer.write_chapter(np.zeros(2400, dtype=np.float32), "Ch 1", 1)
        with (
            mock.patch("pydub.AudioSegment.export", side_effect=FileNotFoundError("ffmpeg")),
            pytest.raises(FFmpegNotFoundError),
        ):
            writer.finalize()
        writer.cleanup()

    def test_write_chapter_resamples_to_writer_rate(self, tmp_path):
        writer = StreamingAudioWriter(tmp_path / "out.wav", format="wav", sample_rate=48000)
        writer.write_chapter(np.zeros(24000, dtype=np.float32), "Ch 1", 1, sample_rate=24000)
        info = sf.info(str(writer.chapter_files[0]))
        assert info.samplerate == 48000
        assert writer.total_duration == pytest.approx(1.0)
        writer.cleanup()

    def test_streaming_m4b_removes_intermediate_files_from_cache_dir(self, tmp_path):
        cache = tmp_path / "cache"
        writer = StreamingAudioWriter(
            tmp_path / "out.m4b", format="m4b", sample_rate=24000, cache_dir=cache
        )
        writer.write_chapter(np.zeros(2400, dtype=np.float32), "Ch 1", 1)
        with mock.patch("pydub.AudioSegment.export"), mock.patch("subprocess.run"):
            writer.finalize({"title": "T", "author": "A"})
        assert not (cache / "metadata.txt").exists()
        assert not (cache / "temp.m4a").exists()
        assert (cache / "chapter_0001.wav").exists()

    def test_export_m4b_removes_temp_files_on_failure(self, tmp_path):
        import subprocess

        manager = AudioManager(sample_rate=24000)
        output = tmp_path / "book.m4b"
        error = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"boom")
        created: list[Path] = []
        real_ntf = __import__("tempfile").NamedTemporaryFile

        def tracking_ntf(*args, **kwargs):
            f = real_ntf(*args, **kwargs)
            created.append(Path(f.name))
            return f

        with (
            mock.patch("pydub.AudioSegment.export"),
            mock.patch("subprocess.run", side_effect=error),
            mock.patch("tempfile.NamedTemporaryFile", side_effect=tracking_ntf),
            pytest.raises(Exception, match="boom"),
        ):
            manager.export_m4b([np.zeros(2400, dtype=np.float32)], ["Ch 1"], output)

        assert not output.with_suffix(".temp.m4a").exists()
        assert created and not created[0].exists()


class TestTTSEngineDtype:
    @mock.patch("lalo.tts_engine._flash_attention_available", return_value=True)
    @mock.patch("lalo.tts_engine.torch.cuda.is_available", return_value=True)
    @mock.patch("lalo.tts_engine.Qwen3TTSModel")
    def test_unknown_dtype_keeps_flash_attention_with_bfloat16(self, mock_model, _cuda, _flash):
        from lalo.tts_engine import TTSEngine

        TTSEngine(dtype="bf16-typo", use_flash_attention=True)
        kwargs = mock_model.from_pretrained.call_args.kwargs
        assert kwargs["dtype"] is torch.bfloat16
        assert kwargs["attn_implementation"] == "flash_attention_2"


class _Chapter:
    def __init__(self, number):
        self.number = number
        self.content = "text"
        self.title = f"Ch {number}"


class _FakeWorker:
    """Worker whose chapters take ``delay`` seconds; optional failing chapter."""

    def __init__(self, delay, fail_on=None):
        self.delay = delay
        self.fail_on = fail_on
        self.started: list[int] = []
        self.languages: dict[int, str] = {}
        self.worker_id = 0
        self._lock = threading.Lock()

    def process_chapter(self, chapter, language, speaker, instruct=None, progress_callback=None):
        with self._lock:
            self.started.append(chapter.number)
            self.languages[chapter.number] = language
        time.sleep(self.delay)
        if chapter.number == self.fail_on:
            raise RuntimeError("chapter failed")
        return np.zeros(10, dtype=np.float32), 24000

    def cleanup(self):
        pass


def _processor_with_worker(worker):
    with (
        mock.patch.object(GPUManager, "can_fit_model", return_value=True),
    ):
        processor = ParallelChapterProcessor(devices=["cuda:0"], max_parallel=1)
    processor._create_workers = lambda n: [worker]  # type: ignore[method-assign]
    return processor


class TestParallelStop:
    def test_should_stop_cancels_unstarted_chapters(self):
        worker = _FakeWorker(delay=0.3)
        processor = _processor_with_worker(worker)
        chapters = [_Chapter(i) for i in range(1, 6)]
        stop = {"flag": False}

        timer = threading.Timer(0.1, lambda: stop.update(flag=True))
        timer.start()
        with pytest.raises(ProcessingInterruptedError) as exc_info:
            processor.process_chapters(
                chapters, "English", "Aiden", should_stop=lambda: stop["flag"]
            )
        timer.cancel()

        # The chapter that was running finished; the rest never started
        assert worker.started == [1]
        assert len(exc_info.value.partial_results) == 1

    def test_failure_cancels_unstarted_chapters(self):
        worker = _FakeWorker(delay=0.05, fail_on=1)
        processor = _processor_with_worker(worker)
        chapters = [_Chapter(i) for i in range(1, 6)]

        with pytest.raises(TTSError, match="chapter 1") as exc_info:
            processor.process_chapters(chapters, "English", "Aiden")

        assert worker.started == [1]
        assert exc_info.value.partial_results == []  # type: ignore[attr-defined]


class TestParallelLanguages:
    """Parallel mode used the first chapter's language for every chapter."""

    def test_each_chapter_gets_its_own_language(self):
        worker = _FakeWorker(delay=0)
        processor = _processor_with_worker(worker)
        chapters = [_Chapter(i) for i in range(1, 4)]

        processor.process_chapters(chapters, ["English", "Portuguese", "Japanese"], "Aiden")

        assert worker.languages == {1: "English", 2: "Portuguese", 3: "Japanese"}

    def test_single_language_applies_to_every_chapter(self):
        worker = _FakeWorker(delay=0)
        processor = _processor_with_worker(worker)
        chapters = [_Chapter(i) for i in range(1, 4)]

        processor.process_chapters(chapters, "Portuguese", "Aiden")

        assert worker.languages == {1: "Portuguese", 2: "Portuguese", 3: "Portuguese"}

    def test_language_count_must_match_chapters(self):
        processor = _processor_with_worker(_FakeWorker(delay=0))
        chapters = [_Chapter(i) for i in range(1, 4)]

        with pytest.raises(ValueError, match="2 languages for 3 chapters"):
            processor.process_chapters(chapters, ["English", "Portuguese"], "Aiden")
