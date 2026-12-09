# lalo Blueprint

## System Overview

`lalo` is a single Python package that converts EPUB books into audiobooks with
the Qwen3-TTS model on CUDA GPUs. The console script `lalo` (`lalo.cli:main`,
declared in the repository `pyproject.toml`) drives a linear pipeline:

```text
settings.init_settings()  ->  patches lalo.config from TOML file + LALO_* env vars
        |
epub_parser.parse_epub()  ->  clean_html -> detect_language -> normalize_text_for_speech
        |
tts_engine.TTSEngine      ->  sequential, one GPU
parallel_processor.*      ->  one TTSEngine per GPU, ThreadPoolExecutor
        |
audio_manager.AudioManager / StreamingAudioWriter  ->  WAV / MP3 / M4B (pydub + ffmpeg)
        |
checkpoint.CheckpointManager  ->  per-book resume state under ~/.cache/lalo
```

All processing is local and synchronous within one process. External boundaries
are the Hugging Face model download (`Qwen3TTSModel.from_pretrained`), the
`ffmpeg` binary, the CUDA runtime, and the local filesystem.

## Local Interface & Invariants

### Interface

#### CLI (`cli.py`)

- `lalo` root group with `--version`, `--verbose/-v`, `--debug`, `--quiet/-q`, `--log-file PATH`, `--log-format [text|json]`. [cli.py:main]
- `lalo convert EPUB_FILE` with `--speaker/-s`, `--language/-l`, `--chapters/-c` (default `all`), `--output/-o`, `--format/-f` (choice of `SUPPORTED_FORMATS`), `--instruct/-i`, `--streaming`, `--parallel/--no-parallel` (default on), `--max-parallel INT`, `--no-resume`. [cli.py:convert]
- `lalo speakers --list` and `lalo languages --list` print tables from `SPEAKER_INFO` and `QWEN_SUPPORTED_LANGUAGES`. [cli.py:speakers] [cli.py:languages]
- `lalo inspect EPUB_FILE` prints title, author, and a chapter table. [cli.py:inspect]
- `lalo cache list` and `lalo cache clean [--days INT] [--all]`. [cli.py:cache_list] [cli.py:cache_clean]
- `lalo config show` and `lalo config init [--force] [--local]`. [cli.py:config_show] [cli.py:config_init]
- `_MutuallyExclusiveOption(click.Option)` raises `click.UsageError` when the option and any listed peer are both set. [cli.py:_MutuallyExclusiveOption.handle_parse_result]

#### Package exports (`__init__.py`)

- `__all__`: `DEFAULT_LANGUAGE`, `DEFAULT_SPEAKER`, `MODEL_NAME`, `SUPPORTED_FORMATS` (from `lalo.config`), `URLReplacementStrategy`, `normalize_text_for_speech`, `normalize_urls` (from `lalo.text_normalization`), `__version__` (`"0.2.0"`), `__author__`, `__email__`. [__init__.py:__all__]

#### Settings and configuration (`settings.py`, `config.py`)

- `SettingSource(value, source)`; `find_config_file() -> Path | None`; `load_config_file(path) -> dict`; `load_env_vars() -> dict`; `resolve_settings() -> dict[str, SettingSource]`; `apply_settings(resolved)`; `init_settings()`; `get_default_config_toml() -> str`. [settings.py:init_settings]
- Config file search order: `./lalo.toml`, then `$XDG_CONFIG_HOME/lalo/config.toml` (if set), then `~/.config/lalo/config.toml`. [settings.py:find_config_file]
- Settings map (TOML key / env var / `lalo.config` attribute): [settings.py:_SETTINGS_MAP]

  | TOML key | Env var | `lalo.config` attribute |
  | --- | --- | --- |
  | `model.name` | `LALO_MODEL_NAME` | `MODEL_NAME` |
  | `model.dtype` | `LALO_MODEL_DTYPE` | `MODEL_DTYPE` |
  | `model.device` | `LALO_MODEL_DEVICE` | `MODEL_DEVICE` |
  | `model.flash_attention` | `LALO_FLASH_ATTENTION` | `USE_FLASH_ATTENTION` |
  | `audio.speaker` | `LALO_SPEAKER` | `DEFAULT_SPEAKER` |
  | `audio.language` | `LALO_LANGUAGE` | `DEFAULT_LANGUAGE` |
  | `audio.format` | `LALO_FORMAT` | `DEFAULT_FORMAT` |
  | `audio.sample_rate` | `LALO_SAMPLE_RATE` | `AUDIO_SAMPLE_RATE` |
  | `audio.mp3_bitrate` | `LALO_MP3_BITRATE` | `MP3_BITRATE` |
  | `audio.m4b_bitrate` | `LALO_M4B_BITRATE` | `M4B_BITRATE` |
  | `tts.chunk_size` | `LALO_CHUNK_SIZE` | `TTS_CHUNK_SIZE` |
  | `tts.batch_size` | `LALO_BATCH_SIZE` | `TTS_BATCH_SIZE` |
  | `parallel.enabled` | `LALO_PARALLEL` | `PARALLEL_PROCESSING_ENABLED` |
  | `parallel.max_chapters` | `LALO_MAX_PARALLEL` | `MAX_PARALLEL_CHAPTERS` |
  | `checkpoint.enabled` | `LALO_CHECKPOINT` | `CHECKPOINT_ENABLED` |
  | `checkpoint.cache_dir` | `LALO_CACHE_DIR` | `CHECKPOINT_CACHE_DIR` |
  | `checkpoint.stale_days` | `LALO_STALE_DAYS` | `CHECKPOINT_STALE_DAYS` |

- `config.py` constants: model (`MODEL_NAME="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"`, `MODEL_DTYPE="bfloat16"`, `MODEL_DEVICE="cuda:0"`, `USE_FLASH_ATTENTION=True`), defaults and audio (`DEFAULT_SPEAKER="Aiden"`, `DEFAULT_LANGUAGE="Auto"`, `DEFAULT_FORMAT="mp3"`, `AUDIO_SAMPLE_RATE=24000`, `MP3_BITRATE="192k"`, `M4B_BITRATE="192k"`, `SUPPORTED_FORMATS=["wav","mp3","m4b"]`), lookup tables (`QWEN_SUPPORTED_LANGUAGES`, `NUM2WORDS_LANGUAGE_MAP`, `CURRENCY_MAP`, `LANGUAGE_MAP`, `SPEAKER_INFO`, `SUPPORTED_SPEAKERS`), TTS (`TTS_CHUNK_SIZE=2000`, `TTS_BATCH_SIZE=2`), parallel (`PARALLEL_PROCESSING_ENABLED=True`, `MAX_PARALLEL_CHAPTERS=None`, `PARALLEL_DEVICES=None`, `MODEL_VRAM_MB=4000`, `PARALLEL_SAFETY_FACTOR=0.8`, `PARALLEL_MIN_CHAPTERS=2`), checkpoint (`CHECKPOINT_ENABLED=True`, `CHECKPOINT_CACHE_DIR=None`, `CHECKPOINT_STALE_DAYS=30`). [config.py:MODEL_NAME]
- `SettingSource.source` is `"default"`, `"file:<path>"`, or `"env:<VAR>"`; `config show` prints it. [settings.py:resolve_settings]

#### EPUB parsing (`epub_parser.py`)

- `Chapter(number, title, content, language=None)` and `Book(title, author, language, chapters)` dataclasses. [epub_parser.py:Chapter] [epub_parser.py:Book]
- `clean_html(html) -> str`; `extract_chapters(book, normalize_urls=True) -> list[Chapter]`; `parse_epub(file_path, normalize_urls=True) -> Book`; `get_chapter_summary(book) -> str`. [epub_parser.py:parse_epub]

#### Text normalization (`text_normalization.py`)

- `normalize_text_for_speech(text, language="English", url_strategy=GENERIC, custom_url_replacement=None, link_text="a link") -> str` is the entry point. [text_normalization.py:normalize_text_for_speech]
- Individual passes: `normalize_emails`, `normalize_urls`, `normalize_currency`, `normalize_dates`, `normalize_numbers`, `normalize_abbreviations`. [text_normalization.py:normalize_numbers]
- `URLReplacementStrategy` enum: `GENERIC`, `DOMAIN`, `REMOVE`, `CUSTOM`. `normalize_urls` also accepts the strategy as a string; an unknown strategy or `CUSTOM` without a replacement raises `ValueError`, and a replacement that is neither `str` nor callable raises `TypeError`. [text_normalization.py:URLReplacementStrategy] [text_normalization.py:normalize_urls]

#### TTS and GPU scheduling (`tts_engine.py`, `parallel_processor.py`)

- `TTSEngine(model_name, device, dtype, use_flash_attention)`; `generate(text, language, speaker, instruct=None, progress_callback=None) -> (np.ndarray, int)`; `get_supported_speakers()`, `get_supported_languages()`, `get_speaker_info(speaker)`, `clear_cache()`. [tts_engine.py:TTSEngine]
- `GPUManager.detect_gpus()`, `get_vram_available(device)`, `can_fit_model(device, model_vram_mb)` (static). [parallel_processor.py:GPUManager]
- `ChapterWorker(device, worker_id)` with `process_chapter(...)` and `cleanup()`. [parallel_processor.py:ChapterWorker]
- `ParallelChapterProcessor(max_parallel, devices, safety_factor, min_chapters)` with `should_use_parallel(n)`, `process_chapters(chapters, language, speaker, instruct=None, progress_callback=None, should_stop=None) -> list[(np.ndarray, int)] | None` (`language` is one language for every chapter or a sequence with one per chapter, and a length mismatch raises `ValueError`; returns `None` when the caller should run sequentially; `progress_callback(chapter_idx, current, total)`; `should_stop()` is polled to stop early), `cleanup()`. [parallel_processor.py:ParallelChapterProcessor]

#### Audio output (`audio_manager.py`)

- `AudioManager(sample_rate)`: `concatenate`, `export_wav`, `export_mp3`, `export_m4b(segments, titles, output_path, ..., book_metadata)`, `export(audio, output_path, format)`, `get_duration`. [audio_manager.py:AudioManager]
- `StreamingAudioWriter(output_path, format="mp3", sample_rate=AUDIO_SAMPLE_RATE, bitrate=MP3_BITRATE, cache_dir=None)` context manager: `write_chapter(audio, title, number, sample_rate=None)` (resamples to the writer's rate when `sample_rate` differs), `finalize(book_metadata)`, `load_existing_chapters`, `cleanup`, and the `total_duration` attribute. [audio_manager.py:StreamingAudioWriter]
- `resample_audio(audio, orig_sr, target_sr)` resamples with linear interpolation. [audio_manager.py:resample_audio]

#### Checkpointing (`checkpoint.py`)

- `CHECKPOINT_SCHEMA_VERSION = 1`; `CheckpointData` dataclass with `version`, `epub_file`, `epub_hash`, `output_path`, `format`, `speaker`, `language`, `instruct`, `streaming`, `parallel`, `total_chapters` (set to `len(selected_chapters)`, not the book's chapter count), `selected_chapters`, `completed_chapters`, `chapter_audio_dir`, `model_name`, `sample_rate`, `started_at`, `updated_at`, `completed_titles`. [checkpoint.py:CheckpointData] [checkpoint.py:CheckpointManager.create_checkpoint]
- `CheckpointManager(epub_file, output_path, cache_dir=None)`: `create_checkpoint`, `save`, `load`, `validate`, `mark_chapter_completed`, `get_remaining_chapters`, `verify_audio_files`, `cleanup`, `get_checkpoint_dir`, `get_checkpoint_path`, `get_audio_cache_dir`. [checkpoint.py:CheckpointManager]

#### Logging, utilities, errors (`log.py`, `utils.py`, `exceptions.py`)

- `setup_logging(*, verbosity=0, quiet=False, log_file=None, log_format="text")`. [log.py:setup_logging]
- `detect_language`, `parse_chapter_selection(selection, total_chapters) -> list[int]` (sorted, de-duplicated, 0-based), `validate_file_exists`, `format_duration`, `sanitize_filename`, `compute_file_hash(path, "sha256") -> "algo:hex"`. [utils.py:parse_chapter_selection]
- Exception tree rooted at `LaloError`: [exceptions.py:LaloError]
  - `EPUBError` -> `EPUBNotFoundError`, `EPUBInvalidError`, `EPUBParseError`, `EPUBNoChaptersError`
  - `TTSError` -> `GPUNotAvailableError`, `TTSModelLoadError`, `UnsupportedLanguageError`, `UnsupportedSpeakerError`, `ProcessingInterruptedError`
  - `AudioError` -> `AudioExportError`, `UnsupportedAudioFormatError`, `EmptyAudioError`, `FFmpegNotFoundError`
  - `ValidationError` -> `InvalidChapterSelectionError`, `InvalidFilePathError`
  - `CheckpointError` -> `CheckpointCorruptedError`, `CheckpointMismatchError`

### Invariants

#### Startup and configuration

- `init_settings()` must run before any `from lalo.config import X`, because from-imports bind values at import time; `cli.py` calls it before its own config imports. [cli.py:_resolved_settings] [settings.py:init_settings]
- Package-level re-exports (`lalo.DEFAULT_SPEAKER` etc.) are bound by `__init__.py` before `init_settings()` patches `lalo.config`, so they keep built-in defaults. [__init__.py:__all__]
- `PYTORCH_CUDA_ALLOC_CONF` is set before torch is imported. [cli.py:PYTORCH_CUDA_ALLOC_CONF]
- Precedence is `config.py` defaults < config file < `LALO_*` env vars; CLI flags apply on top through Click. [settings.py:resolve_settings]
- Malformed TOML is logged and ignored; unknown keys are ignored; env values that fail to parse are skipped with a warning. Only env values are type-parsed. [settings.py:load_config_file] [settings.py:load_env_vars]
- Env booleans accept `true/1/yes` and `false/0/no` (case-insensitive); empty strings mean `None` for optional types. [settings.py:_parse_env_value]
- `PARALLEL_DEVICES`, `MODEL_VRAM_MB`, `PARALLEL_SAFETY_FACTOR`, and `PARALLEL_MIN_CHAPTERS` are not configurable through file or env. [settings.py:_SETTINGS_MAP]
- `cli.py` calls `init_settings(defer_logs=True)` at import and `flush_deferred_logs()` after `setup_logging`, so settings log events respect `--quiet`, `--log-file`, and `--log-format`. Invalid TOML and unreadable config files (`OSError`) are logged and ignored. [cli.py:_resolved_settings] [settings.py:flush_deferred_logs] [settings.py:resolve_settings]
- `config show` reports the settings resolved once at import time. [cli.py:config_show]

#### CLI behaviour

- `--quiet` is mutually exclusive with `--verbose` and `--debug`; `--debug` overrides `--verbose`. [cli.py:main --quiet]
- `--speaker` must be in `SUPPORTED_SPEAKERS`. Any invalid `--chapters` value raises `InvalidChapterSelectionError` and aborts with format hints. [cli.py:convert --speaker] [cli.py:convert --chapters]
- Default output path is `<EPUB file stem>.<format>` in the current directory. [cli.py:convert --output]
- When `CHECKPOINT_ENABLED` is on, `convert` always has a checkpoint (it creates a fresh one when none loads, including with `--no-resume`), so streaming mode is always forced on and chapter WAVs go to the checkpoint's `chapter_audio_dir`. `--no-resume` reuses the existing per-book directory without deleting it. [cli.py:convert --streaming] [cli.py:convert --no-resume]
- A corrupted checkpoint is ignored (fresh start); a mismatched checkpoint is cleaned up and replaced. [cli.py:convert --resume]
- Parallel mode requires `--parallel`, at least 2 chapters, `PARALLEL_PROCESSING_ENABLED`, and `should_use_parallel()`. Setup errors, a `None` result, non-OOM errors, and OOM errors with empty `partial_results` all fall back to sequential. All chapters in parallel mode use the first chapter's resolved language. The sequential `TTSEngine` is loaded first and then released before parallel workers start. [cli.py:convert --parallel]
- `--max-parallel` takes precedence; when it is omitted, `convert` passes `MAX_PARALLEL_CHAPTERS` (from `parallel.max_chapters` or `LALO_MAX_PARALLEL`) to `ParallelChapterProcessor`, and `None` there means auto-detect. [cli.py:convert max_parallel]
- CUDA OOM becomes a partial save with reason `oom` when at least one chapter is done (sequential) or `partial_results` is non-empty (parallel). The partial save still ends in `click.Abort` (exit code 1), as do other handled errors. [cli.py:convert]
- First SIGINT sets a flag. Sequential mode checks it between chapters; parallel mode passes it as `should_stop`, so chapters already running finish and queued chapters are skipped. A second SIGINT aborts immediately. An interrupt with at least one chapter done writes a partial output and keeps the checkpoint. [cli.py:convert signal_handler]
- On success, `checkpoint_mgr.cleanup(epub_hash)` runs only after the final file is written, because `finalize()` reads chapter WAVs from the checkpoint's `audio/` directory. [cli.py:convert]
- Output sample rate is `AUDIO_SAMPLE_RATE`: chapter audio is resampled from the model's rate when the two differ. Streaming output uses `M4B_BITRATE` for M4B and `MP3_BITRATE` otherwise. [cli.py:convert sr]
- `cache clean` only considers directories that contain `checkpoint.json`, even with `--all`, and removes one when `--all` is set, when `updated_at` is older than `--days`, or when it cannot be read. [cli.py:cache_clean --days]
- `config init` does not overwrite an existing file without `--force`. Without `--local` it targets `$XDG_CONFIG_HOME/lalo/config.toml` (or `~/.config/lalo/config.toml`) and creates that directory even when it then declines to overwrite. [cli.py:config_init --force]

#### EPUB and normalization

- `parse_epub` raises `EPUBNotFoundError` (missing), `EPUBInvalidError` (non-`.epub`), `EPUBNoChaptersError` (none extracted), and wraps anything else in `EPUBParseError`. [epub_parser.py:parse_epub]
- Documents with less than 100 characters of cleaned text are skipped and use no chapter number. [epub_parser.py:extract_chapters]
- Language is detected from the first 1000 characters of the `clean_html` output, before normalization. Normalization uses each chapter's detected language, not the CLI `--language`. `Book.language` is the raw EPUB metadata code (e.g. `en`), not a Qwen language name. [epub_parser.py:extract_chapters] [epub_parser.py:parse_epub]
- `normalize_urls=False` turns off all of `normalize_text_for_speech`, not only URL handling. [epub_parser.py:extract_chapters]
- Titles come from the first `h1`-`h3` that contains a letter or digit, kept as written. Otherwise the item's file name is used without folder or extension, and then `Chapter N`. Titles over 100 characters are cut to 100 and get `...` appended. [epub_parser.py:extract_chapters]
- `clean_html` parses with BeautifulSoup `lxml-xml`, removes `script`/`style`/`meta`/`link`, prefers `h1`-`h6`/`p`/`li` text, falls back to `div` then all text, and drops exact-duplicate paragraphs. [epub_parser.py:clean_html]
- Normalization order is fixed: emails, URLs, currency, dates, numbers, abbreviations. Emails must run before URLs. [text_normalization.py:normalize_text_for_speech]
- Unmapped languages (including `Auto` and Chinese) fall back to English for num2words. `_num2words_safe` retries in English only on `NotImplementedError` or `OverflowError`; other errors propagate. [text_normalization.py:_num2words_safe]
- Slash dates are not expanded; standalone years expand only after a preposition. [text_normalization.py:normalize_dates]
- Integers with or without thousands commas are expanded (`1234`, `1,234`), as are percentages. In English, a bare four-digit integer from 1500 to 2099 is read as a year (`1984` becomes "nineteen eighty-four"); other languages use cardinals. [text_normalization.py:NUMBER_PATTERN] [text_normalization.py:normalize_numbers]
- Abbreviations match case-insensitively, so a sentence-final `no.` becomes "number". [text_normalization.py:normalize_abbreviations]
- `normalize_urls` collapses repeated spaces and strips the whole text. [text_normalization.py:normalize_urls]

#### TTS and parallelism

- `TTSEngine` requires CUDA and raises `GPUNotAvailableError` otherwise; model load failures become `TTSModelLoadError`. [tts_engine.py:TTSEngine._validate_gpu]
- `generate` rejects languages not in `QWEN_SUPPORTED_LANGUAGES` and speakers not in `SUPPORTED_SPEAKERS`. [tts_engine.py:TTSEngine.generate]
- Text over `TTS_CHUNK_SIZE` is split on blank lines, then on sentence ends, keeping the blank line between paragraphs; a single sentence longer than the limit is not split. Blank text yields no chunks, and `generate` raises `TTSError` for it. [tts_engine.py:TTSEngine._chunk_text] [tts_engine.py:TTSEngine.generate]
- Chunks are sent to the model in groups of `TTS_BATCH_SIZE`; `progress_callback(current, total)` fires once per chunk. [tts_engine.py:TTSEngine.generate]
- Flash attention is used only when `USE_FLASH_ATTENTION` is on, the optional `flash_attn` package is installed, and the resolved dtype is `bfloat16` or `float16`. If the package is missing, a warning is logged and the model loads with standard attention. An unknown dtype logs a warning and runs as `bfloat16`. [tts_engine.py:TTSEngine._load_model] [tts_engine.py:_flash_attention_available]
- `safety_factor` must be in `[0.0, 1.0]`. [parallel_processor.py:ParallelChapterProcessor.__init__]
- Devices with less than `int(MODEL_VRAM_MB / safety_factor)` MB (or `MODEL_VRAM_MB` when the factor is `0.0`) available are excluded. "Available" is total memory minus this process's allocated or reserved memory; other processes' usage is not counted, and a query error counts as 0. There is at most one worker per usable GPU. [parallel_processor.py:ParallelChapterProcessor._determine_parallelism] [parallel_processor.py:GPUManager.get_vram_available]
- Results come back in input order. On a chapter failure or `should_stop()`, chapters that have not started are skipped and running ones finish. A failure raises `TTSError` and a stop raises `ProcessingInterruptedError`; both carry `partial_results` with the leading contiguous completed results. [parallel_processor.py:ParallelChapterProcessor.process_chapters]
- Each `ChapterWorker` loads its model at most once (double-checked lock) and runs one chapter at a time. [parallel_processor.py:ChapterWorker.process_chapter]

#### Audio

- `AudioManager.export` accepts only `wav` and `mp3`; M4B must go through `export_m4b`. [audio_manager.py:AudioManager.export]
- `export_m4b` and `load_existing_chapters` pair segments and titles with `zip`, so length mismatches truncate silently. [audio_manager.py:AudioManager.export_m4b]
- Missing `ffmpeg` raises `FFmpegNotFoundError` and an ffmpeg encoding failure raises `AudioExportError`, for MP3 and M4B alike. [audio_manager.py:_export_segment] [audio_manager.py:AudioManager._mux_m4b_chapters]
- `export_m4b` returns `output_path.with_suffix(".m4b")` and clips float audio to [-1, 1] before int16 conversion. [audio_manager.py:AudioManager.export_m4b]
- `StreamingAudioWriter.finalize` raises `EmptyAudioError` when no chapters were recorded and joins chapters in the order they were added. [audio_manager.py:StreamingAudioWriter.finalize]
- `StreamingAudioWriter.cleanup` deletes its directory only when it created a temp dir, not an external `cache_dir`. [audio_manager.py:StreamingAudioWriter.cleanup]

#### Checkpoints and utilities

- `load` rejects a non-object JSON top level, any schema version other than `CHECKPOINT_SCHEMA_VERSION` and any key set that does not match `CheckpointData`, raising `CheckpointCorruptedError`; a missing `completed_titles` defaults to `[]`. [checkpoint.py:CheckpointManager.load]
- Cache base resolution: `cache_dir` argument, then `CHECKPOINT_CACHE_DIR`, then `$XDG_CACHE_HOME/lalo`, then `~/.cache/lalo`. [checkpoint.py:CheckpointManager._resolve_cache_dir]
- Per-book directory name is the first 16 hex characters of `epub_hash`, which must have the form `algo:hex`. [checkpoint.py:CheckpointManager._epub_hash_prefix]
- `save` writes `checkpoint.tmp` then `os.replace`s it onto `checkpoint.json`, and sets `updated_at`. [checkpoint.py:CheckpointManager.save]
- `validate` treats only an `epub_hash` mismatch as fatal; speaker, language, instruct, and format mismatches only log a warning. [checkpoint.py:CheckpointManager.validate]
- Chapter WAVs live at `<chapter_audio_dir>/chapter_{n:04d}.wav`; `verify_audio_files` drops completed chapters whose WAV is missing. [checkpoint.py:CheckpointManager.verify_audio_files]
- Checkpoint chapter numbers are 1-based; `parse_chapter_selection` returns 0-based indices. [checkpoint.py:CheckpointData] [utils.py:parse_chapter_selection]
- `parse_chapter_selection` accepts `all` (case-insensitive), comma lists, and inclusive `a-b` ranges within `1..total`; every malformed or out-of-range input raises `InvalidChapterSelectionError`. [utils.py:parse_chapter_selection]
- `detect_language` returns `"English"` for empty text, detection errors, or unsupported languages. [utils.py:detect_language]
- `sanitize_filename` replaces `<>:"/\|?*` with `_`, strips leading and trailing dots and spaces, then cuts to 255 characters (so the result can end in a dot or space), and returns `untitled` when empty. [utils.py:sanitize_filename]
- Console log level is `WARNING`, `INFO`, or `DEBUG` for verbosity 0, 1, or 2+; `--quiet` sets console to `ERROR` and file to `DEBUG`. `json` uses a plain `StreamHandler`, `text` uses `RichHandler`. The `transformers`, `transformers.generation.utils`, `torch`, `huggingface_hub`, `urllib3`, and `filelock` loggers are always set to `ERROR`. [log.py:setup_logging] [log.py:_suppress_third_party_loggers]

### Side Effects

- Importing `cli.py` sets `PYTORCH_CUDA_ALLOC_CONF` (if unset), overwrites `HF_HUB_DISABLE_PROGRESS_BARS=1`, installs a `pad_token_id` warnings filter, and calls `init_settings()`. [cli.py:HF_HUB_DISABLE_PROGRESS_BARS]
- `apply_settings` overwrites `lalo.config` module attributes process-wide. [settings.py:apply_settings]
- `setup_logging` replaces the global structlog configuration and root logger handlers, and can create and append to `--log-file`. [log.py:setup_logging]
- `convert` installs a SIGINT handler and does not restore the previous one. [cli.py:convert signal_handler]
- `TTSEngine` loads model weights into GPU VRAM and may download them from Hugging Face; each parallel worker loads its own copy. [tts_engine.py:TTSEngine._load_model] [parallel_processor.py:ChapterWorker._load_model]
- GPU caches are emptied after every parallel chapter and before parallel workers start. [parallel_processor.py:ChapterWorker.process_chapter] [cli.py:convert --parallel]
- MP3 and M4B export run `ffmpeg` (through pydub or `subprocess.run`); M4B temp files are removed whether export succeeds or fails. [audio_manager.py:AudioManager.export_m4b]
- `StreamingAudioWriter.__init__` creates a `lalo_*` temp dir or creates `cache_dir`; `write_chapter` writes one WAV per chapter. M4B `finalize` writes `metadata.txt` and `temp.m4a` into that directory and removes them afterwards. [audio_manager.py:StreamingAudioWriter.__init__] [audio_manager.py:StreamingAudioWriter._export_m4b_with_chapters]
- `CheckpointManager.save` creates `<cache>/<hash16>/` and writes `checkpoint.json`; `create_checkpoint` also creates `audio/`. `mark_chapter_completed` rewrites the file every call, and `verify_audio_files` rewrites it when it drops chapters. [checkpoint.py:CheckpointManager.save] [checkpoint.py:CheckpointManager.verify_audio_files]
- `CheckpointManager.cleanup` and `lalo cache clean` delete whole per-book cache directories with `shutil.rmtree`. [checkpoint.py:CheckpointManager.cleanup] [cli.py:cache_clean]
- `lalo config init` creates the config directory and writes the default TOML. [cli.py:config_init]
- `compute_file_hash` reads the whole EPUB to compute a SHA-256 hash. [utils.py:compute_file_hash]

## Subdirectories & System Boundaries

- None. `lalo/` has no code subdirectories; tests live in the repository-level `tests/` directory.

## Global Invariants

- A CUDA GPU is required for any conversion. [tts_engine.py:TTSEngine._validate_gpu]
- `ffmpeg` must be on `PATH` for MP3 and M4B output. [audio_manager.py:AudioManager.export_m4b]
- Configuration is resolved once per process, at `cli.py` import time. [cli.py:_resolved_settings]

## Global Side Effects

- Hugging Face Hub: model download on first use. [tts_engine.py:TTSEngine._load_model]
- CUDA devices: model weights and inference memory. [tts_engine.py:TTSEngine._load_model] [tts_engine.py:TTSEngine.generate]
- Filesystem: output audio files, `~/.cache/lalo` (or `$XDG_CACHE_HOME/lalo`) checkpoint data, `lalo_*` temp dirs, optional log file, and `lalo.toml` / `$XDG_CONFIG_HOME/lalo/config.toml` / `~/.config/lalo/config.toml`. [checkpoint.py:CheckpointManager._resolve_cache_dir] [cli.py:config_init]
- `ffmpeg` subprocesses. [audio_manager.py:AudioManager.export_m4b]

## System Verification

- Run from the repository root: `pytest`
- Markers `gpu`, `slow`, `e2e`, and `extended` are declared in `pyproject.toml`. In `tests/e2e/conftest.py`, `gpu` tests skip automatically when CUDA is unavailable, and `extended` tests skip unless `--extended` is passed (that option is registered only by the e2e conftest, so pass it when running `tests/e2e`).
