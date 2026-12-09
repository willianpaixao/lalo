# Testing Guide

This guide covers how to run and write tests for Lalo, including both unit tests and end-to-end tests. For setting up the development environment and the full list of checks a pull request must pass, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Table of Contents

- [Quick Start](#quick-start)
- [Running Unit Tests](#running-unit-tests)
- [Running End-to-End Tests](#running-end-to-end-tests)
- [Test Organization](#test-organization)
- [Troubleshooting](#troubleshooting)

## Quick Start

### Prerequisites

```bash
# 1. Install Lalo with the development tools (see CONTRIBUTING.md)
uv sync --extra dev

# 2. Install ffmpeg (required for E2E tests)
sudo apt-get install ffmpeg

# 3. Verify GPU (required for E2E tests only)
uv run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Run the Tests

```bash
# Unit and integration tests, exactly as CI runs them (no GPU needed, a few seconds)
uv run pytest tests/ --ignore=tests/e2e -m "not gpu"

# End-to-end tests (GPU tests are skipped automatically without CUDA)
uv run pytest tests/e2e/

# End-to-end tests including the extended set
uv run pytest tests/e2e/ --extended
```

`uv run pytest tests/` on its own also collects the end-to-end tests, and on a machine with a GPU it runs all of them. Pass `--ignore=tests/e2e` when you only want the fast tests.

Every run prints a terminal coverage report, because `pyproject.toml` sets `--cov=lalo --cov-report=term-missing` in `addopts`.

## Running Unit Tests

Unit tests validate individual components in isolation using mocks. They live directly in `tests/`, with integration tests that run the EPUB-to-chapters pipeline on generated EPUBs in `tests/integration/`. Neither needs a GPU or a model download.

### Run All Unit Tests

```bash
# Run all unit and integration tests
uv run pytest tests/ --ignore=tests/e2e

# With an HTML coverage report
uv run pytest tests/ --ignore=tests/e2e --cov-report=html
# View coverage: open htmlcov/index.html in a browser
```

### Run Specific Test Files

```bash
# Test EPUB parser
uv run pytest tests/test_epub_parser.py

# Test audio manager
uv run pytest tests/test_audio_manager.py

# Test TTS engine
uv run pytest tests/test_tts_engine.py

# Test the convert command
uv run pytest tests/test_cli_convert.py

# Test text normalization
uv run pytest tests/test_text_normalization.py

# Test regressions for previously fixed bugs
uv run pytest tests/test_regressions.py
```

The other unit test files cover checkpoints, exceptions, logging, parallel processing, settings and utilities: `ls tests/test_*.py` lists them all.

### Run Specific Test Classes or Functions

```bash
# Run specific test class
uv run pytest tests/test_epub_parser.py::TestCleanHTML

# Run specific test function
uv run pytest tests/test_epub_parser.py::TestCleanHTML::test_clean_simple_paragraph

# Run tests matching a pattern
uv run pytest tests/ --ignore=tests/e2e -k "epub"
```

### Coverage Reports

```bash
# Terminal coverage report (the default, set in pyproject.toml)
uv run pytest tests/ --ignore=tests/e2e

# HTML coverage report (detailed)
uv run pytest tests/ --ignore=tests/e2e --cov-report=html

# XML coverage report (what CI uploads to Codecov)
uv run pytest tests/ --ignore=tests/e2e --cov-report=xml
```

## Running End-to-End Tests

End-to-end tests run the complete conversion pipeline with the real TTS engine and real EPUB files. See the [E2E test README](../tests/e2e/README.md) for details of each test file.

### Prerequisites for E2E Tests

```bash
# 1. Ensure GPU is available
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 2. Ensure ffmpeg is installed
ffmpeg -version
ffprobe -version

# 3. EPUB test files should be present
ls tests/e2e/fixtures/epubs/
# Should show: pg1513-images-3.epub, pg2591-images-3.epub, pg2701-images-3.epub, pg54829-images-3.epub
```

The first GPU test downloads the Qwen3-TTS model into the Hugging Face cache (`~/.cache/huggingface` by default), which takes a while. Later runs reuse it.

### Quick Smoke Test (No GPU)

```bash
# Test CLI commands without GPU (about 7 seconds)
uv run pytest tests/e2e/test_e2e_cli_basic.py
```

### Run All E2E Tests

The suite has 51 tests. By default the 12 tests marked `extended` are skipped, leaving 39.

```bash
# Default E2E suite (about 5-10 minutes with a GPU)
uv run pytest tests/e2e/

# Extended E2E suite (about 15-20 minutes with a GPU)
uv run pytest tests/e2e/ --extended

# Only the tests that need a GPU
uv run pytest tests/e2e/ -m gpu

# Only the tests that run without a GPU (CLI commands and error handling)
uv run pytest tests/e2e/ -m "not gpu"

# Keep output audio files for inspection
uv run pytest tests/e2e/ --keep-outputs
# Outputs saved to: tests/output/<test_name>/

# Run only extended tests
uv run pytest tests/e2e/ --extended -m extended
```

### Run E2E Tests by Category

| File | Covers | Tests | GPU |
|------|--------|-------|-----|
| `test_e2e_cli_basic.py` | `version`, `help`, `speakers`, `languages`, `inspect` | 10 | No |
| `test_e2e_convert_formats.py` | MP3, WAV and M4B output, chapter markers | 6 | Yes |
| `test_e2e_convert_modes.py` | Streaming vs non-streaming, chapter selection | 11 | Yes |
| `test_e2e_convert_parallel.py` | Parallel vs sequential processing | 7 | Yes |
| `test_e2e_error_handling.py` | Invalid input and edge cases | 14 | `TestEdgeCasesWithGPU` only |
| `test_e2e_languages.py` | Portuguese and language detection | 3 | Yes |

```bash
# Run one category, e.g. parallel processing
uv run pytest tests/e2e/test_e2e_convert_parallel.py
```

### Run Specific E2E Tests

```bash
# Test MP3 conversion
uv run pytest tests/e2e/test_e2e_convert_formats.py::TestConvertFormats::test_convert_to_mp3

# Test streaming mode
uv run pytest tests/e2e/test_e2e_convert_modes.py::TestConvertModes::test_convert_streaming_mode

# Test chapter selection
uv run pytest tests/e2e/ -k "chapter_selection"

# Test parallel processing
uv run pytest tests/e2e/test_e2e_convert_parallel.py::TestConvertParallel::test_convert_parallel_auto
```

## Test Organization

### Pytest Markers

The markers are registered in `pyproject.toml` and used by the E2E tests:

```python
@pytest.mark.gpu       # Requires GPU (auto-skips if CUDA is not available)
@pytest.mark.slow      # Takes more than 30 seconds
@pytest.mark.e2e       # End-to-end test
@pytest.mark.extended  # Skipped unless --extended is passed
```

Select tests by marker:

```bash
# GPU tests only
uv run pytest tests/e2e/ -m gpu

# Slow tests only
uv run pytest tests/e2e/ -m slow

# Everything except GPU tests (unit tests plus the GPU-free E2E tests)
uv run pytest tests/ -m "not gpu"

# Extended tests only
uv run pytest tests/e2e/ --extended -m extended
```

### Custom Options

The E2E `conftest.py` adds two pytest options:

- `--extended`: also run the tests marked `extended`
- `--keep-outputs`: write outputs to `tests/output/<test_name>/` instead of pytest's temporary directory

### Test Fixtures

There is no top-level `tests/conftest.py`. Unit tests define their own mocks and fixtures in each test file.

#### Integration Test Fixtures (tests/integration/conftest.py)
- `cli_runner`: Click CLI test runner
- `mock_tts_engine`: realistic TTS mock
- `simple_test_epub`: generated 3-chapter EPUB
- `unicode_test_epub`: EPUB with Japanese and Chinese content
- `epub_no_metadata`: EPUB without metadata

#### E2E Test Fixtures (tests/e2e/conftest.py)
- `romeo_juliet_epub`: Romeo and Juliet (10 chapters, 27k words), the default book for format, mode and parallel tests
- `grimms_fairy_tales_epub`: Grimm's Fairy Tales (65 chapters, 100k words)
- `moby_dick_epub`: Moby Dick (12 chapters, 213k words)
- `portuguese_epub`: Memórias Póstumas (5 chapters, 63k words, Portuguese)
- `epub_fixtures_dir`: path to `tests/e2e/fixtures/epubs/`
- `output_dir`: output directory, kept when `--keep-outputs` is passed
- `check_ffmpeg`: skips the test if ffmpeg or ffprobe is missing
- `cli_runner`: Click CLI test runner

Two autouse fixtures apply the `gpu` and `extended` skip rules to every E2E test.

### Local Pre-Commit Testing

Before committing code, run the checks listed in [CONTRIBUTING.md](../CONTRIBUTING.md#running-the-checks). In short:

```bash
# 1. Lint and format
uv run ruff check .
uv run ruff format --check .

# 2. Type checking (CI runs both)
uv run mypy lalo/
uv run pyright lalo/

# 3. Unit tests
uv run pytest tests/ --ignore=tests/e2e -m "not gpu"

# 4. (Optional) Quick E2E smoke test
uv run pytest tests/e2e/test_e2e_cli_basic.py
```

### Pre-Release Testing

Before releasing a new version:

```bash
# 1. Run full test suite including E2E (extended)
uv run pytest tests/e2e/ --extended --keep-outputs

# 2. Manually verify audio outputs
ls tests/output/
# Listen to generated files

# 3. Check coverage
uv run pytest tests/ --ignore=tests/e2e --cov-report=html
# open htmlcov/index.html in a browser

# 4. Build and check distribution
uv build
uvx twine check dist/*
```

## Troubleshooting

### Common Issues

#### GPU Not Available

**Problem**: E2E tests are skipped with "GPU required for this test (CUDA not available)"

**Solution**:
```bash
# Check CUDA availability and the torch build
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Check the NVIDIA driver version
nvidia-smi
```

The locked torch build uses CUDA 13.2 (the version string ends in `+cu132`), which needs NVIDIA driver 580 or newer. If `nvidia-smi` shows an older driver, update the driver rather than reinstalling torch.

#### ffmpeg Not Found

**Problem**: E2E tests are skipped with "ffmpeg and ffprobe are required for E2E tests"

**Solution**:
```bash
# Install ffmpeg
sudo apt-get install ffmpeg

# Verify installation
ffmpeg -version
ffprobe -version
```

#### Out of Memory (OOM)

**Problem**: GPU runs out of memory during E2E tests

**Solution**:
```bash
# See which other processes are using GPU memory, and close them
nvidia-smi

# Process one chapter at a time (Lalo reads LALO_* settings from the environment)
LALO_MAX_PARALLEL=1 uv run pytest tests/e2e/ -m gpu

# Run one test file at a time
uv run pytest tests/e2e/test_e2e_convert_formats.py

# Skip the parallel processing tests, which load one model per worker
uv run pytest tests/e2e/ --ignore=tests/e2e/test_e2e_convert_parallel.py
```

Tests that pass `--max-parallel` themselves, such as some in `test_e2e_convert_parallel.py`, still use their own value.

#### Tests Taking Too Long

**Problem**: E2E tests take too long

**Solution**:
```bash
# Run the default suite only (extended tests are skipped unless you pass --extended)
uv run pytest tests/e2e/

# Run specific tests instead of the full suite
uv run pytest tests/e2e/test_e2e_cli_basic.py

# Skip the slowest tests
uv run pytest tests/e2e/ -m "not slow"
```

When writing new E2E tests, use the smallest chapters of the fixture EPUBs, as the existing tests do.

#### Import Errors

**Problem**: `ModuleNotFoundError` when running tests

**Solution**:
```bash
# Reinstall the project and dev tools into .venv
uv sync --extra dev

# Verify installation
uv run python -c "import lalo; print(lalo.__version__)"
```

If you run `pytest` directly instead of through `uv run`, make sure `.venv` is activated.

#### Coverage Not Working

**Problem**: Coverage report shows 0% or errors

**Solution**:
```bash
# pytest-cov is part of the dev extra
uv sync --extra dev

# Run with coverage
uv run pytest tests/ --ignore=tests/e2e --cov=lalo --cov-report=term-missing
```

### Debug Failed Tests

```bash
# Run with more verbose output
uv run pytest tests/test_my_feature.py -vv

# Show print statements
uv run pytest tests/test_my_feature.py -s

# Show full traceback
uv run pytest tests/test_my_feature.py --tb=long

# Drop into debugger on failure
uv run pytest tests/test_my_feature.py --pdb

# Keep test outputs for inspection
uv run pytest tests/e2e/ --keep-outputs
ls tests/output/
```
