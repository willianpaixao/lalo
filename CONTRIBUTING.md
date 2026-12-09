# Contributing to Lalo

Thank you for your interest in contributing to Lalo! This document explains how to set up a development environment, which checks your change must pass, and how to open issues and pull requests.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Running the Checks](#running-the-checks)
- [Pull Request Process](#pull-request-process)
- [Issue Guidelines](#issue-guidelines)

## Code of Conduct

Be respectful and constructive in all interactions: in issues, pull requests and reviews. Harassment or personal attacks are not tolerated, and maintainers may remove comments or contributions that cross that line.

## How Can I Contribute?

### Reporting Bugs

Before creating a bug report:
1. **Check existing issues** to avoid duplicates
2. **Update to the latest version** to see if the bug still exists
3. **Gather information** about your environment (OS, Python version, CUDA version, GPU model)

Use the **Bug Report** issue template and include:
- Clear, descriptive title
- Steps to reproduce the problem
- Expected vs actual behavior
- System information and error messages
- Sample EPUB file (if applicable and copyright-free)

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. Use the **Feature Request** template and include:
- Clear description of the proposed feature
- Use cases and benefits
- Possible implementation approaches
- Any relevant examples from other projects

### Contributing Code

We welcome code contributions! Areas where you can help:
- Bug fixes
- New features
- Performance improvements
- Documentation improvements
- Test coverage improvements
- Code refactoring

For anything larger than a small fix, open an issue first so the approach can be agreed before you write the code.

## Development Setup

### Prerequisites

- **Python 3.12 or 3.13** (CI tests both)
- **[uv](https://docs.astral.sh/uv/)** for dependency management
- **ffmpeg** for audio export (MP3 and M4B), e.g. `sudo apt-get install ffmpeg`
- **NVIDIA GPU with CUDA** only for running the TTS model and the end-to-end tests. Unit tests, linting and type checking run without a GPU, as they do in CI.

### Install

```bash
git clone https://github.com/willianpaixao/lalo.git
cd lalo

# Create .venv and install Lalo with the dev tools (pytest, ruff, mypy, pyright, pre-commit)
uv sync --extra dev

# Run the hooks automatically on every commit
uv run pre-commit install
```

### Changing Dependencies

Add or change dependencies with uv so that `pyproject.toml` and `uv.lock` stay in step, and commit both files:

```bash
uv add <package>             # runtime dependency
uv add --optional dev <tool>  # development tool
uv lock --check              # confirm the lockfile matches pyproject.toml
```

CI installs with `uv sync --frozen`, so a pull request with an out-of-date `uv.lock` fails.

## Coding Standards

The tools below define the standard; if they pass, the code style is acceptable. Configuration lives in `pyproject.toml` and `.pre-commit-config.yaml`.

- **Formatting and linting:** [ruff](https://docs.astral.sh/ruff/), with a line length of 100. Ruff also formats Python code blocks in Markdown files.
- **Type checking:** both mypy and pyright must report no errors on `lalo/`. Add type hints to new functions.
- **Exceptions:** catch the specific exceptions you expect. A broad `except Exception` is only for deliberate fallback or best-effort cleanup, and needs a `# noqa: BLE001` comment that says why.
- **Comments:** explain why the code does something, not what it does. Do not use decorative comment separators such as `# ----------` or `# ====`.
- **Tests:** new behavior and bug fixes come with tests. A bug fix should include a test that fails without the fix.

## Running the Checks

These are the commands CI runs. Run them before opening a pull request:

```bash
# Lint and format
uv run ruff check .
uv run ruff format --check .

# Type checking
uv run mypy lalo/
uv run pyright lalo/

# Unit and integration tests (no GPU needed)
uv run pytest tests/ --ignore=tests/e2e -m "not gpu"
```

`uv run pre-commit run --all-files` runs ruff, mypy and the whitespace and file checks in one go. It does not run pyright or the tests, so run those separately.

End-to-end tests convert real EPUBs with the TTS model and need a GPU. They take 5 to 20 minutes:

```bash
uv run pytest tests/e2e/ -m gpu              # default set
uv run pytest tests/e2e/ -m gpu --extended   # full set
```

See the [Testing Guide](docs/TESTING.md) and the [E2E test README](tests/e2e/README.md) for markers, fixtures and options.

## Pull Request Process

### Before Submitting

Ensure your PR:
- [ ] Passes all the checks in [Running the Checks](#running-the-checks)
- [ ] Includes tests for new functionality or the bug being fixed
- [ ] Updates documentation if behavior or options changed
- [ ] Commits `uv.lock` together with any `pyproject.toml` dependency change
- [ ] Has a conventional commit title (see below)
- [ ] References related issues (e.g., "Fixes #123")

If your change affects audio output, also run the end-to-end tests on a GPU, or say in the PR that you could not.

### PR Title Format

Use the [conventional commits](https://www.conventionalcommits.org/) format. Release notes are generated from PR titles, so the title is what users will read:

- `feat: add M4B export with chapter markers`
- `fix: resolve EPUB parsing error with special characters`
- `docs: update installation instructions for macOS`
- `perf: optimize GPU batching for faster conversion`
- `refactor:`, `test:`, `build:` (dependencies and packaging), `ci:` and `chore:` for other changes

Mark a breaking change with `!`, e.g. `feat!: rename --format to --output-format`, and describe the migration in the PR.

### PR Description

Opening a pull request fills in the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Complete its sections, and delete the ones that do not apply rather than leaving placeholders.

## Issue Guidelines

### Issue Labels

Labels are defined in [`.github/labels.yml`](.github/labels.yml). They fall into these groups:

- **Type:** `bug`, `feature`, `enhancement`, `documentation`, `question`
- **Priority:** `priority: critical` (security issues, data loss, crashes), `priority: high`, `priority: medium`, `priority: low`
- **Status:** `status: needs-triage`, `status: ready`, `status: in-progress`, `status: blocked`, `status: needs-info`, `status: stale`, `status: wontfix`, `status: duplicate`
- **Component:** `component: cli`, `component: tts`, `component: epub`, `component: audio`, `component: testing`, `component: ci-cd`
- **Special:** `breaking-change`, `dependencies`, `performance`, `security`, `good first issue`, `help wanted`, `needs-reproduction`, `invalid`

New issues from the templates start as `status: needs-triage`. A maintainer adds the priority and component labels during triage.

Thank you for contributing to Lalo! 🎉
