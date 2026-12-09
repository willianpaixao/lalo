"""
Utility functions for Lalo.
"""

import hashlib
import re
import time
from pathlib import Path

import langdetect
import structlog

from lalo.config import LANGUAGE_MAP, QWEN_SUPPORTED_LANGUAGES
from lalo.exceptions import InvalidChapterSelectionError, InvalidFilePathError

logger = structlog.get_logger(__name__)


def detect_language(text: str) -> str:
    """
    Detect the language of the given text.

    Args:
        text: Text to detect language from

    Returns:
        Qwen3-TTS compatible language name (e.g., "English", "Chinese")
        Falls back to "English" if detection fails or language not supported
    """
    if not text or not text.strip():
        return "English"

    try:
        # Use langdetect to identify language code
        detected_code = langdetect.detect(text)

        # Map to Qwen3-TTS language
        qwen_language = LANGUAGE_MAP.get(detected_code)

        if qwen_language and qwen_language in QWEN_SUPPORTED_LANGUAGES:
            return qwen_language
        # Default to English for unsupported languages
        return "English"

    except langdetect.LangDetectException:
        # If detection fails, default to English
        return "English"


def parse_chapter_selection(selection: str, total_chapters: int) -> list[int]:
    """
    Parse chapter selection string into list of chapter indices.

    Supports formats:
    - "all" -> all chapters
    - "1,3,5" -> specific chapters
    - "1-5" -> range of chapters
    - "1,3-5,7" -> combination

    Args:
        selection: Chapter selection string
        total_chapters: Total number of chapters available

    Returns:
        Sorted, de-duplicated list of chapter indices (0-based)

    Raises:
        InvalidChapterSelectionError: If the selection is malformed or a
            chapter number is out of range
    """
    if selection.strip().lower() == "all":
        return list(range(total_chapters))

    selected: set[int] = set()

    for part in selection.split(","):
        part = part.strip()
        if not part:
            raise InvalidChapterSelectionError(selection, "Empty entry in chapter list")

        if "-" in part:
            bounds = [b.strip() for b in part.split("-")]
            if len(bounds) != 2 or not all(b.isdigit() for b in bounds):
                raise InvalidChapterSelectionError(
                    selection, f"Invalid range format: {part}. Expected format like '1-5'"
                )
            start, end = int(bounds[0]), int(bounds[1])

            if start < 1 or end > total_chapters:
                raise InvalidChapterSelectionError(
                    selection, f"Range {part} is out of bounds (1-{total_chapters})"
                )
            if start > end:
                raise InvalidChapterSelectionError(selection, f"Range {part}: start must be <= end")

            selected.update(range(start - 1, end))
        else:
            if not part.isdigit():
                raise InvalidChapterSelectionError(
                    selection, f"Invalid chapter number: {part}. Expected integer"
                )
            number = int(part)
            if number < 1 or number > total_chapters:
                raise InvalidChapterSelectionError(
                    selection, f"Chapter {part} is out of bounds (1-{total_chapters})"
                )
            selected.add(number - 1)

    return sorted(selected)


def validate_file_exists(file_path: str) -> Path:
    """
    Validate that a file exists.

    Args:
        file_path: Path to file

    Returns:
        Path object for the file

    Raises:
        InvalidFilePathError: If file doesn't exist or path is not a file
    """
    path = Path(file_path)

    if not path.exists():
        raise InvalidFilePathError(file_path, "File not found")

    if not path.is_file():
        raise InvalidFilePathError(file_path, "Path is not a file")

    return path


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted string (e.g., "1:23:45" or "5:30")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by removing invalid characters.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename safe for filesystem
    """
    # Remove invalid characters for filenames
    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)

    # Remove leading/trailing spaces and dots
    filename = filename.strip(". ")

    # Limit length to 255 characters (common filesystem limit)
    if len(filename) > 255:
        filename = filename[:255]

    return filename or "untitled"


def compute_file_hash(file_path: str | Path, algorithm: str = "sha256") -> str:
    """
    Compute a hex digest of a file using streaming reads.

    Reads in 8 KB chunks so large files are handled without loading
    the entire content into memory.

    Args:
        file_path: Path to the file to hash
        algorithm: Hash algorithm name (default: "sha256")

    Returns:
        Hash string in the format "algorithm:hexdigest"

    Raises:
        FileNotFoundError: If file does not exist
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot hash file: {path}")

    start = time.monotonic()
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)

    digest = f"{algorithm}:{h.hexdigest()}"
    elapsed = time.monotonic() - start
    logger.debug(
        "File hash computed",
        path=str(path),
        algorithm=algorithm,
        elapsed_sec=round(elapsed, 3),
    )
    return digest
