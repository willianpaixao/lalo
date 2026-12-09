#!/usr/bin/env python3
"""
Validation script for text normalization expansion.

Creates a synthetic EPUB with text covering all 6 proposed normalization
targets, then runs Qwen3-TTS on both the raw text and manually-normalized
versions.  The output WAV files can be compared by ear to determine which
normalizers actually improve TTS quality.

Usage:
    uv run python scripts/validate_normalization.py

Output:
    scripts/validation_output/
        raw_<N>.wav          -- TTS on original text
        normalized_<N>.wav   -- TTS on hand-normalized text
        samples.txt          -- Side-by-side text pairs

Requires a CUDA GPU with the Qwen3-TTS model.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import soundfile as sf

# Validation samples: (category, raw_text, manually_normalized_text)
#
# The "normalized" version is what a human would want the TTS to read.
# We compare the model's output on both to see if normalization helps.

SAMPLES: list[tuple[str, str, str]] = [
    # Numbers
    (
        "number_integer",
        "The city had a population of 1,234,567 people.",
        (
            "The city had a population of one million two hundred thirty-four "
            "thousand five hundred sixty-seven people."
        ),
    ),
    (
        "number_decimal",
        "The ratio was approximately 3.14159 according to the study.",
        "The ratio was approximately three point one four one five nine according to the study.",
    ),
    (
        "number_ordinal",
        "She finished in 1st place, he came in 23rd.",
        "She finished in first place, he came in twenty-third.",
    ),
    (
        "number_percentage",
        "Prices rose by 42% in the last quarter.",
        "Prices rose by forty-two percent in the last quarter.",
    ),
    (
        "number_negative",
        "The temperature dropped to -15 degrees overnight.",
        "The temperature dropped to minus fifteen degrees overnight.",
    ),
    # Dates
    (
        "date_iso",
        "The report was published on 2026-02-23.",
        "The report was published on February twenty-third, twenty twenty-six.",
    ),
    (
        "date_written",
        "On July 4, 1776, the declaration was signed.",
        "On July fourth, seventeen seventy-six, the declaration was signed.",
    ),
    (
        "date_slash_us",
        "The deadline is 12/31/2025.",
        "The deadline is December thirty-first, twenty twenty-five.",
    ),
    (
        "date_year_context",
        "The novel was written in 1984 and adapted in 2020.",
        "The novel was written in nineteen eighty-four and adapted in twenty twenty.",
    ),
    # Emails
    (
        "email_simple",
        "Contact us at info@example.com for more details.",
        "Contact us at info at example dot com for more details.",
    ),
    (
        "email_complex",
        "Send your resume to john.doe+careers@company-name.co.uk today.",
        "Send your resume to john dot doe plus careers at company dash name dot co dot uk today.",
    ),
    # Currency
    (
        "currency_usd",
        "The laptop costs $1,299.99 before tax.",
        (
            "The laptop costs one thousand two hundred ninety-nine dollars and "
            "ninety-nine cents before tax."
        ),
    ),
    (
        "currency_eur",
        "The flight was only €89 one way.",
        "The flight was only eighty-nine euros one way.",
    ),
    (
        "currency_gbp",
        "He inherited £2,500,000 from his uncle.",
        "He inherited two million five hundred thousand pounds from his uncle.",
    ),
    (
        "currency_small",
        "A cup of coffee is $4.50.",
        "A cup of coffee is four dollars and fifty cents.",
    ),
    # Roman Numerals
    (
        "roman_chapter",
        "In Chapter XIV, the protagonist faces a moral dilemma.",
        "In Chapter fourteen, the protagonist faces a moral dilemma.",
    ),
    (
        "roman_part",
        "Part III of the trilogy was the most acclaimed.",
        "Part three of the trilogy was the most acclaimed.",
    ),
    (
        "roman_act_scene",
        "Act II, Scene IV opens with a soliloquy.",
        "Act two, Scene four opens with a soliloquy.",
    ),
    (
        "roman_monarch",
        "Henry VIII ruled England from 1509 to 1547.",
        "Henry the eighth ruled England from fifteen oh nine to fifteen forty-seven.",
    ),
    # Abbreviations
    (
        "abbrev_titles",
        "Dr. Smith and Prof. Johnson discussed the findings with Mr. Adams.",
        "Doctor Smith and Professor Johnson discussed the findings with Mister Adams.",
    ),
    (
        "abbrev_latin",
        "Several species, e.g. wolves and bears, i.e. large predators, were observed etc.",
        (
            "Several species, for example wolves and bears, that is large "
            "predators, were observed et cetera."
        ),
    ),
    (
        "abbrev_units",
        "The building is approx. 450 ft. tall and weighs 12,000 lb.",
        (
            "The building is approximately four hundred fifty feet tall and "
            "weighs twelve thousand pounds."
        ),
    ),
    (
        "abbrev_address",
        "They met at 5th St. near the old church of St. Patrick.",
        "They met at fifth Street near the old church of Saint Patrick.",
    ),
    # Mixed / Real-world
    (
        "mixed_paragraph",
        (
            "On 2024-03-15, Dr. Chen published her findings: the experiment "
            "showed a 23.7% improvement over the $1,200,000 baseline study from "
            "Chapter XII. Contact research@university.edu for the full report."
        ),
        (
            "On March fifteenth, twenty twenty-four, Doctor Chen published her "
            "findings: the experiment showed a twenty-three point seven percent "
            "improvement over the one million two hundred thousand dollar "
            "baseline study from Chapter twelve. Contact research at university "
            "dot edu for the full report."
        ),
    ),
]


def main() -> None:
    output_dir = Path("scripts/validation_output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write the text pairs for reference
    samples_file = output_dir / "samples.txt"
    with open(samples_file, "w") as f:
        for i, (category, raw, normalized) in enumerate(SAMPLES, 1):
            f.write(f"{'=' * 72}\n")
            f.write(f"Sample {i}: {category}\n")
            f.write(f"{'=' * 72}\n")
            f.write(f"RAW:\n{textwrap.fill(raw, width=72)}\n\n")
            f.write(f"NORMALIZED:\n{textwrap.fill(normalized, width=72)}\n\n")

    print(f"Wrote {len(SAMPLES)} sample pairs to {samples_file}")
    print()

    # Try to load TTS engine
    try:
        from lalo.tts_engine import TTSEngine

        print("Loading TTS engine...")
        engine = TTSEngine()
        print("TTS engine loaded.\n")
    except Exception as e:  # noqa: BLE001 - report and fall back to text-only output
        print(f"Cannot load TTS engine: {e}")
        print()
        print("The text samples have been written to:")
        print(f"  {samples_file}")
        print()
        print("You can manually inspect the raw vs normalized text,")
        print("or run this script on a machine with a CUDA GPU.")
        sys.exit(0)

    # Generate audio for each pair
    for i, (category, raw, normalized) in enumerate(SAMPLES, 1):
        print(f"[{i:2d}/{len(SAMPLES)}] {category}")

        # Raw
        try:
            raw_audio, sr = engine.generate(
                text=raw,
                language="English",
                speaker="Aiden",
            )
            raw_path = output_dir / f"raw_{i:02d}_{category}.wav"
            sf.write(str(raw_path), raw_audio, sr)
            raw_dur = len(raw_audio) / sr
            print(f"        raw:        {raw_dur:.1f}s -> {raw_path.name}")
        except Exception as e:  # noqa: BLE001 - one failed sample must not stop the run
            print(f"        raw:        FAILED - {e}")

        # Normalized
        try:
            norm_audio, sr = engine.generate(
                text=normalized,
                language="English",
                speaker="Aiden",
            )
            norm_path = output_dir / f"norm_{i:02d}_{category}.wav"
            sf.write(str(norm_path), norm_audio, sr)
            norm_dur = len(norm_audio) / sr
            print(f"        normalized: {norm_dur:.1f}s -> {norm_path.name}")
        except Exception as e:  # noqa: BLE001 - one failed sample must not stop the run
            print(f"        normalized: FAILED - {e}")

        print()

    print(f"Done. Listen to files in {output_dir}/ to compare.")
    print()
    print("Evaluation criteria:")
    print("  - Does the raw version already sound natural?")
    print("  - Does the normalized version sound better, worse, or the same?")
    print("  - Are there artifacts, pacing issues, or mispronunciations?")


if __name__ == "__main__":
    main()
