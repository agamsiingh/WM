"""
WhisperMe — Transcription Module
=================================
Uses OpenAI Whisper for multilingual speech-to-text with automatic language detection.
Supports English, Hindi, and Hinglish (code-switched Hindi-English).

Design decisions:
  - Whisper 'turbo' balances speed and quality for MVP.
  - Language detection is handled natively by Whisper; we post-process to
    detect Hinglish (mixed-script) using a simple heuristic.
  - Returns structured output with transcript, detected language, and segments
    for downstream emotion/safety analysis.
"""

import os
import tempfile
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# Lazy-load Whisper to avoid heavy import at module level
# ---------------------------------------------------------------------------
_whisper_model = None


def _get_whisper_model(model_name: str = "turbo", device: str = "cpu"):
    """Load Whisper model (singleton pattern to avoid reloading)."""
    global _whisper_model
    if _whisper_model is None:
        try:
            import whisper
            logger.info(f"Loading Whisper model '{model_name}' on {device}...")
            _whisper_model = whisper.load_model(model_name, device=device)
            logger.info("Whisper model loaded successfully.")
        except ImportError:
            logger.warning(
                "openai-whisper not installed. Using mock transcription for demo."
            )
            _whisper_model = "MOCK"
    return _whisper_model


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class TranscriptionSegment:
    """A single segment from Whisper output."""
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    """Complete transcription output."""
    transcript: str
    language: str                          # "en", "hi", "hinglish"
    language_confidence: float
    segments: list[TranscriptionSegment] = field(default_factory=list)
    raw_whisper_language: Optional[str] = None  # Whisper's detected language code


# ---------------------------------------------------------------------------
# Hinglish detection heuristic
# ---------------------------------------------------------------------------
# Common Hindi words that appear in Romanized Hinglish
_HINDI_MARKERS = {
    "hai", "hain", "ka", "ki", "ke", "ko", "mein", "se", "par", "pe",
    "aur", "bhi", "nahi", "kya", "yeh", "woh", "toh", "tum", "hum",
    "mera", "tera", "uska", "yaar", "abhi", "bahut", "zyada", "kuch",
    "acha", "theek", "lekin", "phir", "jab", "tab", "kaise", "kyun",
    "kahan", "wala", "dost", "bhai", "didi", "accha", "sab", "log",
    "pata", "raha", "rahi", "gaya", "gayi", "karna", "hona", "rehna",
    "dekho", "suno", "bolo", "chalo", "maine", "tumne", "usne",
    "matlab", "bilkul", "pakka", "sach", "jhooth",
}


def _detect_hinglish(transcript: str, whisper_lang: str) -> tuple[str, float]:
    """
    Detect if a transcript is Hinglish (code-switched Hindi-English).
    
    Heuristic: If Whisper detects English but the transcript contains
    a significant fraction of Hindi marker words, classify as Hinglish.
    
    Returns:
        (language, confidence) where language is 'en', 'hi', or 'hinglish'
    """
    words = transcript.lower().split()
    if len(words) == 0:
        return whisper_lang, 0.0

    hindi_word_count = sum(1 for w in words if w.strip(",.!?;:") in _HINDI_MARKERS)
    hindi_ratio = hindi_word_count / len(words)

    # If Whisper says Hindi, check if there's enough English to be Hinglish
    if whisper_lang == "hi":
        english_like = sum(1 for w in words if w.isascii() and w.strip(",.!?;:") not in _HINDI_MARKERS)
        english_ratio = english_like / len(words)
        if english_ratio > 0.25:
            return "hinglish", 0.75
        return "hi", 0.85

    # If Whisper says English, check for Hindi markers
    if whisper_lang == "en":
        if hindi_ratio > 0.20:
            return "hinglish", 0.70
        return "en", 0.90

    # For other languages, trust Whisper
    return whisper_lang, 0.60


# ---------------------------------------------------------------------------
# Main transcription function
# ---------------------------------------------------------------------------
def transcribe(
    audio_path: str,
    model_name: str = "turbo",
    device: str = "cpu",
    language: Optional[str] = None,
) -> TranscriptionResult:
    """
    Transcribe an audio file using Whisper.

    Args:
        audio_path: Path to audio file (wav, mp3, m4a, etc.)
        model_name: Whisper model variant ('tiny', 'base', 'small', 'medium',
                     'large-v3', 'turbo')
        device: 'cpu' or 'cuda'
        language: Force language (None = auto-detect)

    Returns:
        TranscriptionResult with transcript, language, segments
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_whisper_model(model_name, device)

    # --- Mock mode for environments without Whisper installed ---
    if model == "MOCK":
        logger.info("Running in MOCK transcription mode.")
        return TranscriptionResult(
            transcript="[Mock transcription — Whisper not installed]",
            language="en",
            language_confidence=0.0,
            segments=[],
            raw_whisper_language="en",
        )

    # --- Real Whisper transcription ---
    import whisper

    logger.info(f"Transcribing: {audio_path}")

    transcribe_options = {
        "beam_size": 5,
        "temperature": 0.0,
        "word_timestamps": False,
    }
    if language:
        transcribe_options["language"] = language

    result = whisper.transcribe(model, audio_path, **transcribe_options)

    # Extract segments
    segments = [
        TranscriptionSegment(
            start=seg["start"],
            end=seg["end"],
            text=seg["text"].strip(),
        )
        for seg in result.get("segments", [])
    ]

    full_transcript = result["text"].strip()
    raw_lang = result.get("language", "en")

    # Detect Hinglish via post-processing
    detected_lang, lang_confidence = _detect_hinglish(full_transcript, raw_lang)

    logger.info(
        f"Transcription complete. Language: {detected_lang} "
        f"(Whisper raw: {raw_lang}), Length: {len(full_transcript)} chars"
    )

    return TranscriptionResult(
        transcript=full_transcript,
        language=detected_lang,
        language_confidence=lang_confidence,
        segments=segments,
        raw_whisper_language=raw_lang,
    )


# ---------------------------------------------------------------------------
# Batch transcription (for processing synthetic dataset)
# ---------------------------------------------------------------------------
def transcribe_from_text(
    text: str,
    language: str = "en",
) -> TranscriptionResult:
    """
    Create a TranscriptionResult from pre-existing text (e.g., synthetic data).
    Useful for testing the downstream pipeline without actual audio files.

    Args:
        text: Pre-existing transcript text
        language: Known language ('en', 'hi', 'hinglish')

    Returns:
        TranscriptionResult
    """
    return TranscriptionResult(
        transcript=text,
        language=language,
        language_confidence=1.0,
        segments=[TranscriptionSegment(start=0.0, end=5.0, text=text)],
        raw_whisper_language=language if language != "hinglish" else "en",
    )


# ---------------------------------------------------------------------------
# CLI entry point for standalone testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python transcription.py <audio_file>")
        print("\nDemo with synthetic text:")
        demo = transcribe_from_text(
            "Yaar maine abhi Coldplay ka ticket book kiya, I'm literally screaming!",
            language="hinglish",
        )
        print(f"  Transcript: {demo.transcript}")
        print(f"  Language:   {demo.language} (confidence: {demo.language_confidence})")
    else:
        result = transcribe(sys.argv[1])
        print(f"Transcript: {result.transcript}")
        print(f"Language:   {result.language} ({result.language_confidence:.2f})")
        print(f"Segments:   {len(result.segments)}")
