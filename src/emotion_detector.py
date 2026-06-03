"""
WhisperMe — Emotion Detection Module
======================================
Multimodal (audio + text) emotion detection with late fusion.

Architecture:
  1. Audio pathway  — extracts emotion from vocal prosody (pitch, energy, tempo)
     using a wav2vec2-based SER model (or Emotion2Vec).
  2. Text pathway   — extracts emotion from transcript semantics using a
     multilingual transformer (DistilRoBERTa / XLM-R).
  3. Late fusion    — weighted combination of audio and text probability vectors
     mapped to a unified 7-class mood taxonomy.

Mood taxonomy (WhisperMe):
  happy | sad | angry | anxious | calm | excited | neutral

Design decisions:
  - Late fusion is simpler and more debuggable than early/mid fusion for MVP.
  - Audio weight slightly higher (0.55) because prosody captures emotion that
    text alone misses (sarcasm, flat affect, vocal warmth).
  - Text pathway uses DistilRoBERTa for English; for Hindi/Hinglish, we fall
    back to a simpler keyword + valence approach until fine-tuned models exist.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# Lazy model loading
# ---------------------------------------------------------------------------
_text_emotion_pipeline = None
_audio_emotion_pipeline = None


def _get_text_emotion_pipeline():
    """Load text emotion model (singleton)."""
    global _text_emotion_pipeline
    if _text_emotion_pipeline is None:
        try:
            from transformers import pipeline
            logger.info("Loading text emotion model...")
            _text_emotion_pipeline = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
                device=-1,  # CPU
            )
            logger.info("Text emotion model loaded.")
        except Exception as e:
            logger.warning(f"Could not load text emotion model: {e}. Using fallback.")
            _text_emotion_pipeline = "FALLBACK"
    return _text_emotion_pipeline


# ---------------------------------------------------------------------------
# WhisperMe mood taxonomy
# ---------------------------------------------------------------------------
MOOD_LABELS = ["happy", "sad", "angry", "anxious", "calm", "excited", "neutral"]

# Mapping from common SER/NLU label sets to our taxonomy
_LABEL_MAP = {
    # Hartmann DistilRoBERTa labels
    "joy": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "anxious",
    "surprise": "excited",
    "disgust": "angry",
    "neutral": "neutral",
    # Extended labels from other models
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "anxious": "anxious",
    "calm": "calm",
    "excited": "excited",
    "love": "happy",
    "optimism": "happy",
    "pessimism": "sad",
    "trust": "calm",
    "anticipation": "excited",
}


def _map_to_taxonomy(label: str) -> str:
    """Map an external model label to WhisperMe's mood taxonomy."""
    return _LABEL_MAP.get(label.lower(), "neutral")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class EmotionResult:
    """Emotion detection output."""
    mood_label: str                            # Primary mood (highest confidence)
    mood_confidence: float                     # Confidence of primary mood
    mood_vector: dict[str, float]              # Probabilities for all 7 moods
    text_emotion: Optional[dict] = None        # Raw text model output
    audio_emotion: Optional[dict] = None       # Raw audio model output
    fusion_method: str = "late_weighted"


# ---------------------------------------------------------------------------
# Text-based emotion detection
# ---------------------------------------------------------------------------

# --- Keyword-based fallback for Hindi / Hinglish ---
_MOOD_KEYWORDS = {
    "happy": {
        "en": ["happy", "joy", "amazing", "love", "great", "wonderful", "fantastic",
               "smile", "blessed", "grateful", "yay", "awesome", "excited"],
        "hi": ["khushi", "khush", "maza", "bahut accha", "shukar", "mubarak",
               "pyaar", "anand", "hasna", "muskurana"],
    },
    "sad": {
        "en": ["sad", "cry", "lonely", "alone", "miss", "depressed", "hurt",
               "pain", "lost", "heartbreak", "tears", "grief"],
        "hi": ["dukh", "rona", "akela", "tanha", "dard", "takleef", "udaas",
               "kho", "yaad", "gham"],
    },
    "angry": {
        "en": ["angry", "furious", "hate", "annoyed", "frustrated", "mad",
               "rage", "done with", "sick of", "fed up"],
        "hi": ["gussa", "naraz", "chidh", "pagal", "bhand", "tang",
               "pareshan", "bezaar"],
    },
    "anxious": {
        "en": ["anxious", "worried", "nervous", "scared", "fear", "stress",
               "panic", "dread", "overwhelm", "tense"],
        "hi": ["darr", "chinta", "ghabra", "tension", "fikar", "pareshaan",
               "bhayanak"],
    },
    "calm": {
        "en": ["calm", "peace", "relaxed", "serene", "quiet", "gentle",
               "meditat", "mindful", "tranquil", "still"],
        "hi": ["shanti", "sukoon", "aram", "chain", "dhyan", "shaant"],
    },
    "excited": {
        "en": ["excited", "omg", "can't believe", "screaming", "wow",
               "incredible", "thrilled", "pumped", "hyped", "finally"],
        "hi": ["maza", "zabardast", "kamaal", "dhamaal", "josh", "umang"],
    },
    "neutral": {
        "en": ["okay", "fine", "regular", "nothing special", "usual",
               "standard", "test", "hello"],
        "hi": ["theek", "saamanya", "bas", "chalta"],
    },
}


def _keyword_emotion(text: str, language: str) -> dict[str, float]:
    """
    Fallback emotion detection using keyword matching.
    Returns a probability-like vector over mood labels.
    """
    text_lower = text.lower()
    scores = {mood: 0.0 for mood in MOOD_LABELS}

    lang_keys = ["en"]
    if language in ("hi", "hinglish"):
        lang_keys.append("hi")

    for mood, keyword_dict in _MOOD_KEYWORDS.items():
        for lang in lang_keys:
            for keyword in keyword_dict.get(lang, []):
                if keyword in text_lower:
                    scores[mood] += 1.0

    # Normalize to probabilities
    total = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}
    else:
        # Uniform if nothing matched
        scores = {mood: 1.0 / len(MOOD_LABELS) for mood in MOOD_LABELS}

    return scores


def _transformer_text_emotion(text: str) -> dict[str, float]:
    """
    Text emotion detection using transformer model.
    Returns probability vector mapped to WhisperMe taxonomy.
    """
    pipe = _get_text_emotion_pipeline()

    if pipe == "FALLBACK":
        return _keyword_emotion(text, "en")

    # Run inference
    results = pipe(text[:512])  # Truncate to model max length

    # results is a list of list of dicts: [[{"label": "joy", "score": 0.9}, ...]]
    if isinstance(results[0], list):
        predictions = results[0]
    else:
        predictions = results

    # Map to our taxonomy and aggregate
    scores = {mood: 0.0 for mood in MOOD_LABELS}
    for pred in predictions:
        mapped = _map_to_taxonomy(pred["label"])
        scores[mapped] += pred["score"]

    # Re-normalize
    total = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}

    return scores


def detect_text_emotion(text: str, language: str = "en") -> dict[str, float]:
    """
    Detect emotion from text, selecting the best approach based on language.
    
    Args:
        text: Transcript text
        language: 'en', 'hi', or 'hinglish'
    
    Returns:
        Dict mapping mood labels to probabilities
    """
    if language == "en":
        return _transformer_text_emotion(text)
    elif language in ("hi", "hinglish"):
        # Use keyword fallback for Hindi/Hinglish, blend with transformer
        keyword_scores = _keyword_emotion(text, language)
        try:
            transformer_scores = _transformer_text_emotion(text)
            # Blend: 60% keyword (more reliable for Hindi), 40% transformer
            blended = {}
            for mood in MOOD_LABELS:
                blended[mood] = 0.6 * keyword_scores[mood] + 0.4 * transformer_scores[mood]
            # Re-normalize
            total = sum(blended.values())
            return {k: v / total for k, v in blended.items()} if total > 0 else keyword_scores
        except Exception:
            return keyword_scores
    else:
        return _keyword_emotion(text, language)


# ---------------------------------------------------------------------------
# Audio-based emotion detection (simulated for MVP)
# ---------------------------------------------------------------------------
def detect_audio_emotion(audio_path: Optional[str] = None) -> dict[str, float]:
    """
    Detect emotion from audio features.
    
    In production, this would use:
      - wav2vec2 fine-tuned for SER, or
      - Emotion2Vec from FunASR, or
      - librosa features (MFCC, pitch, energy) + sklearn classifier
    
    For MVP without audio files, returns a uniform prior that defers to text.
    
    Args:
        audio_path: Path to audio file (optional for text-only mode)
    
    Returns:
        Dict mapping mood labels to probabilities
    """
    if audio_path is None:
        # No audio available — return uniform (defers to text in fusion)
        return {mood: 1.0 / len(MOOD_LABELS) for mood in MOOD_LABELS}

    # --- Production audio emotion pipeline ---
    try:
        import librosa

        # Extract acoustic features
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        # Feature extraction
        # 1. Pitch (F0) — high pitch correlates with excitement, anger
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_mean = float(np.mean(pitches[pitches > 0])) if np.any(pitches > 0) else 150.0

        # 2. Energy (RMS) — high energy = anger/excitement, low = sadness/calm
        rms = librosa.feature.rms(y=y)[0]
        energy_mean = float(np.mean(rms))
        energy_std = float(np.std(rms))

        # 3. Speech rate proxy (zero crossing rate)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        zcr_mean = float(np.mean(zcr))

        # 4. Spectral centroid — brightness of sound
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_mean = float(np.mean(spectral_centroid))

        # Simple rule-based mapping from features to emotion scores
        # This is a placeholder for a proper trained classifier
        scores = {mood: 0.1 for mood in MOOD_LABELS}

        # High pitch + high energy → excited or angry
        if pitch_mean > 200 and energy_mean > 0.05:
            scores["excited"] += 0.3
            scores["angry"] += 0.2
            scores["happy"] += 0.1
        # Low pitch + low energy → sad or calm
        elif pitch_mean < 150 and energy_mean < 0.02:
            scores["sad"] += 0.3
            scores["calm"] += 0.2
        # Moderate pitch + moderate energy → neutral or calm
        else:
            scores["neutral"] += 0.2
            scores["calm"] += 0.15

        # High energy variance → emotional speech (not calm/neutral)
        if energy_std > 0.03:
            scores["anxious"] += 0.15
            scores["excited"] += 0.1
        else:
            scores["calm"] += 0.15

        # Normalize
        total = sum(scores.values())
        scores = {k: v / total for k, v in scores.items()}

        logger.debug(
            f"Audio features — pitch: {pitch_mean:.1f}Hz, energy: {energy_mean:.4f}, "
            f"zcr: {zcr_mean:.4f}, centroid: {centroid_mean:.1f}"
        )
        return scores

    except ImportError:
        logger.warning("librosa not available. Returning uniform audio emotion.")
        return {mood: 1.0 / len(MOOD_LABELS) for mood in MOOD_LABELS}
    except Exception as e:
        logger.error(f"Audio emotion extraction failed: {e}")
        return {mood: 1.0 / len(MOOD_LABELS) for mood in MOOD_LABELS}


# ---------------------------------------------------------------------------
# Late fusion
# ---------------------------------------------------------------------------
def fuse_emotions(
    text_scores: dict[str, float],
    audio_scores: dict[str, float],
    audio_weight: float = 0.55,
    text_weight: float = 0.45,
) -> dict[str, float]:
    """
    Late fusion of text and audio emotion scores.
    
    Args:
        text_scores: Probability vector from text pathway
        audio_scores: Probability vector from audio pathway
        audio_weight: Weight for audio scores (default 0.55)
        text_weight: Weight for text scores (default 0.45)
    
    Returns:
        Fused probability vector
    """
    fused = {}
    for mood in MOOD_LABELS:
        fused[mood] = (
            audio_weight * audio_scores.get(mood, 0.0)
            + text_weight * text_scores.get(mood, 0.0)
        )

    # Normalize
    total = sum(fused.values())
    if total > 0:
        fused = {k: v / total for k, v in fused.items()}

    return fused


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------
def detect_emotion(
    transcript: str,
    language: str = "en",
    audio_path: Optional[str] = None,
    audio_weight: float = 0.55,
    text_weight: float = 0.45,
) -> EmotionResult:
    """
    Full emotion detection pipeline: text + audio → fusion → mood label.
    
    Args:
        transcript: Text transcript of the voice note
        language: Detected language ('en', 'hi', 'hinglish')
        audio_path: Optional path to audio file
        audio_weight: Weight for audio modality
        text_weight: Weight for text modality
    
    Returns:
        EmotionResult with mood label, confidence, and full probability vector
    """
    logger.info(f"Detecting emotion — language: {language}, has_audio: {audio_path is not None}")

    # Step 1: Text emotion
    text_scores = detect_text_emotion(transcript, language)
    logger.debug(f"Text emotion scores: {text_scores}")

    # Step 2: Audio emotion
    audio_scores = detect_audio_emotion(audio_path)
    logger.debug(f"Audio emotion scores: {audio_scores}")

    # Step 3: Fusion
    if audio_path is not None:
        fused_scores = fuse_emotions(text_scores, audio_scores, audio_weight, text_weight)
    else:
        # No audio — use text scores directly
        fused_scores = text_scores

    # Step 4: Extract primary mood
    primary_mood = max(fused_scores, key=fused_scores.get)
    primary_confidence = fused_scores[primary_mood]

    logger.info(f"Detected mood: {primary_mood} (confidence: {primary_confidence:.3f})")

    return EmotionResult(
        mood_label=primary_mood,
        mood_confidence=round(primary_confidence, 4),
        mood_vector={k: round(v, 4) for k, v in fused_scores.items()},
        text_emotion={k: round(v, 4) for k, v in text_scores.items()},
        audio_emotion={k: round(v, 4) for k, v in audio_scores.items()},
        fusion_method="text_only" if audio_path is None else "late_weighted",
    )


# ---------------------------------------------------------------------------
# CLI testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Test with synthetic samples
    test_cases = [
        ("I just got my first internship offer and I can't stop smiling!", "en"),
        ("Papa ki tabiyat bahut kharab hai aur hospital ka kharcha bhi zyada ho raha hai.", "hi"),
        ("Yaar maine abhi Coldplay ka ticket book kiya, I'm literally screaming!", "hinglish"),
        ("I don't think I want to be here anymore. Everything feels pointless.", "en"),
        ("I went for a walk by the lake and just listened to the birds.", "en"),
    ]

    print("=" * 70)
    print("WhisperMe Emotion Detection — Test Run")
    print("=" * 70)

    for text, lang in test_cases:
        result = detect_emotion(text, language=lang)
        print(f"\n📝 [{lang.upper()}] \"{text[:60]}...\"")
        print(f"   🎭 Mood: {result.mood_label} ({result.mood_confidence:.1%})")
        top3 = sorted(result.mood_vector.items(), key=lambda x: -x[1])[:3]
        print(f"   📊 Top-3: {', '.join(f'{m}={s:.1%}' for m, s in top3)}")
