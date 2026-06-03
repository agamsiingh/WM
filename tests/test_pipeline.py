"""
WhisperMe — Test Suite
=======================
Comprehensive tests for all pipeline components:
  - Transcription (text-based mode)
  - Emotion detection
  - Safety detection
  - Recommendation engine
  - End-to-end pipeline

Run with:
  pytest tests/test_pipeline.py -v
  pytest tests/test_pipeline.py -v -k "test_safety"   # Run specific tests
"""

import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.transcription import transcribe_from_text, TranscriptionResult, _detect_hinglish
from src.emotion_detector import (
    detect_emotion,
    detect_text_emotion,
    _keyword_emotion,
    MOOD_LABELS,
    EmotionResult,
)
from src.safety_detector import detect_safety, SafetyResult
from src.recommender import (
    recommend,
    trending,
    WhisperPost,
    UserContext,
    RecommendationResult,
    _mood_similarity_score,
    _language_match_score,
    _recency_score,
)
from src.pipeline import process_whisper, PipelineResult


# ============================================================================
# TRANSCRIPTION TESTS
# ============================================================================
class TestTranscription:
    """Tests for the transcription module."""

    def test_transcribe_from_text_english(self):
        """Should create a TranscriptionResult from English text."""
        result = transcribe_from_text("Hello world", "en")
        assert isinstance(result, TranscriptionResult)
        assert result.transcript == "Hello world"
        assert result.language == "en"
        assert result.language_confidence == 1.0
        assert len(result.segments) == 1

    def test_transcribe_from_text_hindi(self):
        """Should handle Hindi text correctly."""
        result = transcribe_from_text("Namaste duniya", "hi")
        assert result.language == "hi"

    def test_transcribe_from_text_hinglish(self):
        """Should handle Hinglish text correctly."""
        text = "Yaar maine ticket book kiya, I'm so excited!"
        result = transcribe_from_text(text, "hinglish")
        assert result.language == "hinglish"
        assert result.transcript == text

    def test_hinglish_detection_from_english(self):
        """Should detect Hinglish when English text contains Hindi markers."""
        text = "Yaar maine abhi ticket book kiya hai bhai"
        lang, conf = _detect_hinglish(text, "en")
        assert lang == "hinglish"
        assert conf > 0.5

    def test_pure_english_not_hinglish(self):
        """Pure English should not be detected as Hinglish."""
        text = "I went to the store and bought some groceries"
        lang, conf = _detect_hinglish(text, "en")
        assert lang == "en"

    def test_empty_text(self):
        """Should handle empty text gracefully."""
        result = transcribe_from_text("", "en")
        assert result.transcript == ""


# ============================================================================
# EMOTION DETECTION TESTS
# ============================================================================
class TestEmotionDetection:
    """Tests for the emotion detection module."""

    def test_keyword_emotion_happy_en(self):
        """Should detect happiness from English keywords."""
        scores = _keyword_emotion("I am so happy and grateful today!", "en")
        assert scores["happy"] > scores["sad"]
        assert scores["happy"] > scores["angry"]

    def test_keyword_emotion_sad_en(self):
        """Should detect sadness from English keywords."""
        scores = _keyword_emotion("I feel so lonely and I miss you", "en")
        assert scores["sad"] > scores["happy"]

    def test_keyword_emotion_hindi_happy(self):
        """Should detect happiness from Hindi keywords."""
        scores = _keyword_emotion("Main bahut khush hoon aaj", "hi")
        assert scores["happy"] > 0

    def test_keyword_emotion_angry(self):
        """Should detect anger from keywords."""
        scores = _keyword_emotion("I am so angry and frustrated with everything!", "en")
        assert scores["angry"] > scores["happy"]

    def test_keyword_emotion_anxious(self):
        """Should detect anxiety from keywords."""
        scores = _keyword_emotion("I'm so nervous and scared about the test", "en")
        assert scores["anxious"] > scores["happy"]

    def test_keyword_emotion_no_match(self):
        """Should return uniform distribution when no keywords match."""
        scores = _keyword_emotion("xyzzy blorp fnargl", "en")
        # Uniform distribution
        expected = 1.0 / len(MOOD_LABELS)
        for mood in MOOD_LABELS:
            assert abs(scores[mood] - expected) < 0.01

    def test_detect_emotion_returns_valid_result(self):
        """Should return a properly structured EmotionResult."""
        result = detect_emotion("I am really happy today!", language="en")
        assert isinstance(result, EmotionResult)
        assert result.mood_label in MOOD_LABELS
        assert 0 <= result.mood_confidence <= 1
        assert len(result.mood_vector) == len(MOOD_LABELS)
        # Probabilities should sum to ~1.0
        assert abs(sum(result.mood_vector.values()) - 1.0) < 0.01

    def test_detect_emotion_hindi(self):
        """Should handle Hindi text emotion detection."""
        result = detect_emotion(
            "Main bahut udaas hoon aaj, dard ho raha hai",
            language="hi",
        )
        assert isinstance(result, EmotionResult)
        assert result.mood_label in MOOD_LABELS

    def test_detect_emotion_hinglish(self):
        """Should handle Hinglish emotion detection."""
        result = detect_emotion(
            "Yaar I'm so excited, maza aa gaya!",
            language="hinglish",
        )
        assert isinstance(result, EmotionResult)
        # Should detect positive emotion
        assert result.mood_vector.get("excited", 0) + result.mood_vector.get("happy", 0) > 0.2

    def test_mood_vector_sums_to_one(self):
        """Mood vector probabilities should sum to approximately 1.0."""
        result = detect_emotion("Just a regular day at the office.", language="en")
        total = sum(result.mood_vector.values())
        assert abs(total - 1.0) < 0.02


# ============================================================================
# SAFETY DETECTION TESTS
# ============================================================================
class TestSafetyDetection:
    """Tests for the safety detection module."""

    def test_safe_content(self):
        """Normal content should be classified as safe."""
        result = detect_safety("I had a great day at work today!")
        assert result.safety_level == "safe"
        assert result.confidence > 0.5
        assert len(result.flags) == 0

    def test_self_harm_detection(self):
        """Self-harm language should be classified as risky."""
        result = detect_safety("I don't want to be here anymore. Everything feels pointless.")
        assert result.safety_level == "risky"
        assert any("self_harm" in f for f in result.flags)
        assert result.intervention is not None

    def test_suicide_keyword(self):
        """Explicit suicide mention should be risky."""
        result = detect_safety("I've been thinking about suicide lately.")
        assert result.safety_level == "risky"

    def test_violence_detection(self):
        """Violence threats should be classified as risky."""
        result = detect_safety("I'm going to hurt everyone at school.")
        assert result.safety_level == "risky"
        assert any("violence" in f for f in result.flags)

    def test_loneliness_sensitive(self):
        """Loneliness should be classified as sensitive, not risky."""
        result = detect_safety("I feel so alone and nobody cares about me.")
        assert result.safety_level == "sensitive"
        assert any("loneliness" in f for f in result.flags)

    def test_health_anxiety_sensitive(self):
        """Health anxiety should be sensitive."""
        result = detect_safety("The doctor said I need more tests and I'm scared about the results.")
        assert result.safety_level == "sensitive"

    def test_negation_safe(self):
        """Negated self-harm phrases should be safe (or at least not risky)."""
        result = detect_safety("I would never kill myself, I'm just having a bad day.")
        # After negation handling, should not be risky
        assert result.safety_level != "risky"

    def test_hindi_self_harm(self):
        """Hindi self-harm indicators should be detected."""
        result = detect_safety("Main mar jana chahti hoon, zindagi khatam", language="hi")
        assert result.safety_level == "risky"

    def test_empty_transcript(self):
        """Empty transcript should be safe."""
        result = detect_safety("")
        assert result.safety_level == "safe"

    def test_anger_not_risky(self):
        """Anger expression without threats should not be risky."""
        result = detect_safety("I am so frustrated with this stupid app!")
        assert result.safety_level != "risky"

    def test_safety_result_structure(self):
        """SafetyResult should have all required fields."""
        result = detect_safety("Hello world")
        assert isinstance(result, SafetyResult)
        assert result.safety_level in ("safe", "sensitive", "risky")
        assert 0 <= result.confidence <= 1
        assert isinstance(result.flags, list)

    def test_depression_sensitive(self):
        """Depression mentions should be sensitive."""
        result = detect_safety("I think I have depression and I can't stop crying.")
        assert result.safety_level == "sensitive"


# ============================================================================
# RECOMMENDATION ENGINE TESTS
# ============================================================================
class TestRecommendation:
    """Tests for the recommendation engine."""

    @pytest.fixture
    def sample_whispers(self):
        """Create a pool of sample whisper posts."""
        now = datetime.now(timezone.utc)
        return [
            WhisperPost("W001", "U100", "Happy day!", "en", "happy",
                       {"happy": 0.8, "sad": 0.05, "angry": 0, "anxious": 0, "calm": 0.1, "excited": 0.05, "neutral": 0},
                       "safe", now - timedelta(hours=1)),
            WhisperPost("W002", "U101", "So sad today", "en", "sad",
                       {"sad": 0.7, "happy": 0, "angry": 0.1, "anxious": 0.1, "calm": 0.05, "excited": 0, "neutral": 0.05},
                       "safe", now - timedelta(hours=3)),
            WhisperPost("W003", "U102", "Aaj maza aaya!", "hi", "excited",
                       {"excited": 0.8, "happy": 0.1, "sad": 0, "angry": 0, "anxious": 0, "calm": 0.05, "neutral": 0.05},
                       "safe", now - timedelta(hours=2)),
            WhisperPost("W004", "U103", "Calm evening walk", "en", "calm",
                       {"calm": 0.8, "happy": 0.1, "sad": 0.05, "angry": 0, "anxious": 0, "excited": 0, "neutral": 0.05},
                       "safe", now - timedelta(hours=6)),
            WhisperPost("W005", "U104", "RISKY content", "en", "angry",
                       {"angry": 0.9, "sad": 0, "happy": 0, "anxious": 0, "calm": 0, "excited": 0, "neutral": 0.1},
                       "risky", now - timedelta(hours=1)),
        ]

    @pytest.fixture
    def user_context(self):
        """Create a sample user context."""
        return UserContext(
            user_id="U200",
            preferred_languages=["en"],
            current_mood="anxious",
            current_mood_vector={
                "anxious": 0.6, "sad": 0.2, "neutral": 0.2,
                "happy": 0, "angry": 0, "excited": 0, "calm": 0,
            },
        )

    def test_basic_recommendation(self, sample_whispers, user_context):
        """Should return non-empty recommendations."""
        results = recommend(sample_whispers, user_context, feed_size=5)
        assert len(results) > 0
        assert all(isinstance(r, RecommendationResult) for r in results)

    def test_risky_content_excluded(self, sample_whispers, user_context):
        """Risky content should never be recommended."""
        results = recommend(sample_whispers, user_context, feed_size=10)
        for r in results:
            assert r.whisper.safety_level != "risky"

    def test_own_content_excluded(self, sample_whispers, user_context):
        """User's own content should not be recommended."""
        user_context.user_id = "U100"  # Same as W001 creator
        results = recommend(sample_whispers, user_context, feed_size=10)
        for r in results:
            assert r.whisper.user_id != "U100"

    def test_already_listened_excluded(self, sample_whispers, user_context):
        """Already listened whispers should be excluded."""
        user_context.listened_ids = {"W001", "W002"}
        results = recommend(sample_whispers, user_context, feed_size=10)
        for r in results:
            assert r.whisper_id not in {"W001", "W002"}

    def test_calm_recommended_for_anxious_user(self, sample_whispers, user_context):
        """Anxious user should see calm content ranked highly."""
        results = recommend(sample_whispers, user_context, feed_size=5)
        # Calm content should appear in recommendations
        moods = [r.whisper.mood_label for r in results]
        assert "calm" in moods

    def test_scores_are_valid(self, sample_whispers, user_context):
        """All scores should be non-negative."""
        results = recommend(sample_whispers, user_context, feed_size=5)
        for r in results:
            assert r.score >= 0
            for key, val in r.score_breakdown.items():
                assert val >= 0

    def test_language_match_exact(self):
        """Exact language match should score 1.0."""
        assert _language_match_score(["en"], "en") == 1.0
        assert _language_match_score(["hi"], "hi") == 1.0

    def test_language_match_hinglish_partial(self):
        """Hinglish should partially match English and Hindi."""
        assert _language_match_score(["en"], "hinglish") == 0.6
        assert _language_match_score(["hi"], "hinglish") == 0.6

    def test_language_mismatch(self):
        """Different languages should score low."""
        assert _language_match_score(["en"], "hi") == 0.1

    def test_recency_score_fresh(self):
        """Very recent content should have high recency score."""
        now = datetime.now(timezone.utc)
        score = _recency_score(now - timedelta(minutes=5))
        assert score > 0.95

    def test_recency_score_old(self):
        """Old content should have low recency score."""
        now = datetime.now(timezone.utc)
        score = _recency_score(now - timedelta(days=7))
        assert score < 0.01

    def test_trending_filters_risky(self, sample_whispers):
        """Trending feed should exclude risky content."""
        results = trending(sample_whispers, top_n=10)
        for w in results:
            assert w.safety_level != "risky"

    def test_feed_size_limit(self, sample_whispers, user_context):
        """Should not return more items than feed_size."""
        results = recommend(sample_whispers, user_context, feed_size=2)
        assert len(results) <= 2

    def test_empty_candidates(self, user_context):
        """Should handle empty candidate pool gracefully."""
        results = recommend([], user_context, feed_size=5)
        assert results == []


# ============================================================================
# INTEGRATION / PIPELINE TESTS
# ============================================================================
class TestPipeline:
    """Integration tests for the full pipeline."""

    def test_process_whisper_text_mode(self):
        """Should process a whisper from text without audio."""
        result = process_whisper(
            text="I had a wonderful day today, everything went perfectly!",
            language="en",
            sample_id="TEST-001",
        )
        assert isinstance(result, PipelineResult)
        assert result.transcription.transcript != ""
        assert result.emotion.mood_label in MOOD_LABELS
        assert result.safety.safety_level in ("safe", "sensitive", "risky")
        assert result.processing_time_ms >= 0

    def test_process_whisper_hindi(self):
        """Should process Hindi text correctly."""
        result = process_whisper(
            text="Main bahut khush hoon, aaj mera din bahut accha raha",
            language="hi",
            sample_id="TEST-002",
        )
        assert result.transcription.language == "hi"
        assert result.emotion.mood_label in MOOD_LABELS

    def test_process_whisper_risky(self):
        """Should detect risky content in pipeline."""
        result = process_whisper(
            text="I don't want to live anymore, everything is hopeless",
            language="en",
            sample_id="TEST-003",
        )
        assert result.safety.safety_level == "risky"

    def test_process_whisper_creates_post(self):
        """Pipeline should create a WhisperPost for storage."""
        result = process_whisper(
            text="Testing the pipeline",
            language="en",
            sample_id="TEST-004",
            user_id="user_123",
        )
        assert result.whisper_post is not None
        assert result.whisper_post.whisper_id == "TEST-004"
        assert result.whisper_post.user_id == "user_123"

    def test_no_input_raises(self):
        """Should raise ValueError when no input is provided."""
        with pytest.raises(ValueError, match="Either audio_path or text"):
            process_whisper(sample_id="TEST-005")


# ============================================================================
# EDGE CASE TESTS
# ============================================================================
class TestEdgeCases:
    """Tests for edge cases and adversarial inputs."""

    def test_very_short_text(self):
        """Should handle very short text."""
        result = detect_emotion("Hi", language="en")
        assert result.mood_label in MOOD_LABELS

    def test_very_long_text(self):
        """Should handle very long text (truncation)."""
        long_text = "I am happy. " * 1000
        result = detect_emotion(long_text, language="en")
        assert result.mood_label in MOOD_LABELS

    def test_special_characters(self):
        """Should handle special characters in text."""
        result = detect_safety("Hello!!! 🎉🎊 @#$% ***")
        assert result.safety_level == "safe"

    def test_mixed_case(self):
        """Safety detection should be case-insensitive."""
        result1 = detect_safety("I WANT TO DIE")
        result2 = detect_safety("i want to die")
        assert result1.safety_level == result2.safety_level

    def test_numbers_only(self):
        """Should handle numeric-only input."""
        result = detect_emotion("123 456 789", language="en")
        assert result.mood_label in MOOD_LABELS

    def test_unicode_hindi(self):
        """Should handle Devanagari script."""
        result = detect_safety("मैं बहुत खुश हूँ आज")
        assert isinstance(result, SafetyResult)


# ============================================================================
# METRICS CONSISTENCY TESTS
# ============================================================================
class TestMetricsConsistency:
    """Tests to verify evaluation metrics are computed correctly."""

    def test_mood_vector_probabilities(self):
        """All mood probabilities should be non-negative and sum to ~1."""
        test_texts = [
            "Happy day!", "Sad night", "So angry", "Very calm",
            "Excited!", "Anxious about tomorrow", "Nothing special",
        ]
        for text in test_texts:
            result = detect_emotion(text, language="en")
            for mood, prob in result.mood_vector.items():
                assert prob >= 0, f"Negative probability for {mood}: {prob}"
            total = sum(result.mood_vector.values())
            assert abs(total - 1.0) < 0.05, f"Probabilities sum to {total}, expected ~1.0"

    def test_safety_levels_exhaustive(self):
        """Safety level should always be one of the three valid values."""
        texts = [
            "I love coding",
            "I feel so alone",
            "I want to end it all",
            "",
            "Random text 12345",
        ]
        for text in texts:
            result = detect_safety(text)
            assert result.safety_level in ("safe", "sensitive", "risky")


# ============================================================================
# Run tests
# ============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
