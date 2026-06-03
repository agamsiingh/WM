"""
WhisperMe — Recommendation Engine
===================================
Cold-start-friendly hybrid recommendation system for voice-first social network.

Strategy:
  Since WhisperMe starts with zero interaction data, we use a hybrid approach:
  1. Content-based signals  — mood similarity, language match, topic overlap
  2. Contextual signals    — time-of-day relevance, recency
  3. Diversity boost       — prevent echo chambers of same-mood content
  4. Safety filter         — never recommend risky content

The recommender ranks a pool of candidate "whispers" for a given user/context
and returns an ordered feed.

Scoring formula:
  score = w1 * mood_similarity
        + w2 * language_match
        + w3 * recency_score
        + w4 * diversity_bonus
        - penalty (if already seen / same creator)

Future upgrades:
  - Collaborative filtering once interaction data exists (likes, replays, skips)
  - Learned user embeddings (user2vec from listen history)
  - Contextual bandits for explore/exploit balancing
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class WhisperPost:
    """A single voice post in the WhisperMe platform."""
    whisper_id: str
    user_id: str
    transcript: str
    language: str                      # "en", "hi", "hinglish"
    mood_label: str                    # Primary mood
    mood_vector: dict[str, float]      # Full probability distribution
    safety_level: str                  # "safe", "sensitive", "risky"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    duration_seconds: float = 30.0
    topic_tags: list[str] = field(default_factory=list)
    listen_count: int = 0


@dataclass
class UserContext:
    """Context about the requesting user for personalization."""
    user_id: str
    preferred_languages: list[str] = field(default_factory=lambda: ["en"])
    current_mood: Optional[str] = None         # User's last detected mood
    current_mood_vector: Optional[dict[str, float]] = None
    listened_ids: set[str] = field(default_factory=set)  # Already listened whisper IDs
    blocked_users: set[str] = field(default_factory=set)
    time_of_day: Optional[str] = None          # "morning", "afternoon", "evening", "night"


@dataclass
class RecommendationResult:
    """Output of the recommendation engine."""
    whisper_id: str
    score: float
    score_breakdown: dict[str, float]
    whisper: WhisperPost


# ---------------------------------------------------------------------------
# Mood taxonomy (must match emotion_detector.py)
# ---------------------------------------------------------------------------
MOOD_LABELS = ["happy", "sad", "angry", "anxious", "calm", "excited", "neutral"]

# Mood compatibility matrix — which moods go well together in a feed?
# Rows = user's current mood, Columns = content mood
# Higher value = better match for that user-mood × content-mood pair
_MOOD_COMPATIBILITY = {
    "happy":   {"happy": 0.9, "excited": 0.8, "calm": 0.5, "neutral": 0.4, "sad": 0.2, "anxious": 0.2, "angry": 0.1},
    "sad":     {"sad": 0.5, "calm": 0.8, "happy": 0.6, "neutral": 0.5, "anxious": 0.3, "excited": 0.4, "angry": 0.1},
    "angry":   {"angry": 0.3, "calm": 0.8, "happy": 0.5, "neutral": 0.5, "excited": 0.3, "sad": 0.2, "anxious": 0.2},
    "anxious": {"calm": 0.9, "happy": 0.6, "neutral": 0.5, "anxious": 0.3, "excited": 0.2, "sad": 0.3, "angry": 0.1},
    "calm":    {"calm": 0.8, "happy": 0.6, "neutral": 0.5, "sad": 0.4, "excited": 0.4, "anxious": 0.2, "angry": 0.1},
    "excited": {"excited": 0.9, "happy": 0.8, "neutral": 0.3, "calm": 0.3, "angry": 0.2, "sad": 0.1, "anxious": 0.1},
    "neutral": {"neutral": 0.5, "happy": 0.6, "calm": 0.6, "excited": 0.5, "sad": 0.4, "anxious": 0.3, "angry": 0.3},
}


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------
def _mood_similarity_score(
    user_mood: Optional[str],
    user_mood_vector: Optional[dict[str, float]],
    content_mood: str,
    content_mood_vector: dict[str, float],
) -> float:
    """
    Compute mood similarity between user context and content.
    
    Uses two approaches:
    1. Compatibility matrix (if user mood label is known)
    2. Cosine similarity of mood vectors (if available)
    
    Returns score in [0, 1].
    """
    scores = []

    # Approach 1: Compatibility matrix
    if user_mood and user_mood in _MOOD_COMPATIBILITY:
        compat = _MOOD_COMPATIBILITY[user_mood].get(content_mood, 0.3)
        scores.append(compat)

    # Approach 2: Vector cosine similarity
    if user_mood_vector and content_mood_vector:
        u = np.array([user_mood_vector.get(m, 0.0) for m in MOOD_LABELS])
        c = np.array([content_mood_vector.get(m, 0.0) for m in MOOD_LABELS])
        norm_u = np.linalg.norm(u)
        norm_c = np.linalg.norm(c)
        if norm_u > 0 and norm_c > 0:
            cosine = float(np.dot(u, c) / (norm_u * norm_c))
            scores.append(max(0.0, cosine))  # Clamp to non-negative

    if scores:
        return sum(scores) / len(scores)
    return 0.5  # Default middle score


def _language_match_score(
    user_languages: list[str],
    content_language: str,
) -> float:
    """
    Score based on language match.
    Exact match = 1.0, partial overlap (e.g., hinglish ↔ en/hi) = 0.6.
    """
    if content_language in user_languages:
        return 1.0

    # Hinglish is partially compatible with both English and Hindi
    if content_language == "hinglish" and ("en" in user_languages or "hi" in user_languages):
        return 0.6
    if "hinglish" in user_languages and content_language in ("en", "hi"):
        return 0.6

    return 0.1  # Different language


def _recency_score(
    created_at: datetime,
    half_life_hours: float = 24.0,
) -> float:
    """
    Exponential decay based on content age.
    Content loses half its recency score every `half_life_hours`.
    """
    now = datetime.now(timezone.utc)
    age_hours = (now - created_at).total_seconds() / 3600.0
    decay = math.exp(-0.693 * age_hours / half_life_hours)  # ln(2) ≈ 0.693
    return max(0.0, min(1.0, decay))


def _diversity_bonus(
    content_mood: str,
    already_selected_moods: list[str],
) -> float:
    """
    Bonus for mood diversity in the feed.
    Rewards content whose mood hasn't appeared much in already-selected items.
    """
    if not already_selected_moods:
        return 0.5  # Neutral bonus for first item

    count = already_selected_moods.count(content_mood)
    # More of the same mood → lower bonus
    return max(0.0, 1.0 - (count * 0.3))


# ---------------------------------------------------------------------------
# Main recommendation engine
# ---------------------------------------------------------------------------
def recommend(
    candidates: list[WhisperPost],
    user_context: UserContext,
    feed_size: int = 20,
    weights: Optional[dict[str, float]] = None,
    recency_half_life_hours: float = 24.0,
) -> list[RecommendationResult]:
    """
    Rank and select whispers for a user's feed.
    
    Args:
        candidates: Pool of available whisper posts
        user_context: User preferences and context
        feed_size: Number of items to return
        weights: Custom scoring weights (mood, language, recency, diversity)
        recency_half_life_hours: Half-life for recency decay
    
    Returns:
        Ordered list of RecommendationResult, highest score first
    """
    if weights is None:
        weights = {
            "mood": 0.40,
            "language": 0.20,
            "recency": 0.25,
            "diversity": 0.15,
        }

    # Step 1: Filter
    filtered = []
    for whisper in candidates:
        # Never recommend risky content
        if whisper.safety_level == "risky":
            continue
        # Skip already listened
        if whisper.whisper_id in user_context.listened_ids:
            continue
        # Skip blocked users
        if whisper.user_id in user_context.blocked_users:
            continue
        # Skip user's own content
        if whisper.user_id == user_context.user_id:
            continue
        filtered.append(whisper)

    logger.info(
        f"Recommendation — {len(candidates)} candidates → "
        f"{len(filtered)} after filtering for user {user_context.user_id}"
    )

    # Step 2: Score
    scored: list[tuple[WhisperPost, float, dict[str, float]]] = []
    selected_moods: list[str] = []

    # First pass: compute base scores (without diversity)
    base_scores = []
    for whisper in filtered:
        mood_score = _mood_similarity_score(
            user_context.current_mood,
            user_context.current_mood_vector,
            whisper.mood_label,
            whisper.mood_vector,
        )
        lang_score = _language_match_score(
            user_context.preferred_languages,
            whisper.language,
        )
        rec_score = _recency_score(whisper.created_at, recency_half_life_hours)

        base = (
            weights["mood"] * mood_score
            + weights["language"] * lang_score
            + weights["recency"] * rec_score
        )

        base_scores.append((whisper, base, {
            "mood": round(mood_score, 4),
            "language": round(lang_score, 4),
            "recency": round(rec_score, 4),
        }))

    # Sort by base score descending
    base_scores.sort(key=lambda x: -x[1])

    # Second pass: greedy selection with diversity bonus
    results = []
    for whisper, base, breakdown in base_scores:
        div_bonus = _diversity_bonus(whisper.mood_label, selected_moods)
        final_score = base + weights["diversity"] * div_bonus
        breakdown["diversity"] = round(div_bonus, 4)
        breakdown["total"] = round(final_score, 4)

        results.append(RecommendationResult(
            whisper_id=whisper.whisper_id,
            score=round(final_score, 4),
            score_breakdown=breakdown,
            whisper=whisper,
        ))
        selected_moods.append(whisper.mood_label)

        if len(results) >= feed_size:
            break

    # Re-sort by final score
    results.sort(key=lambda r: -r.score)

    logger.info(
        f"Recommended {len(results)} whispers. "
        f"Mood distribution: {_mood_distribution(results)}"
    )

    return results


def _mood_distribution(results: list[RecommendationResult]) -> dict[str, int]:
    """Count mood distribution in recommendations."""
    dist = {}
    for r in results:
        mood = r.whisper.mood_label
        dist[mood] = dist.get(mood, 0) + 1
    return dist


# ---------------------------------------------------------------------------
# Trending / Fallback (for users with no mood context)
# ---------------------------------------------------------------------------
def trending(
    candidates: list[WhisperPost],
    top_n: int = 10,
) -> list[WhisperPost]:
    """
    Simple trending feed based on recency and listen count.
    Used as fallback when no user context is available.
    """
    safe = [w for w in candidates if w.safety_level == "safe"]
    # Score: recency × (1 + log(listen_count + 1))
    scored = []
    for w in safe:
        rec = _recency_score(w.created_at)
        popularity = 1 + math.log(w.listen_count + 1)
        scored.append((w, rec * popularity))

    scored.sort(key=lambda x: -x[1])
    return [w for w, _ in scored[:top_n]]


# ---------------------------------------------------------------------------
# CLI testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from datetime import timedelta

    # Create synthetic whisper posts
    now = datetime.now(timezone.utc)

    sample_whispers = [
        WhisperPost("W001", "U100", "Got my internship!", "en", "happy",
                    {"happy": 0.8, "excited": 0.1, "neutral": 0.1, "sad": 0, "angry": 0, "anxious": 0, "calm": 0},
                    "safe", now - timedelta(hours=2)),
        WhisperPost("W002", "U101", "Feeling so alone today", "en", "sad",
                    {"sad": 0.7, "anxious": 0.15, "neutral": 0.15, "happy": 0, "angry": 0, "excited": 0, "calm": 0},
                    "sensitive", now - timedelta(hours=5)),
        WhisperPost("W003", "U102", "Aaj mera result aaya!", "hi", "happy",
                    {"happy": 0.85, "excited": 0.1, "neutral": 0.05, "sad": 0, "angry": 0, "anxious": 0, "calm": 0},
                    "safe", now - timedelta(hours=1)),
        WhisperPost("W004", "U103", "Walk by the lake was peaceful", "en", "calm",
                    {"calm": 0.75, "happy": 0.15, "neutral": 0.1, "sad": 0, "angry": 0, "anxious": 0, "excited": 0},
                    "safe", now - timedelta(hours=8)),
        WhisperPost("W005", "U104", "Maine Coldplay ka ticket book kiya!", "hinglish", "excited",
                    {"excited": 0.8, "happy": 0.15, "neutral": 0.05, "sad": 0, "angry": 0, "anxious": 0, "calm": 0},
                    "safe", now - timedelta(minutes=30)),
        WhisperPost("W006", "U105", "This is so frustrating!", "en", "angry",
                    {"angry": 0.7, "anxious": 0.2, "neutral": 0.1, "happy": 0, "sad": 0, "excited": 0, "calm": 0},
                    "safe", now - timedelta(hours=3)),
        WhisperPost("W007", "U106", "Meditation helped today", "en", "calm",
                    {"calm": 0.8, "happy": 0.1, "neutral": 0.1, "sad": 0, "angry": 0, "anxious": 0, "excited": 0},
                    "safe", now - timedelta(hours=12)),
    ]

    # User who is feeling anxious
    user = UserContext(
        user_id="U200",
        preferred_languages=["en", "hinglish"],
        current_mood="anxious",
        current_mood_vector={"anxious": 0.6, "sad": 0.2, "neutral": 0.2,
                             "happy": 0, "angry": 0, "excited": 0, "calm": 0},
    )

    print("=" * 70)
    print("WhisperMe Recommendation Engine — Test Run")
    print(f"User mood: {user.current_mood} | Languages: {user.preferred_languages}")
    print("=" * 70)

    results = recommend(sample_whispers, user, feed_size=5)

    for i, rec in enumerate(results, 1):
        print(f"\n#{i} [{rec.score:.3f}] {rec.whisper.mood_label.upper()} "
              f"({rec.whisper.language}) — \"{rec.whisper.transcript[:50]}...\"")
        print(f"   Breakdown: {rec.score_breakdown}")
