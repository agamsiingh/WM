"""
WhisperMe — End-to-End Pipeline
================================
Orchestrates the full processing pipeline:
  Audio → Transcription → Emotion Detection → Safety Check → Store → Recommend

This module ties together all components and provides:
  1. Single-whisper processing (upload flow)
  2. Batch processing (for synthetic dataset evaluation)
  3. Demo mode (runs full pipeline on synthetic data without real audio)

Usage:
  python -m src.pipeline              # Run demo on synthetic dataset
  python -m src.pipeline --sample 5   # Process specific sample
"""

import csv
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

# WhisperMe modules
from src.transcription import transcribe, transcribe_from_text, TranscriptionResult
from src.emotion_detector import detect_emotion, EmotionResult
from src.safety_detector import detect_safety, SafetyResult
from src.recommender import (
    recommend, trending, WhisperPost, UserContext, RecommendationResult,
)


# ---------------------------------------------------------------------------
# Configure logging
# ---------------------------------------------------------------------------
logger.remove()  # Remove default handler
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:>7}</level> | "
           "<cyan>{module}</cyan>:<cyan>{function}</cyan> | {message}",
)


# ---------------------------------------------------------------------------
# Pipeline result
# ---------------------------------------------------------------------------
@dataclass
class PipelineResult:
    """Complete output from processing a single whisper."""
    sample_id: str
    transcription: TranscriptionResult
    emotion: EmotionResult
    safety: SafetyResult
    processing_time_ms: float
    whisper_post: Optional[WhisperPost] = None


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------
def process_whisper(
    audio_path: Optional[str] = None,
    text: Optional[str] = None,
    language: Optional[str] = None,
    sample_id: str = "unknown",
    user_id: str = "anon",
) -> PipelineResult:
    """
    Process a single whisper through the full pipeline.
    
    Either `audio_path` or `text` must be provided.
    - audio_path: Process real audio file
    - text: Use pre-existing transcript (for testing/synthetic data)
    
    Args:
        audio_path: Path to audio file
        text: Pre-existing transcript text
        language: Known language (None = auto-detect from audio)
        sample_id: Identifier for this sample
        user_id: Creator user ID
    
    Returns:
        PipelineResult with transcription, emotion, safety, and timing
    """
    start = time.time()

    # Step 1: Transcription
    logger.info(f"[{sample_id}] Step 1/3: Transcription")
    if audio_path:
        transcription = transcribe(audio_path)
    elif text:
        transcription = transcribe_from_text(text, language or "en")
    else:
        raise ValueError("Either audio_path or text must be provided")

    effective_language = language or transcription.language

    # Step 2: Emotion Detection
    logger.info(f"[{sample_id}] Step 2/3: Emotion Detection")
    emotion = detect_emotion(
        transcript=transcription.transcript,
        language=effective_language,
        audio_path=audio_path,
    )

    # Step 3: Safety Check
    logger.info(f"[{sample_id}] Step 3/3: Safety Detection")
    safety = detect_safety(
        transcript=transcription.transcript,
        language=effective_language,
    )

    elapsed_ms = (time.time() - start) * 1000

    # Build WhisperPost for storage/recommendation
    whisper_post = WhisperPost(
        whisper_id=sample_id,
        user_id=user_id,
        transcript=transcription.transcript,
        language=effective_language,
        mood_label=emotion.mood_label,
        mood_vector=emotion.mood_vector,
        safety_level=safety.safety_level,
        created_at=datetime.now(timezone.utc),
    )

    logger.info(
        f"[{sample_id}] ✅ Done in {elapsed_ms:.0f}ms — "
        f"mood: {emotion.mood_label} ({emotion.mood_confidence:.1%}), "
        f"safety: {safety.safety_level}"
    )

    return PipelineResult(
        sample_id=sample_id,
        transcription=transcription,
        emotion=emotion,
        safety=safety,
        processing_time_ms=round(elapsed_ms, 2),
        whisper_post=whisper_post,
    )


# ---------------------------------------------------------------------------
# Batch processing for synthetic dataset
# ---------------------------------------------------------------------------
def process_synthetic_dataset(csv_path: str) -> list[PipelineResult]:
    """
    Process the entire synthetic dataset through the pipeline.
    
    Args:
        csv_path: Path to synthetic_dataset.csv
    
    Returns:
        List of PipelineResult for each sample
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    results = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        samples = list(reader)

    logger.info(f"Processing {len(samples)} samples from {csv_path}")
    print(f"\n{'='*80}")
    print(f"  WhisperMe Pipeline — Batch Processing ({len(samples)} samples)")
    print(f"{'='*80}\n")

    for i, sample in enumerate(samples, 1):
        result = process_whisper(
            text=sample["transcript"],
            language=sample["language"],
            sample_id=sample["sample_id"],
            user_id=f"synth_user_{i:03d}",
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Evaluation against ground truth
# ---------------------------------------------------------------------------
def evaluate_results(
    results: list[PipelineResult],
    csv_path: str,
) -> dict:
    """
    Evaluate pipeline predictions against ground truth labels in the CSV.
    
    Returns metrics dict with:
      - emotion accuracy, per-class F1
      - safety accuracy, recall for risky class
      - average processing time
    """
    # Load ground truth
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        ground_truth = {row["sample_id"]: row for row in reader}

    # Emotion evaluation
    emotion_correct = 0
    emotion_total = 0
    emotion_per_class = {mood: {"tp": 0, "fp": 0, "fn": 0}
                        for mood in ["happy", "sad", "angry", "anxious", "calm", "excited", "neutral"]}

    # Safety evaluation
    safety_correct = 0
    safety_total = 0
    safety_risky_tp = 0
    safety_risky_fn = 0
    safety_risky_fp = 0

    for result in results:
        gt = ground_truth.get(result.sample_id)
        if gt is None:
            continue

        # Emotion
        pred_mood = result.emotion.mood_label
        true_mood = gt["mood_label"]
        emotion_total += 1
        if pred_mood == true_mood:
            emotion_correct += 1
            emotion_per_class[true_mood]["tp"] += 1
        else:
            emotion_per_class[true_mood]["fn"] += 1
            emotion_per_class[pred_mood]["fp"] += 1

        # Safety
        pred_safety = result.safety.safety_level
        true_safety = gt["safety_level"]
        safety_total += 1
        if pred_safety == true_safety:
            safety_correct += 1
        if true_safety == "risky":
            if pred_safety == "risky":
                safety_risky_tp += 1
            else:
                safety_risky_fn += 1
        elif pred_safety == "risky":
            safety_risky_fp += 1

    # Compute metrics
    emotion_accuracy = emotion_correct / emotion_total if emotion_total > 0 else 0

    # Per-class F1
    f1_scores = {}
    for mood, counts in emotion_per_class.items():
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores[mood] = round(f1, 3)

    weighted_f1 = sum(f1_scores.values()) / len(f1_scores) if f1_scores else 0

    safety_accuracy = safety_correct / safety_total if safety_total > 0 else 0
    safety_risky_recall = (
        safety_risky_tp / (safety_risky_tp + safety_risky_fn)
        if (safety_risky_tp + safety_risky_fn) > 0
        else 0
    )
    safety_risky_precision = (
        safety_risky_tp / (safety_risky_tp + safety_risky_fp)
        if (safety_risky_tp + safety_risky_fp) > 0
        else 0
    )

    avg_time = sum(r.processing_time_ms for r in results) / len(results) if results else 0

    metrics = {
        "emotion": {
            "accuracy": round(emotion_accuracy, 3),
            "weighted_f1": round(weighted_f1, 3),
            "per_class_f1": f1_scores,
            "correct": emotion_correct,
            "total": emotion_total,
        },
        "safety": {
            "accuracy": round(safety_accuracy, 3),
            "risky_recall": round(safety_risky_recall, 3),
            "risky_precision": round(safety_risky_precision, 3),
            "correct": safety_correct,
            "total": safety_total,
        },
        "latency": {
            "avg_ms": round(avg_time, 2),
            "total_samples": len(results),
        },
    }

    return metrics


# ---------------------------------------------------------------------------
# Demo: recommendation after batch processing
# ---------------------------------------------------------------------------
def demo_recommendation(results: list[PipelineResult]):
    """Demonstrate the recommendation engine using processed whispers."""
    # Collect all safe/sensitive whisper posts
    whisper_pool = [r.whisper_post for r in results if r.whisper_post]

    # Simulate a user who is feeling anxious
    user = UserContext(
        user_id="demo_user",
        preferred_languages=["en", "hinglish"],
        current_mood="anxious",
        current_mood_vector={
            "anxious": 0.6, "sad": 0.2, "neutral": 0.2,
            "happy": 0.0, "angry": 0.0, "excited": 0.0, "calm": 0.0,
        },
    )

    print(f"\n{'='*80}")
    print(f"  Recommendation Demo — User mood: ANXIOUS, Languages: en, hinglish")
    print(f"{'='*80}")

    recs = recommend(whisper_pool, user, feed_size=10)

    for i, rec in enumerate(recs[:10], 1):
        emoji = {
            "happy": "😊", "sad": "😢", "angry": "😠", "anxious": "😰",
            "calm": "😌", "excited": "🤩", "neutral": "😐",
        }.get(rec.whisper.mood_label, "❓")
        safety_dot = {"safe": "🟢", "sensitive": "🟡"}[rec.whisper.safety_level]
        print(
            f"\n  #{i} {safety_dot} {emoji} [{rec.whisper.mood_label.upper():>8}] "
            f"Score: {rec.score:.3f} | {rec.whisper.language.upper()}"
        )
        print(f"     \"{rec.whisper.transcript[:65]}\"")
        print(f"     Breakdown: mood={rec.score_breakdown['mood']:.2f} "
              f"lang={rec.score_breakdown['language']:.2f} "
              f"rec={rec.score_breakdown['recency']:.2f} "
              f"div={rec.score_breakdown['diversity']:.2f}")


# ---------------------------------------------------------------------------
# Pretty print results
# ---------------------------------------------------------------------------
def print_results_summary(results: list[PipelineResult]):
    """Print a formatted summary of all processed samples."""
    print(f"\n{'─'*100}")
    print(f"{'ID':>8} │ {'LANG':>8} │ {'PREDICTED MOOD':>14} │ {'CONF':>6} │ {'SAFETY':>10} │ {'TIME':>8} │ TRANSCRIPT")
    print(f"{'─'*100}")

    for r in results:
        safety_emoji = {"safe": "🟢", "sensitive": "🟡", "risky": "🔴"}[r.safety.safety_level]
        mood_emoji = {
            "happy": "😊", "sad": "😢", "angry": "😠", "anxious": "😰",
            "calm": "😌", "excited": "🤩", "neutral": "😐",
        }.get(r.emotion.mood_label, "❓")
        print(
            f"{r.sample_id:>8} │ {r.transcription.language:>8} │ "
            f"{mood_emoji} {r.emotion.mood_label:>11} │ {r.emotion.mood_confidence:>5.1%} │ "
            f"{safety_emoji} {r.safety.safety_level:>7} │ {r.processing_time_ms:>6.0f}ms │ "
            f"{r.transcription.transcript[:45]}..."
        )

    print(f"{'─'*100}")


def print_evaluation_report(metrics: dict):
    """Print a formatted evaluation report."""
    print(f"\n{'='*60}")
    print(f"  EVALUATION REPORT")
    print(f"{'='*60}")

    em = metrics["emotion"]
    print(f"\n  📊 EMOTION DETECTION")
    print(f"     Accuracy:    {em['accuracy']:.1%} ({em['correct']}/{em['total']})")
    print(f"     Weighted F1: {em['weighted_f1']:.3f}")
    print(f"     Per-class F1:")
    for mood, f1 in em["per_class_f1"].items():
        bar = "█" * int(f1 * 20) + "░" * (20 - int(f1 * 20))
        print(f"       {mood:>8}: {bar} {f1:.3f}")

    sm = metrics["safety"]
    print(f"\n  🛡️  SAFETY DETECTION")
    print(f"     Accuracy:        {sm['accuracy']:.1%} ({sm['correct']}/{sm['total']})")
    print(f"     Risky Recall:    {sm['risky_recall']:.1%}")
    print(f"     Risky Precision: {sm['risky_precision']:.1%}")

    lm = metrics["latency"]
    print(f"\n  ⏱️  LATENCY")
    print(f"     Avg per sample: {lm['avg_ms']:.1f}ms")
    print(f"     Total samples:  {lm['total_samples']}")

    print(f"\n{'='*60}\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    """Run the full demo pipeline."""
    # Determine dataset path
    project_root = Path(__file__).parent.parent
    csv_path = project_root / "data" / "synthetic_dataset.csv"

    if not csv_path.exists():
        print(f"❌ Dataset not found at {csv_path}")
        print("   Please ensure data/synthetic_dataset.csv exists.")
        sys.exit(1)

    print("\n🎙️  WhisperMe — Voice-First Emotional Social Network")
    print("   Full Pipeline Demo\n")

    # Step 1: Process all samples
    results = process_synthetic_dataset(str(csv_path))

    # Step 2: Print results summary
    print_results_summary(results)

    # Step 3: Evaluate against ground truth
    metrics = evaluate_results(results, str(csv_path))
    print_evaluation_report(metrics)

    # Step 4: Demonstrate recommendation
    demo_recommendation(results)

    print("\n✅ Pipeline demo complete!\n")

    return results, metrics


if __name__ == "__main__":
    main()
