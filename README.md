# 🎙️ WhisperMe — Voice-First Emotional Social Network

> **An AI-powered voice platform that understands not just *what* you say, but *how* you feel.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: MVP](https://img.shields.io/badge/Status-MVP-orange.svg)](#)

---

## 📋 Overview

WhisperMe is a voice-first social network that captures, interprets, and connects users through the emotional texture of their voice. It uses state-of-the-art speech AI to understand emotion from both **what is said** (text semantics) and **how it is said** (vocal prosody), creating an emotionally-aware social experience.

### Key Features (MVP)

| Feature | Description |
|---|---|
| 🗣️ **Multilingual ASR** | Whisper-based transcription for English, Hindi, and Hinglish |
| 🎭 **Emotion Detection** | Multimodal (audio + text) 7-class mood classification |
| 🛡️ **Safety Classification** | 3-tier (safe/sensitive/risky) content safety with interventions |
| 📊 **Smart Recommendations** | Cold-start-friendly mood-aware feed ranking |
| 🌍 **Hinglish Support** | First-class support for code-switched Hindi-English |

---

## 🏗️ Project Structure

```
WhisperMe/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── config/
│   └── config.yaml                  # Pipeline configuration
├── data/
│   └── synthetic_dataset.csv        # 30-sample synthetic dataset (EN/HI/Hinglish)
├── docs/
│   └── research_note.md             # Full technical research note (5 pages)
├── src/
│   ├── __init__.py
│   ├── transcription.py             # Whisper ASR + Hinglish detection
│   ├── emotion_detector.py          # Audio + text emotion with late fusion
│   ├── safety_detector.py           # 3-tier safety classification
│   ├── recommender.py               # Hybrid cold-start recommendation engine
│   └── pipeline.py                  # End-to-end orchestration + evaluation
└── tests/
    ├── __init__.py
    └── test_pipeline.py             # 40+ unit and integration tests
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- ~2GB disk space (for ML models, downloaded on first run)

### 1. Setup

```bash
# Clone / navigate to project
cd WhisperMe

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies (core only, no GPU required)
pip install loguru numpy scipy scikit-learn pandas pyyaml pytest
```

> **Note:** The full `requirements.txt` includes Whisper and transformer models.
> For a quick demo without downloading large models, the above minimal install
> is sufficient — the pipeline gracefully falls back to keyword-based detection.

### 2. Run the Full Pipeline Demo

```bash
python -m src.pipeline
```

This will:
1. Process all 30 synthetic samples through transcription → emotion → safety
2. Print a formatted results table
3. Evaluate predictions against ground truth labels
4. Demonstrate the recommendation engine

### 3. Run Individual Modules

```bash
# Test emotion detection
python -m src.emotion_detector

# Test safety detection
python -m src.safety_detector

# Test recommendation engine
python -m src.recommender

# Test transcription (synthetic mode)
python -m src.transcription
```

### 4. Run Tests

```bash
# Run all tests
pytest tests/test_pipeline.py -v

# Run specific test categories
pytest tests/test_pipeline.py -v -k "TestSafety"
pytest tests/test_pipeline.py -v -k "TestRecommendation"
pytest tests/test_pipeline.py -v -k "TestEdgeCases"
```

---

## 🔬 Technical Architecture

### Processing Pipeline

```
Audio Upload
    │
    ▼
┌──────────────────┐
│  1. TRANSCRIPTION │  Whisper turbo → text + language detection
│     (ASR)         │  + Hinglish detection heuristic
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  2. EMOTION       │  Text: DistilRoBERTa + Hindi keyword fallback
│     DETECTION     │  Audio: librosa features + rule-based classifier
│                   │  Fusion: Weighted late fusion (0.55 audio + 0.45 text)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  3. SAFETY        │  Keyword patterns (EN + HI) + regex
│     SCREENING     │  Context-aware negation handling
│                   │  Optional NLU toxicity scoring
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  4. RECOMMEND     │  Mood similarity + language match
│     & STORE       │  + recency decay + diversity boost
└──────────────────┘
```

### Mood Taxonomy (7 classes)

| Mood | Emoji | Description |
|---|---|---|
| Happy | 😊 | Joy, gratitude, satisfaction |
| Sad | 😢 | Grief, loneliness, disappointment |
| Angry | 😠 | Frustration, annoyance, rage |
| Anxious | 😰 | Worry, nervousness, fear |
| Calm | 😌 | Peace, relaxation, serenity |
| Excited | 🤩 | Enthusiasm, anticipation, thrill |
| Neutral | 😐 | Flat affect, mundane, informational |

### Safety Levels

| Level | Emoji | Action |
|---|---|---|
| Safe 🟢 | No concerns | Normal flow |
| Sensitive 🟡 | Distress indicators | Display resources, empathetic UI |
| Risky 🔴 | Self-harm, violence, hate | Flag for review, show helplines |

---

## 📊 Synthetic Dataset

The `data/synthetic_dataset.csv` contains 30 hand-crafted samples:

| Metric | Count |
|---|---|
| Total samples | 30 |
| English | 14 |
| Hindi | 8 |
| Hinglish | 8 |
| Safe | 24 |
| Sensitive | 4 |
| Risky | 2 |
| Audio conditions | clean (27), noisy_background (1), reverb (1), clean (1) |

Each sample includes: `sample_id`, `language`, `mood_label`, `transcript`, `audio_condition`, `safety_level`, `label_reason`.

---

## 📈 Evaluation Metrics

| Component | Metric | MVP Target |
|---|---|---|
| Emotion Detection | Weighted F1 | > 0.65 |
| Emotion Detection | Top-2 Accuracy | > 0.80 |
| Safety Detection | Risky Recall | > 0.95 |
| Safety Detection | Risky Precision | > 0.70 |
| Recommendation | Feed Diversity (entropy) | > 0.6 |
| Latency | P95 per sample | < 8 seconds |

---

## 💰 Cost Estimates (Monthly)

| Tier | Daily Volume | Est. Cost |
|---|---|---|
| MVP | 1K whispers | ~$150 |
| Growth | 10K whispers | ~$500 |
| Scale | 100K whispers | ~$3,000 |

Cost per whisper: **~$0.0006** (GPU inference + storage)

---

## 🗺️ Roadmap

| Phase | Timeline | Highlights |
|---|---|---|
| **MVP** | Week 1 | This codebase — pipeline, dataset, tests |
| **v0.2** | Month 2 | Mobile app, user accounts, social graph |
| **v0.3** | Month 3 | Real-time voice rooms, emotion matching |
| **v0.4** | Month 4 | Speaker diarization, multi-speaker emotion |
| **v1.0** | Month 6 | 100K DAU, model distillation, edge inference |

---

## 🔒 Privacy & Ethics

- **No emotion-based advertising** — mood data never sold for ad targeting
- **Opt-out** — users can disable emotion detection entirely
- **Transparency** — detected mood shown to user with override option
- **Crisis response** — self-harm detection triggers helpline resources, never punitive action
- **Encryption** — AES-256 at rest, TLS 1.3 in transit
- **Right to delete** — full purge within 48 hours

---

## 📄 Documentation

- **[Research Note](docs/research_note.md)** — Full 5-page technical research document
- **[Synthetic Dataset](data/synthetic_dataset.csv)** — 30-sample labeled dataset
- **[Configuration](config/config.yaml)** — All pipeline parameters

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ASR | OpenAI Whisper (turbo) |
| Emotion (text) | DistilRoBERTa / Keyword fallback |
| Emotion (audio) | librosa features + rules |
| Safety | Regex patterns + optional toxic-bert |
| Recommendation | NumPy-based hybrid ranker |
| API (future) | FastAPI + Uvicorn |
| Database (future) | PostgreSQL + Redis |
| Storage (future) | S3 / Cloudflare R2 |

---

## 📝 License

MIT License — see LICENSE file for details.

---

<p align="center">
  Built with ❤️ and 🎙️ by the WhisperMe team
</p>
