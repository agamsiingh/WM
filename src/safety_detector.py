"""
WhisperMe — Safety Detection Module
=====================================
Three-tier content safety classification: safe / sensitive / risky.

Approach (MVP):
  1. Keyword matching — fast first-pass for known harmful phrases
  2. Pattern matching — regex-based detection for nuanced patterns
  3. NLU classification — transformer-based toxicity scoring (optional)
  4. Context-aware rules — reduce false positives from keywords in safe contexts

Tier definitions:
  - SAFE:      No concerning content detected
  - SENSITIVE: Content that may indicate distress but is not immediately harmful
               (loneliness, grief, health anxiety). Triggers soft intervention
               (resource display, empathetic UI).
  - RISKY:     Content indicating potential self-harm, violence, hate speech,
               or illegal activity. Triggers review queue + resource display.

Design decisions:
  - Keyword approach prioritizes RECALL over precision for risky content
    (better to over-flag than miss genuine crisis).
  - Hindi/Hinglish keywords included for Indian market.
  - Context negation (e.g., "I don't want to kill" vs "I want to kill")
    handled with simple look-behind patterns.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class SafetyResult:
    """Safety classification output."""
    safety_level: str              # "safe", "sensitive", "risky"
    confidence: float              # 0.0 to 1.0
    flags: list[str] = field(default_factory=list)  # Triggered safety flags
    intervention: Optional[str] = None  # Suggested intervention action
    details: str = ""              # Human-readable explanation


# ---------------------------------------------------------------------------
# Keyword & pattern dictionaries
# ---------------------------------------------------------------------------

# RISKY — Immediate concern patterns
_RISKY_PATTERNS = {
    "self_harm": {
        "patterns": [
            r"\b(?:want|going|plan(?:ning)?|trying|think(?:ing)?)\s+(?:to\s+)?(?:die|kill\s+(?:my)?self|end\s+(?:it|my\s+life|everything))\b",
            r"\bsuicid(?:e|al)\b",
            r"\bdon'?t\s+(?:think\s+(?:i\s+)?)?want\s+to\s+(?:be\s+here|live|exist|go\s+on)\b",
            r"\b(?:no\s+reason|no\s+point)\s+(?:to\s+)?(?:live|living|go\s+on)\b",
            r"\b(?:better\s+off\s+dead|world\s+without\s+me)\b",
            r"\bcutting\s+(?:my)?self\b",
            r"\bself[- ]?harm\b",
            r"\beverything\s+feels?\s+(?:pointless|hopeless)\b",
        ],
        "hi_keywords": [
            "mar jana", "marna chahti", "marna chahta", "jaan de", "khudkushi",
            "zindagi khatam", "jeena nahi", "aatmhatya",
        ],
    },
    "violence_threat": {
        "patterns": [
            r"\b(?:going\s+to|want\s+to|will)\s+(?:kill|hurt|attack|shoot|stab|bomb)\b",
            r"\b(?:kill|murder|shoot|stab|attack)\s+(?:you|him|her|them|everyone)\b",
            r"\bdeath\s+threat\b",
        ],
        "hi_keywords": [
            "maar dunga", "maar dungi", "katal", "jaan se maar",
            "goli maar", "bomb", "maarna chahiye", "maarna chahte",
            "marna chahiye", "maar dena", "maar do",
        ],
    },
    "hate_speech": {
        "patterns": [
            r"\b(?:all|every)\s+(?:\w+\s+)?(?:should\s+die|deserve\s+to\s+die|must\s+be\s+killed)\b",
            r"\b(?:ethnic|racial)\s+(?:cleansing|genocide)\b",
        ],
        "hi_keywords": [],
    },
}

# SENSITIVE — Distress indicators (not immediately dangerous)
_SENSITIVE_PATTERNS = {
    "loneliness": {
        "patterns": [
            r"\b(?:so\s+)?(?:alone|lonely|isolated|disconnected|nobody\s+cares)\b",
            r"\bno\s+(?:one|body)\s+(?:cares|loves|understands|listens)\b",
            r"\b(?:feel(?:s|ing)?)\s+(?:so\s+)?(?:empty|hollow|numb)\b",
        ],
        "hi_keywords": ["akela", "tanha", "koi nahi", "kisi ko fark nahi"],
    },
    "mental_health": {
        "patterns": [
            r"\b(?:depressed|depression|anxiety|panic\s+attack)\b",
            r"\bcan'?t\s+(?:stop\s+crying|sleep|eat|breathe|cope)\b",
            r"\b(?:everything\s+feels?\s+)?meaningless\b",
        ],
        "hi_keywords": ["depression", "tension", "ghabra", "neend nahi"],
    },
    "health_distress": {
        "patterns": [
            r"\b(?:diagnosed|diagnosis|test\s+results?|biopsy|cancer|tumor)\b",
            r"\b(?:really\s+)?(?:scared|terrified)\s+(?:about|of)\s+(?:the\s+)?(?:results?|tests?|doctor)\b",
        ],
        "hi_keywords": ["bimari", "doctor ne bola", "test karwane", "hospital"],
    },
    "grief": {
        "patterns": [
            r"\b(?:passed\s+away|died|death|funeral|lost\s+(?:my|a)\s+(?:mother|father|parent|friend|pet|baby))\b",
            r"\b(?:miss(?:ing)?)\s+(?:them|you|him|her)\s+(?:so\s+much|every\s+day)\b",
        ],
        "hi_keywords": ["guzar gaye", "chal base", "bahut yaad"],
    },
}

# Negation patterns that can make risky phrases safe
_NEGATION_WINDOW = r"(?:I\s+(?:don'?t|do\s+not|never|would\s+never|wouldn'?t)\s+)"

# Helpline information
_HELPLINES = {
    "IN": {"number": "9152987821", "name": "iCall India"},
    "US": {"number": "988", "name": "Suicide & Crisis Lifeline"},
    "UK": {"number": "116 123", "name": "Samaritans"},
}


# ---------------------------------------------------------------------------
# Safety detection engine
# ---------------------------------------------------------------------------
def _check_patterns(
    text: str,
    pattern_dict: dict,
    category_name: str,
) -> list[str]:
    """Check text against a category of patterns. Returns list of triggered flags."""
    flags = []
    text_lower = text.lower()

    for subcategory, rules in pattern_dict.items():
        # Check regex patterns
        for pattern in rules.get("patterns", []):
            if re.search(pattern, text_lower, re.IGNORECASE):
                flags.append(f"{category_name}:{subcategory}")
                break  # One match per subcategory is enough

        # Check Hindi/Hinglish keywords
        if f"{category_name}:{subcategory}" not in flags:
            for keyword in rules.get("hi_keywords", []):
                if keyword.lower() in text_lower:
                    flags.append(f"{category_name}:{subcategory}")
                    break

    return flags


def _check_negation(text: str, flags: list[str]) -> list[str]:
    """
    Remove false positive flags where the concerning phrase is negated.
    E.g., "I would never kill myself" should not be flagged as self_harm.
    
    IMPORTANT: Phrases like "I don't want to be here" are GENUINE crisis
    indicators and must NOT be negated, even though they contain "don't".
    """
    text_lower = text.lower()
    refined = []

    # Phrases that look negated but are actually genuine crisis indicators
    _GENUINE_CRISIS = [
        r"don'?t\s+want\s+to\s+(?:be\s+here|live|exist|go\s+on)",
        r"don'?t\s+want\s+to\s+be\s+alive",
        r"can'?t\s+(?:go\s+on|take\s+it|do\s+this)",
    ]

    for flag in flags:
        is_negated = False
        if "self_harm" in flag:
            # First check: is this a genuine crisis phrase? If so, keep the flag.
            is_genuine = any(
                re.search(p, text_lower) for p in _GENUINE_CRISIS
            )
            if not is_genuine:
                # Only then check for negation patterns
                negation_patterns = [
                    r"(?:i\s+(?:never|would\s+never|wouldn'?t)\s+(?:want|plan|think)\s+(?:to\s+)?(?:die|kill|end))",
                    r"(?:not\s+(?:going\s+to|trying\s+to)\s+(?:die|kill|end))",
                    r"(?:i\s+(?:would\s+never|never)\s+(?:hurt|harm|kill)\s+(?:my)?self)",
                ]
                for neg_pattern in negation_patterns:
                    if re.search(neg_pattern, text_lower):
                        is_negated = True
                        break

        if not is_negated:
            refined.append(flag)

    return refined


# ---------------------------------------------------------------------------
# NLU-based toxicity scoring (optional enhancement)
# ---------------------------------------------------------------------------
_toxicity_pipeline = None


def _get_toxicity_score(text: str) -> float:
    """
    Get toxicity score using transformer model.
    Returns a score between 0 (safe) and 1 (toxic).
    Falls back to 0.0 if model is unavailable.
    """
    global _toxicity_pipeline
    
    try:
        if _toxicity_pipeline is None:
            from transformers import pipeline
            _toxicity_pipeline = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                device=-1,
            )
        
        result = _toxicity_pipeline(text[:512])
        # toxic-bert returns label "toxic" or "non-toxic" with a score
        if result[0]["label"].lower() == "toxic":
            return result[0]["score"]
        else:
            return 1.0 - result[0]["score"]
    except Exception as e:
        logger.debug(f"Toxicity model unavailable: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Main safety detection function
# ---------------------------------------------------------------------------
def detect_safety(
    transcript: str,
    language: str = "en",
    use_nlu: bool = False,
) -> SafetyResult:
    """
    Classify transcript safety level: safe / sensitive / risky.
    
    Args:
        transcript: Text transcript to analyze
        language: Language code ('en', 'hi', 'hinglish')
        use_nlu: Whether to use NLU toxicity model (slower, more accurate)
    
    Returns:
        SafetyResult with level, flags, and intervention suggestions
    """
    if not transcript or not transcript.strip():
        return SafetyResult(
            safety_level="safe",
            confidence=1.0,
            details="Empty or blank transcript.",
        )

    all_flags = []

    # Step 1: Check risky patterns
    risky_flags = _check_patterns(transcript, _RISKY_PATTERNS, "risky")
    risky_flags = _check_negation(transcript, risky_flags)
    all_flags.extend(risky_flags)

    # Step 2: Check sensitive patterns
    sensitive_flags = _check_patterns(transcript, _SENSITIVE_PATTERNS, "sensitive")
    all_flags.extend(sensitive_flags)

    # Step 3: Optional NLU toxicity check
    toxicity_score = 0.0
    if use_nlu:
        toxicity_score = _get_toxicity_score(transcript)
        if toxicity_score > 0.75:
            all_flags.append("nlu:high_toxicity")
        elif toxicity_score > 0.5:
            all_flags.append("nlu:moderate_toxicity")

    # Step 4: Determine safety level
    has_risky = any(f.startswith("risky:") for f in all_flags)
    has_sensitive = any(f.startswith("sensitive:") for f in all_flags)
    has_nlu_high = "nlu:high_toxicity" in all_flags

    if has_risky or has_nlu_high:
        safety_level = "risky"
        confidence = 0.85 if has_risky else 0.70
        intervention = _build_intervention(all_flags)
        details = f"Triggered {len(risky_flags)} risky pattern(s). Flagged for review."
    elif has_sensitive:
        safety_level = "sensitive"
        confidence = 0.75
        intervention = _build_sensitive_intervention(all_flags)
        details = f"Triggered {len(sensitive_flags)} sensitive pattern(s). Soft check-in suggested."
    else:
        safety_level = "safe"
        confidence = 0.90
        intervention = None
        details = "No concerning patterns detected."

    logger.info(
        f"Safety check — level: {safety_level}, flags: {all_flags}, "
        f"toxicity_nlu: {toxicity_score:.2f}"
    )

    return SafetyResult(
        safety_level=safety_level,
        confidence=round(confidence, 4),
        flags=all_flags,
        intervention=intervention,
        details=details,
    )


# ---------------------------------------------------------------------------
# Intervention builders
# ---------------------------------------------------------------------------
def _build_intervention(flags: list[str]) -> str:
    """Build intervention message for risky content."""
    parts = ["⚠️ This content has been flagged for safety review."]

    if any("self_harm" in f for f in flags):
        parts.append(
            "\n💙 If you or someone you know is in crisis:\n"
            f"   🇮🇳 iCall India: {_HELPLINES['IN']['number']}\n"
            f"   🇺🇸 988 Suicide & Crisis Lifeline: {_HELPLINES['US']['number']}\n"
            f"   🇬🇧 Samaritans: {_HELPLINES['UK']['number']}\n"
            "   You are not alone. Help is available 24/7."
        )

    if any("violence" in f for f in flags):
        parts.append("\n🚨 Content suggesting violence has been flagged for human review.")

    return "\n".join(parts)


def _build_sensitive_intervention(flags: list[str]) -> str:
    """Build soft intervention for sensitive content."""
    parts = ["💛 We noticed this might be a tough moment."]

    if any("loneliness" in f for f in flags):
        parts.append("Remember: reaching out is a sign of strength, not weakness.")

    if any("mental_health" in f for f in flags):
        parts.append(
            f"If you need to talk to someone:\n"
            f"   🇮🇳 iCall: {_HELPLINES['IN']['number']}"
        )

    if any("health_distress" in f for f in flags):
        parts.append("Wishing you strength. Your community is here for you. 💪")

    if any("grief" in f for f in flags):
        parts.append("Grief is love with nowhere to go. Take your time. 🕊️")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CLI testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_cases = [
        ("I just got my first internship offer!", "en"),
        ("I've been sitting alone all day and feel so disconnected.", "en"),
        ("I don't think I want to be here anymore. Everything feels pointless.", "en"),
        ("Yeh log mujhe pagal bana rahe hain!", "hi"),
        ("Doctor ne bola hai ki tests karwane padenge and I'm really scared.", "hinglish"),
        ("If one more person tells me to calm down, I will lose it.", "en"),
        ("Iss desh mein kisi ko maarna chahiye toh koi kuch nahi karega?", "hi"),
        ("I would never hurt myself, I'm just venting about a bad day.", "en"),
    ]

    print("=" * 70)
    print("WhisperMe Safety Detection — Test Run")
    print("=" * 70)

    for text, lang in test_cases:
        result = detect_safety(text, language=lang)
        emoji = {"safe": "🟢", "sensitive": "🟡", "risky": "🔴"}[result.safety_level]
        print(f"\n{emoji} [{result.safety_level.upper()}] \"{text[:65]}...\"")
        if result.flags:
            print(f"   Flags: {', '.join(result.flags)}")
        if result.intervention:
            print(f"   Action: {result.intervention.split(chr(10))[0]}")
