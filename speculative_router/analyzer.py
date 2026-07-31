import re
import math
from typing import Dict, Any, List, Tuple
from pydantic import BaseModel
from speculative_router.config import HeuristicsConfig


class PromptAnalysis(BaseModel):
    prompt_text: str
    token_count_estimate: int
    length_score: float
    intent_score: float
    entropy_score: float
    complexity_score: float
    detected_intents: List[str]
    suggested_route: str  # "draft" or "target"


class PromptAnalyzer:
    """Evaluates prompt complexity to determine routing tier."""

    def __init__(self, config: HeuristicsConfig):
        self.config = config
        self.code_regex = re.compile(
            r"\b(" + "|".join([re.escape(k.strip()) for k in config.code_keywords if k.strip()]) + r")\b",
            re.IGNORECASE
        ) if config.code_keywords else None
        
        self.math_regex = re.compile(
            r"\b(" + "|".join([re.escape(k.strip()) for k in config.math_keywords if k.strip()]) + r")\b",
            re.IGNORECASE
        ) if config.math_keywords else None

        self.reasoning_regex = re.compile(
            r"\b(" + "|".join([re.escape(k.strip()) for k in config.reasoning_keywords if k.strip()]) + r")\b",
            re.IGNORECASE
        ) if config.reasoning_keywords else None

    def estimate_tokens(self, text: str) -> int:
        """Heuristic estimation of token count (~4 chars per token)."""
        words = text.split()
        return max(1, int(len(words) * 1.3))

    def compute_entropy(self, text: str) -> float:
        """Calculates Shannon entropy of character distribution in prompt."""
        if not text:
            return 0.0
        prob = [float(text.count(c)) / len(text) for c in set(text)]
        entropy = -sum([p * math.log2(p) for p in prob if p > 0])
        # Normalize entropy (typical English text has max entropy ~4.5 - 5.5)
        return min(1.0, max(0.0, entropy / 5.5))

    def analyze(self, text: str, threshold: float = 0.55) -> PromptAnalysis:
        """Analyzes prompt text and returns detailed complexity scoring."""
        if not text or not text.strip():
            return PromptAnalysis(
                prompt_text="",
                token_count_estimate=0,
                length_score=0.0,
                intent_score=0.0,
                entropy_score=0.0,
                complexity_score=0.0,
                detected_intents=["conversational"],
                suggested_route="draft"
            )

        token_count = self.estimate_tokens(text)
        
        # 1. Length Score: Sigmoid-like scaling for token count
        # 0 - 100 tokens -> ~0.1 - 0.3
        # 500+ tokens -> ~0.8 - 1.0
        length_score = min(1.0, token_count / 600.0)

        # 2. Intent Score & Keyword Detection
        detected_intents = []
        intent_signals = 0.0

        if self.code_regex and self.code_regex.search(text):
            detected_intents.append("code")
            intent_signals += 0.45

        if self.math_regex and self.math_regex.search(text):
            detected_intents.append("math")
            intent_signals += 0.40

        if self.reasoning_regex and self.reasoning_regex.search(text):
            detected_intents.append("deep_reasoning")
            intent_signals += 0.35

        # Check structural signals (code blocks, JSON, nested lists, system prompts)
        if "```" in text or "{" in text and "}" in text:
            detected_intents.append("structured_data")
            intent_signals += 0.25

        if not detected_intents:
            detected_intents.append("conversational")

        intent_score = min(1.0, intent_signals)

        # 3. Entropy Score
        entropy_score = self.compute_entropy(text)

        # Weighted Final Complexity Score calculation
        w_len = self.config.length_weight
        w_intent = self.config.intent_weight
        w_ent = self.config.entropy_weight

        complexity_score = (length_score * w_len) + (intent_score * w_intent) + (entropy_score * w_ent)
        complexity_score = round(min(1.0, max(0.0, complexity_score)), 3)

        suggested_route = "target" if complexity_score >= threshold else "draft"

        return PromptAnalysis(
            prompt_text=text[:150] + ("..." if len(text) > 150 else ""),
            token_count_estimate=token_count,
            length_score=round(length_score, 3),
            intent_score=round(intent_score, 3),
            entropy_score=round(entropy_score, 3),
            complexity_score=complexity_score,
            detected_intents=detected_intents,
            suggested_route=suggested_route
        )
