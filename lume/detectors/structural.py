# lume/detectors/structural.py
import re
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult


class StructuralDetector(BaseDetector):
    def __init__(
        self,
        weight: float = 0.25,
        sentence_length_cv_threshold: float = 0.3,
        ttr_threshold: float = 0.4,
    ):
        self._weight = weight
        self._sentence_length_cv_threshold = sentence_length_cv_threshold
        self._ttr_threshold = ttr_threshold

    @property
    def name(self) -> str:
        return "structural"

    @property
    def required_scorers(self) -> list[str]:
        return []

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        sentence_count = len(sentences)

        if sentence_count == 0:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={},
            )

        sentence_lengths = [len(s.split()) for s in sentences]
        words = text.lower().split()

        avg_length = np.mean(sentence_lengths)
        std_length = np.std(sentence_lengths)
        cv = float(std_length / avg_length) if avg_length > 0 else 0.0

        ttr = self._compute_ttr(words)
        mattr = self._compute_mattr(words)

        readability = self._compute_readability(text)

        curvature = self._compute_sentence_curvature(sentence_lengths)

        ai_score = self._combine_features(cv, ttr, mattr, readability, curvature)

        return DetectorResult(
            detector_name=self.name,
            score=float(ai_score),
            confidence=0.65,
            raw_values={
                "sentence_count": sentence_count,
                "avg_sentence_length": float(avg_length),
                "std_sentence_length": float(std_length),
                "cv": float(cv),
                "ttr": float(ttr),
                "mattr": float(mattr),
                "readability_score": float(readability),
                "curvature": float(curvature),
            },
        )

    def _compute_ttr(self, words: list[str]) -> float:
        if not words:
            return 0.0
        unique = len(set(words))
        return unique / len(words)

    def _compute_mattr(self, words: list[str], window_size: int = 50, stride: int = 25) -> float:
        if len(words) < 2:
            return 0.0

        adaptive_window = max(50, len(words) // 10)

        ttr_values = []
        for i in range(0, len(words) - adaptive_window + 1, stride):
            window = words[i : i + adaptive_window]
            if len(window) > 0:
                unique = len(set(window))
                ttr = unique / len(window)
                ttr_values.append(ttr)

        if not ttr_values:
            return self._compute_ttr(words)

        return float(np.mean(ttr_values))

    def _compute_readability(self, text: str) -> float:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        words = text.split()
        syllables = self._count_syllables_in_text(text)

        if len(sentences) == 0 or len(words) == 0:
            return 0.5

        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = syllables / len(words) if words else 0

        flesch = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        normalized = max(0.0, min(1.0, flesch / 100.0))

        return normalized

    def _count_syllables_in_text(self, text: str) -> int:
        words = re.findall(r"[b-df-hj-np-tv-z]+", text.lower())
        total = 0
        for word in words:
            total += self._count_syllables(word)
        return total

    def _count_syllables(self, word: str) -> int:
        word = word.lower()
        if len(word) == 0:
            return 0

        vowels = "aeiouy"
        count = 0
        prev_is_vowel = False

        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_is_vowel:
                count += 1
            prev_is_vowel = is_vowel

        if word.endswith("e"):
            count -= 1
        if count == 0:
            count = 1

        return max(1, count)

    def _compute_sentence_curvature(self, sentence_lengths: list[int]) -> float:
        if len(sentence_lengths) < 3:
            return 0.5

        lengths = np.array(sentence_lengths)

        first_diffs = np.diff(lengths)

        if len(first_diffs) < 2:
            return 0.5

        second_diffs = np.diff(first_diffs)

        curvature = np.mean(np.abs(second_diffs)) / (np.std(lengths) + 1e-6)

        normalized = 1.0 / (1.0 + curvature)

        return normalized

    def _combine_features(
        self,
        cv: float,
        ttr: float,
        mattr: float,
        readability: float,
        curvature: float,
    ) -> float:
        cv_score = (
            min(cv / self._sentence_length_cv_threshold, 1.0)
            if cv < self._sentence_length_cv_threshold
            else 1.0
        )

        ttr_score = ttr / self._ttr_threshold if ttr < self._ttr_threshold else 1.0

        mattr_score = mattr * 2 if mattr < 0.5 else 1.0

        readability_score = readability

        curvature_score = curvature

        weights = {
            "cv": 0.25,
            "ttr": 0.20,
            "mattr": 0.20,
            "readability": 0.15,
            "curvature": 0.20,
        }

        human_score = (
            cv_score * weights["cv"]
            + ttr_score * weights["ttr"]
            + mattr_score * weights["mattr"]
            + readability_score * weights["readability"]
            + curvature_score * weights["curvature"]
        )

        ai_score = 1.0 - human_score

        return ai_score
