# lume/schemas.py
from enum import Enum
from pydantic import BaseModel
from typing import Any


class TokenLogProbs(BaseModel):
    token: str
    log_prob: float
    position: int


class DetectorResult(BaseModel):
    detector_name: str
    score: float  # 0-1, higher = more AI-like
    confidence: float
    raw_values: dict[str, Any]
    explanation: str | None = None
    token_heatmap: list[TokenLogProbs] | None = None


class Classification(Enum):
    HUMAN = "human"
    AI = "ai"
    UNCERTAIN = "uncertain"


class ConfidenceInterval(BaseModel):
    low: float
    high: float


class LumeResult(BaseModel):
    score: float  # 0-1
    classification: Classification
    confidence_interval: ConfidenceInterval
    detector_results: list[DetectorResult]
    token_heatmap: list[TokenLogProbs] | None = None
    explanation: str | None = None
    processing_time_ms: float
