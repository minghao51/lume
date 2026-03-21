# lume/base.py
from abc import ABC, abstractmethod
from lume.schemas import TokenLogProbs, DetectorResult


class BaseScorer(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        pass

    @abstractmethod
    def compute_perplexity(self, text: str) -> float:
        pass


class BaseDetector(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def required_scorers(self) -> list[str]:
        pass

    @property
    @abstractmethod
    def weight(self) -> float:
        pass

    @abstractmethod
    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        pass
