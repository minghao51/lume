# lume/scorers/transformer.py
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lume.base import BaseScorer
from lume.schemas import TokenLogProbs


class LocalTransformerScorer(BaseScorer):
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        precision: str = "fp16",
        max_length: int = 4096,
    ):
        self.model_path = model_path
        self.precision = precision
        self.max_length = max_length
        self.device = self._resolve_device(device)
        self._load_model()

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    def _get_dtype(self) -> torch.dtype:
        if self.precision == "fp32":
            return torch.float32
        elif self.precision == "fp16":
            return torch.float16
        elif self.precision == "bf16":
            return torch.bfloat16
        return torch.float32

    def _load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self._get_dtype(),
            device_map=self.device,
        )
        self.model.eval()
        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def model_name(self) -> str:
        return self.model_path

    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]  # [seq_len, vocab_size]

        # Convert to log probabilities
        log_probs = torch.log_softmax(logits, dim=-1)

        # Extract log prob for each actual token
        token_ids = inputs["input_ids"][0]
        tokens = []
        for i, token_id in enumerate(token_ids):
            if i == 0:  # Skip first token (no previous context)
                continue
            token = self.tokenizer.decode(token_id)
            log_prob = log_probs[i - 1, token_id].item()
            tokens.append(TokenLogProbs(token=token, log_prob=log_prob, position=i))

        return tokens

    def compute_perplexity(self, text: str) -> float:
        log_probs = self.compute_log_probs(text)
        if not log_probs:
            return float("inf")
        avg_log_prob = sum(lp.log_prob for lp in log_probs) / len(log_probs)
        return math.exp(-avg_log_prob)
