"""BAAI's Transformers cross-encoder with raw relevance logits."""
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .base import BaseReranker, checked_pairs


class BgeV2M3Reranker(BaseReranker):
    max_length = 512

    def _load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = self._load_checkpoint(AutoModelForSequenceClassification, dtype=self.dtype)

    def _score(self, query, documents):
        pairs = checked_pairs(self.tokenizer, query, documents, self.max_length)
        scores = []
        for start in range(0, len(pairs), self.batch_size):
            inputs = self.tokenizer(
                pairs[start:start + self.batch_size], padding=True, truncation=False,
                return_tensors="pt"
            ).to(self.device)
            scores.extend(self.model(**inputs, return_dict=True).logits.flatten().float().tolist())
        return enumerate(scores)
