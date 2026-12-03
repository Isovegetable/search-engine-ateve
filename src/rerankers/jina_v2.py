"""Jina's official sequence-classification cross-encoder and compute_score."""
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .base import BaseReranker, checked_pairs


class JinaV2Reranker(BaseReranker):
    max_length = 1024

    def _load(self):
        options = {"trust_remote_code": True, "local_files_only": True}
        config = AutoConfig.from_pretrained(self.model_path, **options)
        config.use_flash_attn = False
        # Transformers 4.57.3 can misidentify a local XLM-R tokenizer as Mistral.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, fix_mistral_regex=False, **options
        )
        self.model = self._load_checkpoint(
            AutoModelForSequenceClassification, config=config, trust_remote_code=True,
            torch_dtype=self.dtype
        )
        self.model._tokenizer = self.tokenizer

    def _score(self, query, documents):
        pairs = checked_pairs(self.tokenizer, query, documents, self.max_length)
        scores = self.model.compute_score(
            pairs, batch_size=self.batch_size, max_length=self.max_length
        )
        return enumerate([scores] if isinstance(scores, (int, float)) else scores)
