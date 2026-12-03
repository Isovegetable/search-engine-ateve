"""Qwen3's official Transformers prompt and two-token relevance probability."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import BaseReranker, check_length

INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen3Reranker(BaseReranker):
    max_length = 8192

    def _load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, padding_side="left"
        )
        self.model = self._load_checkpoint(AutoModelForCausalLM, dtype=self.dtype)
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.answer_ids = self.tokenizer.convert_tokens_to_ids(["no", "yes"])

    def _score(self, query, documents):
        pairs = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"
                 for doc in documents]
        bodies = self.tokenizer(
            pairs, padding=False, truncation=False, return_attention_mask=False, verbose=False
        )["input_ids"]
        sequences = []
        for index, body in enumerate(bodies):
            sequence = self.prefix + body + self.suffix
            check_length(len(sequence), self.max_length, f"Qwen3 prompt for document {index}")
            sequences.append(sequence)
        scores = []
        for start in range(0, len(sequences), self.batch_size):
            inputs = self.tokenizer.pad(
                {"input_ids": sequences[start:start + self.batch_size]},
                padding=True, return_attention_mask=True, return_tensors="pt"
            ).to(self.device)
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, :]
            answer_logits = logits[:, self.answer_ids].float()
            scores.extend(torch.log_softmax(answer_logits, dim=1)[:, 1].exp().tolist())
        return enumerate(scores)


class Qwen306BReranker(Qwen3Reranker):
    """Qwen3 Reranker 0.6B checkpoint."""
