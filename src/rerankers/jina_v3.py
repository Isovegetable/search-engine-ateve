"""Official Jina Qwen3 listwise reranker."""
import sys

from transformers import AutoModel, AutoTokenizer

from .base import BaseReranker, check_length


class JinaV3Reranker(BaseReranker):
    def _load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, local_files_only=True, padding_side="left"
        )
        self.model = self._load_checkpoint(AutoModel, trust_remote_code=True, dtype=self.dtype)
        self.model._tokenizer = self.tokenizer

    def _score(self, query, documents):
        if any(token in text for token in self.model.special_tokens.values()
               for text in [query, *documents]):
            raise ValueError("Input contains a reserved Jina ranking token")
        # The official method decodes a sequence when its length equals the cap.
        query_cap, document_cap = 512, 2048
        query_length = len(self.tokenizer(query, truncation=False)["input_ids"])
        check_length(query_length, query_cap, "Query")
        doc_lengths = [len(ids) for ids in self.tokenizer(documents, truncation=False)["input_ids"]]
        for index, length in enumerate(doc_lengths):
            check_length(length, document_cap, f"Document {index}")
        # At the exact cap, leave one token of headroom to preserve the original text.
        max_query = query_cap + (query_length == query_cap)
        max_document = document_cap + (max(doc_lengths) == document_cap)
        context_limit = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)
        format_prompt = sys.modules[type(self.model).__module__].format_docs_prompts_func
        available = self.tokenizer.model_max_length - 2 * query_length
        block = []

        def check_block():
            prompt = format_prompt(query, block, special_tokens=self.model.special_tokens)
            count = len(self.tokenizer(prompt, truncation=False, verbose=False)["input_ids"])
            check_length(count, context_limit, "Jina listwise prompt")

        # Mirror official grouping for length validation; the official rerank scores the list.
        for document, length in zip(documents, doc_lengths):
            block.append(document)
            available -= length
            if len(block) >= 125 or available <= max_document:
                check_block()
                block.clear()
                available = self.tokenizer.model_max_length - 2 * query_length
        if block:
            check_block()
        return [(result["index"], result["relevance_score"])
                for result in self.model.rerank(query, documents, max_query_length=max_query,
                                                max_doc_length=max_document)]
