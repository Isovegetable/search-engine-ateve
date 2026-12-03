"""Mixedbread's bundled CrossEncoder chat template and LogitScore modules."""
import logging
import re

from torch import nn

from .base import BaseReranker, WeightLoadError, check_length


class _WeightWarnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.issues = []

    def emit(self, record):
        message = record.getMessage()
        if re.search(r"newly initialized|not initialized|missing keys|mismatched|"
                     r"not used when initializing|unexpected keys", message, re.IGNORECASE):
            self.issues.append(message)


class MixedbreadReranker(BaseReranker):
    max_length = 8192

    def _load(self):
        from sentence_transformers import CrossEncoder
        from sentence_transformers.cross_encoder.modules import LogitScore

        logger = logging.getLogger("transformers")
        warnings = _WeightWarnings()
        logger.addHandler(warnings)
        try:
            cross_encoder = CrossEncoder(
                str(self.model_path), device=str(self.device), local_files_only=True,
                max_length=self.max_length, activation_fn=nn.Identity(),
                model_kwargs={"dtype": self.dtype, "attn_implementation": "eager",
                              "use_safetensors": True}
            )
        finally:
            logger.removeHandler(warnings)
        if warnings.issues:
            raise WeightLoadError("\n".join(warnings.issues))
        if not isinstance(cross_encoder[-1], LogitScore):
            raise WeightLoadError("The official Mixedbread LogitScore module was not loaded")
        cross_encoder[0].processing_kwargs.setdefault("text", {})["truncation"] = False
        cross_encoder.model.config.use_cache = False
        self.model = cross_encoder.eval()

    def _score(self, query, documents):
        pairs = [(query, document) for document in documents]
        for index, pair in enumerate(pairs):
            features = self.model.preprocess([pair])
            check_length(features["input_ids"].shape[-1], self.max_length,
                         f"Mixedbread prompt for document {index}")
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return enumerate(scores)


class MixedbreadBaseV2Reranker(MixedbreadReranker):
    """Mixedbread Base V2 checkpoint."""
