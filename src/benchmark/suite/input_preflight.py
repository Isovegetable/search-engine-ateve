"""Check a fixed-pool model's official token budget without loading weights."""
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from transformers import AutoTokenizer

from ...rerankers.base import InputTooLongError, checked_pairs
from ...rerankers.registry import create_reranker
from ...rerankers.qwen3_06b import INSTRUCTION, PREFIX, SUFFIX
from .data import Query


def query_text(query: Query) -> str:
    return f"{query.text} {query.instruction}" if query.instruction is not None else query.text


def _checked_length(count, limit, kind):
    if count > limit:
        raise InputTooLongError(f"{kind} has {count} tokens; official limit is {limit}")


def _jina_v3_token_check(adapter, tokenizer):
    checkpoint = adapter.model_path
    source = checkpoint / "modeling.py"
    spec = importlib.util.spec_from_file_location("suite_jina_v3_official_modeling", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import official formatting code: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[spec.name]
        raise
    # Run the existing adapter's _score validation with the verified official formatter.
    # The stand-in is invoked only after validation, and it cannot produce scores.
    mock = type("TokenizerOnlyJina", (), {
        "__module__": spec.name,
        "special_tokens": {"query_embed_token": "<|rerank_token|>", "doc_embed_token": "<|embed_token|>"},
        "config": SimpleNamespace(
            max_position_embeddings=json.loads((checkpoint / "config.json").read_text())["max_position_embeddings"]
        ),
        "rerank": lambda self, *args, **kwargs: [],
    })()
    adapter.tokenizer = tokenizer
    adapter.model = mock
    return adapter._score


@lru_cache(maxsize=7)
def validator(model: str):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    adapter = create_reranker(model, device="cpu")
    options = {"local_files_only": True}
    if model.startswith("jina_"):
        options["trust_remote_code"] = True
    if model == "jina_v2":
        options["fix_mistral_regex"] = False
    tokenizer = AutoTokenizer.from_pretrained(adapter.model_path, **options)
    if model == "jina_v3":
        return _jina_v3_token_check(adapter, tokenizer)
    if model in {"bge_v2_m3", "jina_v2"}:
        return lambda query, documents: checked_pairs(tokenizer, query, documents, adapter.max_length)
    if model.startswith("qwen3_"):
        overhead = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in (PREFIX, SUFFIX))

        def check_qwen(query, documents):
            inputs = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}" for doc in documents]
            encodings = tokenizer(
                inputs, padding=False, truncation=False, return_attention_mask=False, verbose=False,
            )["input_ids"]
            for index, ids in enumerate(encodings):
                _checked_length(len(ids) + overhead, adapter.max_length, f"Document {index}")

        return check_qwen
    if model.startswith("mxbai_"):
        def check_mxbai(query, documents):
            messages = [[{"role": "query", "content": query}, {"role": "document", "content": doc}]
                        for doc in documents]
            encodings = tokenizer.apply_chat_template(messages, tokenize=True, truncation=False, return_dict=False)
            for index, ids in enumerate(encodings):
                _checked_length(len(ids), adapter.max_length, f"Document {index}")

        return check_mxbai
    raise ValueError(f"No official input validator for {model}")


def check_inputs(model, data, qids):
    check = validator(model)
    failures = {}
    for qid in qids:
        query = data.queries[qid]
        try:
            check(query_text(query), [data.corpus[pid] for pid in query.candidates])
        except InputTooLongError as error:
            failures[qid] = str(error)
        except ValueError as error:
            if model != "jina_v3" or "reserved Jina ranking token" not in str(error):
                raise
            failures[qid] = str(error)
    return failures
