import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from src.benchmark.common.result_writer import atomic_output, run_lock
from src.benchmark.trec_dl.data_loader import Candidate, Dataset
from src.benchmark.trec_dl.run_trec_dl import ROOT, model_options, read_config
from src.benchmark.trec_dl.runner import (
    ListwiseMemoryError, ModelYear, jina_v3_memory_guard, run_model, score_query,
)
from src.rerankers.registry import ADAPTERS, create_reranker, model_specs


class Batch(dict):
    def to(self, device):
        assert str(device) == "cpu"
        return self


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_real_adapter_dispatches_to_its_official_scoring_interface(name, monkeypatch):
    config = read_config(ROOT / "configs/trec_dl.yaml")
    spec = model_specs()[name]
    options = model_options(name, config["models"][name], ADAPTERS[name], spec)
    adapter = create_reranker(name, device="cpu")
    assert adapter.dtype == getattr(torch, options["dtype"])

    query, documents = "Query", [" First passage ", "Second passage"]
    calls = []

    def tokenize(values, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            assert values == [[query, doc] for doc in documents]
            assert kwargs["truncation"] is False
            return Batch(input_ids=torch.tensor([[1], [2]]))
        return {"input_ids": [1] if isinstance(values, str) else [[1], [2]]}

    adapter.tokenizer = tokenize
    adapter.batch_size = 2

    if name == "jina_v3":
        class JinaBackend:
            special_tokens = {"query": "<query>", "document": "<document>"}
            config = SimpleNamespace(max_position_embeddings=131072)

            def rerank(self, actual_query, actual_documents, **kwargs):
                assert kwargs == {"max_query_length": 512, "max_doc_length": 2048}
                calls.append((actual_query, actual_documents))
                return [{"index": 1, "relevance_score": 0.75}, {"index": 0, "relevance_score": 0.25}]

        monkeypatch.setattr(sys.modules[__name__], "format_docs_prompts_func",
                            lambda *args, **kwargs: "formatted official group", raising=False)
        adapter.tokenizer.model_max_length = 131072
        adapter.model = JinaBackend()
    elif name == "jina_v2":
        def compute_score(pairs, *, batch_size, max_length):
            assert (batch_size, max_length) == (2, 1024)
            calls.append((query, [pair[1] for pair in pairs]))
            assert [pair[0] for pair in pairs] == [query, query]
            return [0.25, 0.75]

        adapter.model = SimpleNamespace(compute_score=compute_score)
    elif name.startswith("mxbai_"):
        def predict(pairs, *, batch_size, show_progress_bar):
            assert batch_size == 2 and not show_progress_bar
            assert pairs == [(query, doc) for doc in documents]
            calls.append((query, documents))
            return [0.25, 0.75]

        adapter.model = SimpleNamespace(
            preprocess=lambda pairs: {"input_ids": torch.tensor([[1]])}, predict=predict
        )
    elif name == "bge_v2_m3":
        def cross_encoder(*, input_ids, return_dict):
            assert input_ids.tolist() == [[1], [2]] and return_dict
            calls.append((query, documents))
            return SimpleNamespace(logits=torch.tensor([[0.25], [0.75]]))

        adapter.model = cross_encoder
    else:
        def tokenize_qwen(values, **kwargs):
            assert all(f"<Query>: {query}\n<Document>: {doc}" in value
                       for value, doc in zip(values, documents, strict=True))
            assert kwargs["truncation"] is False
            return tokenize(values, **kwargs)

        def causal_lm(*, input_ids, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[3, 1, 4], [3, 2, 4]]
            assert logits_to_keep == 1 and not use_cache
            calls.append((query, documents))
            return SimpleNamespace(logits=torch.tensor([[[0.0, -1.0]], [[0.0, 1.0]]]))

        adapter.tokenizer = tokenize_qwen
        adapter.tokenizer.pad = lambda inputs, **kwargs: Batch(input_ids=torch.tensor(inputs["input_ids"]))
        adapter.prefix, adapter.suffix, adapter.answer_ids = [3], [4], [0, 1]
        adapter.model = causal_lm

    data = Dataset(2019, {"1": query}, {
        "1": [Candidate(str(i), doc, i) for i, doc in enumerate(documents, 1)],
    }, {"1": {"1": 2}}, {}, ())
    rows = score_query(adapter, name, data, "1")
    assert [row.pid for row in rows] == ["2", "1"]
    assert rows[0].relevance_score > rows[1].relevance_score
    assert calls == [(query, documents)]
    adapter.unload()
    assert adapter.model is adapter.tokenizer is None


@pytest.fixture
def dataset():
    return Dataset(
        2020, {"1": "first", "2": "second", "3": "unjudged"},
        {
            "1": [Candidate("9", "relevant", 1), Candidate("4", "unjudged", 2)],
            "2": [Candidate("3", "related", 1)],
            "3": [Candidate("5", "unjudged", 1)],
        },
        {"1": {"9": 3}, "2": {"3": 1}}, {"qrels": "hash"}, (),
    )


class FakeAdapter:
    device = torch.device("cpu")

    def __init__(self, responses, *, fail_load=False):
        self.responses = responses
        self.fail_load = fail_load
        self.calls = []
        self.loads = self.unloads = 0

    def load(self):
        self.loads += 1
        if self.fail_load:
            raise RuntimeError("model weights failed")

    def unload(self):
        self.unloads += 1

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        response = self.responses[query]
        if isinstance(response, Exception):
            raise response
        return [{"index": index, "relevance_score": score} for index, score in response]


def result_for(dataset, tmp_path, *, resume=True, revision="rev"):
    return ModelYear(dataset, "mock", tmp_path / "predictions", tmp_path / "metrics.json",
                     {"revision": revision, "dtype": "float16"}, resume)


def test_failed_queries_are_retried_and_results_are_not_overwritten(dataset, tmp_path, caplog):
    import logging

    log = logging.getLogger(__name__)
    result = result_for(dataset, tmp_path)
    first = FakeAdapter({"first": [(1, 0.5), (0, 0.5)],
                         "second": RuntimeError("exact inference error"), "unjudged": [(0, 0.4)]})
    assert not run_model(first, "mock", [(result, result.pending())], log)
    assert first.loads == first.unloads == 1
    assert "qid=2" in caplog.text and "exact inference error" in caplog.text
    assert not result.metrics_path.exists()
    output = result.directory / "predictions.jsonl"
    assert not output.exists()
    checkpoint = result.directory / "queries/1.json"
    before = checkpoint.stat().st_mtime_ns

    result = result_for(dataset, tmp_path)
    second = FakeAdapter({"second": [(0, 0.1)]})
    assert result.pending() == ["2"]
    assert run_model(second, "mock", [(result, result.pending())], log)
    assert second.calls == [("second", ["related"])]
    assert checkpoint.stat().st_mtime_ns == before

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 4
    assert rows[0] == {"year": 2020, "qid": "1", "pid": "9", "original_rank": 1,
                       "reranked_rank": 1, "relevance_score": 0.5, "model_name": "mock"}
    assert [row["pid"] for row in rows] == ["9", "4", "3", "5"]
    metrics = json.loads(result.metrics_path.read_text())
    assert metrics["judged_queries"] == 2
    assert set(metrics["per_query"]) == {"1", "2"}
    assert metrics["model"]["revision"] == "rev"

    before = output.stat().st_mtime_ns, result.metrics_path.stat().st_mtime_ns
    complete = FakeAdapter({})
    assert run_model(complete, "mock", [(result, result.pending())], log)
    assert complete.loads == complete.unloads == 0
    assert (output.stat().st_mtime_ns, result.metrics_path.stat().st_mtime_ns) == before
    with pytest.raises(FileExistsError, match="disabled"):
        result_for(dataset, tmp_path, resume=False)
    with pytest.raises(ValueError, match="manifest differs"):
        result_for(dataset, tmp_path, revision="different")


@pytest.mark.parametrize("response", [[(0, 0.5)], [(0, 0.5), (0, 0.2)], [(0, 0.5), (1, float("nan"))]])
def test_refuses_incomplete_invalid_or_duplicate_scores(dataset, response):
    with pytest.raises(ValueError, match="exactly once|non-finite"):
        score_query(FakeAdapter({"first": response}), "mock", dataset, "1")


def test_load_failure_and_interrupted_publication(dataset, tmp_path, caplog):
    import logging

    result = result_for(dataset, tmp_path)
    adapter = FakeAdapter({}, fail_load=True)
    assert not run_model(adapter, "mock", [(result, result.pending())], logging.getLogger(__name__))
    assert adapter.unloads == 1 and not adapter.calls
    assert "pending_qids=1,2,3" in caplog.text and "model weights failed" in caplog.text
    path = result.directory / "predictions.jsonl"
    with pytest.raises(RuntimeError), atomic_output(path) as stream:
        stream.write("partial")
        raise RuntimeError("interrupted")
    assert not path.exists()
    assert result.pending() == ["1", "2", "3"]


def test_run_lock_excludes_other_invocations(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another invocation"), run_lock(tmp_path):
            pytest.fail("Concurrent writer acquired the lock")


def test_listwise_guard_uses_actual_sequence_shape_and_removes_hook(monkeypatch):
    class Backbone(torch.nn.Module):
        config = SimpleNamespace(num_attention_heads=16)

        def forward(self, *, input_ids):
            return input_ids

    backbone = Backbone()
    adapter = SimpleNamespace(model=SimpleNamespace(model=backbone), device="cuda:0", dtype=torch.float16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1600, 2000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 50)
    with jina_v3_memory_guard(adapter):
        backbone(input_ids=torch.ones((1, 4)))
        with pytest.raises(ListwiseMemoryError, match="block 2, 5 tokens.*2400 bytes.*1650 bytes"):
            backbone(input_ids=torch.ones((1, 5)))
    assert backbone(input_ids=torch.ones((1, 5))).shape == (1, 5)
