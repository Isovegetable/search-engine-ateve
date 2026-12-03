import json
from pathlib import Path


def test_input_contract_example_is_jsonl_compatible():
    row = {"query_id": "q1", "query": "example query", "documents": [{"doc_id": "d1", "text": "example document"}]}
    parsed = json.loads(json.dumps(row))
    assert parsed["query_id"] == "q1"
    assert parsed["documents"][0]["doc_id"] == "d1"
