import os
import sys
import unittest
from langchain.schema import Document



ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    


    # Run the test
    # python   code/tests/test_embedder.py
class DummyModel:
    def __init__(self):
        self.calls = 0

    def embed_query(self, text: str):
        self.calls += 1
        # deterministic fixed-size vector
        return [len(text) % 10] * 8


def test_get_cached_embedding_used(monkeypatch):
    emb = Embedder(provider="sentence_transformers", model_name="all-MiniLM-L6-v2", cache_enabled=True)
    # Replace the actual embedding model with our dummy
    dummy = DummyModel()
    emb.embedding_model = dummy

    docs = [Document(page_content="foo", metadata={}), Document(page_content="bar", metadata={})]

    # First call should compute
    v1 = emb._get_cached_embedding("hello")
    assert dummy.calls == 1

    # Second call with same text should use cache
    v2 = emb._get_cached_embedding("hello")
    assert dummy.calls == 1
    assert v1 == v2
    
if __name__ == "__main__":
     unittest.main()
